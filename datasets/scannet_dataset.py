import sys
sys.path.append('.')

from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from pathlib import Path
from PIL import Image
from datasets.base.transforms import *
import json
from tqdm import tqdm
import torch
from transformers import AutoTokenizer

class ScannetDataset(BaseDataset):
    '''
    PyTorch Dataset implementation for the ScanNet dataset.
    This class loads ScanNet sequences and provides a set of views for each sample
    (RGB images, depth maps, and camera intrinsics/extrinsics).
    '''
    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=240,
        text_model_name='./ckpts/roberta-base',
        text_max_len=64,
        dataset_source='scanrefer',
        annotation_root='data/ScanRefer',
        instance_root=None,
        validation_frames_path=None,
        require_validation_frames=False,
        eval_neighbors_per_side=0,
        eval_frame_selection='first',
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'ScanNet'
        mode = self.mode
        self.data_root = data_root
        self.dataset_source = dataset_source
        self.annotation_root = Path(annotation_root)
        self.instance_root = Path(instance_root) if instance_root else Path(data_root) / 'scans'
        self.max_distance = max_distance
        self.neg_frame_ratio = 0.5
        self.require_validation_frames = require_validation_frames
        self.eval_neighbors_per_side = int(eval_neighbors_per_side)
        if eval_frame_selection not in ('first', 'uniform'):
            raise ValueError('eval_frame_selection must be first or uniform')
        self.eval_frame_selection = eval_frame_selection
        self._eval_rgb_cache = {}
        if self.eval_neighbors_per_side < 0:
            raise ValueError('eval_neighbors_per_side must be nonnegative')
        if self.eval_neighbors_per_side and mode == 'train':
            raise ValueError('Adjacent RGB context is evaluation-only')
        if self.eval_neighbors_per_side and (self.aug_crop or self.aug_focal):
            raise ValueError('Disable crop/focal augmentation for adjacent-context evaluation')

        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_fast=True, local_files_only=True)
        self.text_max_len = text_max_len

        self.val_scene_pixels = None
        if self.mode != 'train':
            val_pixels_path = (Path(validation_frames_path).expanduser() if validation_frames_path
                              else Path(__file__).resolve().parents[1] / 'data' / 'mvrefer_val.json')
            if val_pixels_path.is_file():
                with open(val_pixels_path, 'r') as f:
                    self.val_scene_pixels = json.load(f)
                print(f"[{self.dataset_label}] Loaded custom validation frames from {val_pixels_path}", flush=True)
            elif validation_frames_path or require_validation_frames:
                raise FileNotFoundError(f'MVRefer validation frames file not found: {val_pixels_path}')
            else:
                print(f"[{self.dataset_label}] No validation frames file at {val_pixels_path}; "
                      "using uniform validation sampling", flush=True)

        if not os.path.exists('data/dataset_cache'):
            os.makedirs('data/dataset_cache')

        scanrefer_cache_path = f'data/dataset_cache/{self.dataset_source}_{self.mode}_cache.npy'
        if self.dataset_source == 'scanrefer':
            import hashlib
            root_key = hashlib.sha256(str(self.annotation_root.resolve()).encode()).hexdigest()[:16]
            scanrefer_cache_path = f'data/dataset_cache/scanrefer_{self.mode}_{root_key}_cache.npy'
        if not os.path.exists(scanrefer_cache_path):
            scanrefer_raw_data = []
            
            if self.dataset_source == 'scanrefer':
                if mode == 'train':
                    anno_file = self.annotation_root / 'ScanRefer_filtered_train.json'
                else:
                    anno_file = self.annotation_root / 'ScanRefer_filtered_val.json'
            elif self.dataset_source == 'nr3d':
                if mode == 'train':
                    anno_file = 'data/ReferIt3D/nr3d_train.json'
                else:
                    anno_file = 'data/ReferIt3D/nr3d_val.json'
            elif self.dataset_source == 'sr3d':
                if mode == 'train':
                    anno_file = 'data/ReferIt3D/sr3d_train.json'
                else:
                    anno_file = 'data/ReferIt3D/sr3d_val.json'
            else:
                raise ValueError(f"Unknown dataset source: {self.dataset_source}")
            
            if self.verbose:
                print(f"[{self.dataset_label}] Loading annotations from {anno_file}", flush=True)
                
            with open(anno_file, 'r') as f:
                scanrefer_raw_data = json.load(f)
            
            self.scanrefer_data = {}
            for ann in tqdm(scanrefer_raw_data, desc=f"Processing {self.dataset_source} {self.mode} data"):
                scene_id = ann['scene_id']
                if scene_id not in self.scanrefer_data:
                    self.scanrefer_data[scene_id] = []
                self.scanrefer_data[scene_id].append(ann)
            
            np.save(scanrefer_cache_path, self.scanrefer_data)
        else:
            self.scanrefer_data = np.load(scanrefer_cache_path, allow_pickle=True).item()

        print(f'[{self.dataset_label}] Loaded {self.dataset_source} data for {len(self.scanrefer_data)} scenes.', flush=True)

        # 2. Determine sequence list
        if self.dataset_source == 'scanrefer':
            # Load scenes based on the ScanRefer train/val split
            if mode == 'train':
                split_file = self.annotation_root / 'ScanRefer_filtered_train.txt'
            else:  # 'test' or 'val'
                split_file = self.annotation_root / 'ScanRefer_filtered_val.txt'
            
            with open(split_file, 'r') as f:
                sequences_from_file = [line.strip() for line in f.readlines()]
                print(f'[{self.dataset_label}] Found {len(sequences_from_file)} sequences in {split_file}', flush=True)
        else:
            sequences_from_file = sorted(list(self.scanrefer_data.keys()))
            print(f'[{self.dataset_label}] Found {len(sequences_from_file)} unique scenes in {self.dataset_source} annotations', flush=True)
        # Ensure scenes exist in data_root
        all_scenes_in_dir = os.listdir(data_root)
        self.sequences = [seq for seq in sequences_from_file if seq in all_scenes_in_dir]
        self.scene_to_idx = {scene: i for i, scene in enumerate(self.sequences)}

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found %d unique videos in %s' % (len(self.sequences), data_root), flush=True)

        # Create a sample list based on text descriptions
        self.all_samples = []
        for scene_id, annotations in self.scanrefer_data.items():
            if scene_id in self.scene_to_idx:
                scene_idx = self.scene_to_idx[scene_id]
                for ann in annotations:
                    sample = {
                        'scene_id': scene_id,
                        'scene_idx': scene_idx,
                        'object_id': ann['object_id'],
                        'ann_id': ann['ann_id'],
                        'description': ann['description']
                    }
                    
                    # Preserve metadata for Nr3D/Sr3D
                    if self.dataset_source in ['nr3d', 'sr3d']:
                        sample['meta_data'] = ann.get('meta_data')
                        sample['view_dependent'] = ann.get('view_dependent')
                        
                    self.all_samples.append(sample)

        if self.mode != 'train' and self.require_validation_frames:
            missing = [f"{s['scene_id']}/{s['object_id']}" for s in self.all_samples
                       if not self.val_scene_pixels.get(s['scene_id'], {}).get(str(s['object_id']))]
            if missing:
                raise ValueError(f'MVRefer frame selections missing for {len(missing)} expressions: {missing[:5]}')
            print(f"[{self.dataset_label}] MVRefer selections cover all {len(self.all_samples)} expressions",
                  flush=True)

        with open('data/scannet_invalid_list.json') as f:
            self.invalid_list = json.load(f)

        # Cache the number of images per scene for faster initialization
        num_imgs_cache_path = f'data/dataset_cache/scannetmv_{self.dataset_source}_{self.mode}_cache.npy'
        if not os.path.exists(num_imgs_cache_path):
            self.num_imgs = {}
            for seq in tqdm(self.sequences, desc="Generating num_imgs cache"):
                rgb_path = os.path.join(data_root, seq, 'color')
                self.num_imgs[seq] = len(os.listdir(rgb_path))

            np.save(num_imgs_cache_path, self.num_imgs)
        else:
            self.num_imgs = np.load(num_imgs_cache_path, allow_pickle=True).item()
        
        # Cache 2D instance annotation paths similarly to num_imgs
        # Paths are cheap to derive. Do not reload absolute paths from an old
        # project's cache after changing data_root / instance_root.
        self.instance_2d_paths = {
            seq: str(self.instance_root / seq / f'{seq}_2d-instance-filt' / 'instance-filt')
            for seq in self.sequences
        }
        self.scene_frame_indices_dir = 'data/scene_frame_indices'
        self.scene_frame_indices_cache = {}
        self._missing_scene_frame_indices = set()
        self._current_target_id = None

    def __len__(self):
        '''Return the total number of text descriptions in the dataset.'''
        return len(self.all_samples)

    def _get_retry_index(self, index):
        # BaseDataset receives a scene index here, while len(self) counts text
        # annotations. Preserve the scene and its referring target on retry.
        return index

    def _load_scene_frame_indices(self, scene):
        if scene in self.scene_frame_indices_cache:
            return self.scene_frame_indices_cache[scene]

        if scene in self._missing_scene_frame_indices:
            return None

        json_path = os.path.join(self.scene_frame_indices_dir, f'{scene}.json')

        if not os.path.exists(json_path):
            if self.verbose:
                print(f'[{self.dataset_label}] Scene frame indices not found for {scene} at {json_path}', flush=True)
            self._missing_scene_frame_indices.add(scene)
            self.scene_frame_indices_cache[scene] = None
            return None

        try:
            with open(json_path, 'r') as f:
                raw_data = json.load(f)
        except Exception as e:
            if self.verbose:
                print(f'[{self.dataset_label}] Failed to load scene frame indices for {scene}: {e}', flush=True)
            self.scene_frame_indices_cache[scene] = None
            return None

        frame_indices = {}
        for frame_key, instance_ids in raw_data.items():
            try:
                frame_idx = int(frame_key)
                frame_indices[frame_idx] = set(int(i) for i in instance_ids)
            except ValueError:
                continue

        self.scene_frame_indices_cache[scene] = frame_indices
        return frame_indices

    @staticmethod
    def _random_choice_with_replacement(rng, pool, count):
        if count <= 0:
            return []
        if not pool:
            return []
        if len(pool) == 1:
            return [int(pool[0])] * count

        samples = rng.choice(pool, size=count, replace=len(pool) < count)
        if np.isscalar(samples):
            return [int(samples)]
        return [int(x) for x in np.atleast_1d(samples)]

    def __getitem__(self, index):
        # Get processed views from parent class __getitem__
        if isinstance(index, tuple):
            # The index is specifying the aspect-ratio
            if len(index) == 3:
                idx, ar_idx, frame_num = index
            else:
                idx, ar_idx = index
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0
            idx = index
        
        sample_info = self.all_samples[idx]
        scene_idx = sample_info['scene_idx']
        object_id = sample_info['object_id']
        description = sample_info['description']
        ann_id = sample_info['ann_id']
        target_id = int(object_id)
        target_instance_id = target_id + 1
        self._current_target_id = target_instance_id

        try:
            if 'frame_num' in locals():
                views = super().__getitem__((scene_idx, ar_idx, frame_num))
            else:
                views = super().__getitem__((scene_idx, ar_idx))
        finally:
            self._current_target_id = None

        tokenized_text = self.tokenizer(
            description,
            padding='max_length',
            truncation=True,
            max_length=self.text_max_len,
            return_tensors='pt'
        )
        input_ids = tokenized_text['input_ids'].squeeze(0)
        attention_mask = tokenized_text['attention_mask'].squeeze(0)

        text_info = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'description': description,
            'target_id': target_id,
            'scene_id': sample_info['scene_id'],
            'object_id': object_id,
            'ann_id': ann_id,
        }


        if self.dataset_source in ['nr3d', 'sr3d']:
            text_info['meta_data'] = sample_info['meta_data']
            text_info['view_dependent'] = sample_info['view_dependent']
    
        for view in views:
            instance_map = view['instance_map']
            referring_mask = (instance_map == target_instance_id).long()
            view['referring_mask'] = referring_mask

        if self.eval_neighbors_per_side:
            self._load_eval_neighbor_context(views, text_info, ar_idx)
        return views, text_info

    def _load_eval_neighbor_context(self, views, text_info, ar_idx):
        # Keep the evaluated views/GT untouched. Extra context never reads labels,
        # depth or poses, and never consumes the base sampler's RNG state.
        from utils.scannet_neighbor_context import select_neighbors
        scene = text_info['scene_id']
        color_dir = Path(self.data_root) / scene / 'color'
        if scene not in self._eval_rgb_cache:
            invalid = set(self.invalid_list.get(scene, []))
            self._eval_rgb_cache[scene] = {
                int(p.stem): p for p in color_dir.iterdir()
                if p.suffix.lower() in ('.jpg', '.jpeg', '.png') and p.stem.isdigit()
                and int(p.stem) not in invalid}
        available = self._eval_rgb_cache[scene]
        anchors = [int(v['instance']) for v in views]
        added = select_neighbors(anchors, available, self.eval_neighbors_per_side)
        kpath = Path(self.data_root) / scene / 'intrinsic' / 'intrinsic_depth.txt'
        intrinsic = np.loadtxt(kpath, dtype=np.float32).reshape(4, 4)[:3, :3]
        tensors = []
        for frame in added:
            path = available[frame]
            with Image.open(path) as source:
                rgb = np.array(source.convert('RGB').resize((640, 480), Image.Resampling.LANCZOS))
            rgb, *_ = self._crop_resize_if_necessary(
                rgb, np.zeros((480, 640), dtype=np.float32), intrinsic.copy(),
                self._resolutions[ar_idx], rng=np.random.default_rng(0), info=str(path))
            tensors.append(self.transform(rgb))
        text_info['neighbor_images'] = (torch.stack(tensors) if tensors
            else views[0]['img'].new_empty((0, *views[0]['img'].shape)))
        text_info['context_frame_ids'] = json.dumps(dict(evaluated=anchors, added=added))
                    
    def _get_views(self, index, resolution, rng):
        '''
        Get a set of views for a given scene index.
        This is the core data-loading logic and contains the frame sampling strategy.

        Args:
            index (int): Index of the scene in self.sequences.
            resolution (tuple): Target image resolution.
            rng (numpy.random.Generator): Random number generator used for all sampling.

        Returns:
            list[dict]: A list of view dictionaries, one per sampled frame.
        '''
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]
        # Exclude invalid frames from the 0..num_imgs-1 range based on invalid_list
        valid_idxs = [i for i in range(num_imgs) if i not in self.invalid_list.get(scene, [])]
        num_imgs = len(valid_idxs)
        if num_imgs == 0:
            raise ValueError(f"No valid frames for scene {scene}")

        idxs = None
        target_instance_id = getattr(self, '_current_target_id', None)

        if self.mode != 'train':
            if self.val_scene_pixels is not None and target_instance_id is not None:
                object_id = str(target_instance_id - 1)
                if scene in self.val_scene_pixels and object_id in self.val_scene_pixels[scene]:
                    frame_data = self.val_scene_pixels[scene][object_id]
                    if isinstance(frame_data, dict) and len(frame_data) > 0:
                        from utils.scannet_neighbor_context import select_fixed_views
                        idxs = select_fixed_views(frame_data.keys(), self.frame_num,
                                                  self.eval_frame_selection)
            if self.require_validation_frames:
                if idxs is None or len(idxs) != self.frame_num:
                    raise ValueError(f'MVRefer requires {self.frame_num} selected frames for '
                                     f'{scene}/{target_instance_id}; got {idxs}')
                invalid = set(idxs) - set(valid_idxs)
                if invalid:
                    raise ValueError(f'MVRefer selected invalid frames for {scene}: {sorted(invalid)}')

        # For training, we want to focus on frames that contain the target object.
        if self.mode == 'train':
            if target_instance_id is not None and self.frame_num > 0:
                frame_instances = self._load_scene_frame_indices(scene)

                if frame_instances:
                    all_candidate_indices = {idx for idx in valid_idxs if idx in frame_instances}
                    pos_candidates = [idx for idx in all_candidate_indices if target_instance_id in frame_instances.get(idx, set())]
                    if pos_candidates:
                        neg_candidates = [idx for idx in all_candidate_indices if idx not in pos_candidates]
                        num_neg = int(round(self.frame_num * self.neg_frame_ratio))
                        num_pos = self.frame_num - num_neg
                        pos_samples = self._random_choice_with_replacement(rng, pos_candidates, num_pos)
                        neg_pool = neg_candidates if neg_candidates else pos_candidates
                        neg_samples = self._random_choice_with_replacement(rng, neg_pool, num_neg)
                        idxs = pos_samples + neg_samples
                        permutation = rng.permutation(len(idxs))
                        idxs = [idxs[i] for i in permutation]
                        if len(idxs) > self.frame_num:
                            idxs = idxs[:self.frame_num]
            
        if idxs is None:
            sampled_relative_indices = np.linspace(
                0, num_imgs - 1, self.frame_num
            ).round().astype(int)
            idxs = [valid_idxs[i] for i in sampled_relative_indices]
        
        self.this_views_info = dict(
            scene=scene,
            idxs=idxs,
        )

        base_path = os.path.join(self.data_root, scene)
        # Load camera intrinsics
        intrinsic_path = osp.join(base_path, 'intrinsic/intrinsic_depth.txt')
        with open(intrinsic_path, 'r') as f:
            intrinsic_text = f.read()
        intrinsic = np.array([float(x) for x in intrinsic_text.split()]).astype(np.float32).reshape(4, 4)[:3, :3]
        
        views = []
        # Iterate over sampled frame indices and load corresponding data
        for idx in idxs:
            impath = os.path.join(base_path, 'color', f'{idx}.jpg')
            disppath = os.path.join(base_path, 'depth', f'{idx}.png')
            posepath = os.path.join(base_path, 'pose', f'{idx}.txt')

            # Load 2D instance label
            instance2d = None
            instance_path = os.path.join(self.instance_2d_paths.get(scene, ''), f'{idx}.png')

            assert os.path.exists(instance_path), f'Instance path not found: {instance_path}'
            instance2d = Image.open(instance_path)

            # load camera params
            with open(posepath, 'r') as f:
                camera_pose_text = f.read()
            camera_pose = np.array([float(x) for x in camera_pose_text.split()]).astype(np.float32).reshape(4, 4)

            if not np.isfinite(camera_pose).all():
                print(f"Infinite in camera pose for view: {posepath}")
            assert np.isfinite(camera_pose).all(), 'Infinite in camera pose for view'
            if np.isnan(camera_pose).any():
                print(f"NaN in camera pose for view: {posepath}")
            assert ~np.isnan(camera_pose).any(), 'NaN in camera pose for view'

            rgb_image = np.array(Image.open(impath).resize((640, 480), resample=Image.LANCZOS))
            instance2d = np.array(instance2d.resize((640, 480), resample=Image.NEAREST))
            depthmap = np.array(Image.open(disppath)).astype(np.float32) / 1000.

            rgb_image, depthmap, intrinsic_, instance2d, *_ = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsic.copy(), resolution, rng=rng, info=impath, instance_map=instance2d)

            # Pack all information into a single dictionary
            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                camera_pose=camera_pose.astype(np.float32),
                camera_intrinsics=intrinsic_.astype(np.float32),
                dataset=self.dataset_label,
                label=scene, # scene id
                instance=str(idx), # view id
                instance_map=instance2d,
            ))
        return views



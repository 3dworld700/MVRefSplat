"""Image-conditioned multi-view Ref-LERF; unknown masks are NOT background."""
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from mvrefsplat.utils import cropping
from utils.reflerf_index import normalized, query_key, query_groups
from utils.reflerf_views import select_eval_frames
import warnings

_SIZE_WARNINGS = set()


def preprocess(image_path, mask_path, width, height, mask_size_policy='strict', max_size_difference=.02):
    if mask_size_policy not in ('strict', 'resize-small'):
        raise ValueError('mask_size_policy must be strict or resize-small')
    with Image.open(image_path) as src:
        image = src.convert('RGB')
    instance = None
    if mask_path:
        with Image.open(mask_path) as src:
            mask = src.convert('L')
            if mask.size != image.size:
                difference = max(abs(a-b)/a for a, b in zip(image.size, mask.size))
                if mask_size_policy != 'resize-small' or difference > max_size_difference:
                    raise ValueError(f'RGB/mask size mismatch: {image_path} {image.size} vs {mask_path} {mask.size}. '
                        'For small same-field-of-view differences, use --mask-size-policy resize-small (default limit 2%). '
                        'Crops/undistortion require geometric alignment, not resizing.')
                sizes = (image.size, mask.size)
                if sizes not in _SIZE_WARNINGS:
                    _SIZE_WARNINGS.add(sizes)
                    warnings.warn(f'Resizing mask {mask.size} -> RGB {image.size} using nearest-neighbor; '
                                  'assumes the same field of view. Check RGB/mask overlays.', stacklevel=2)
                mask = mask.resize(image.size, Image.Resampling.NEAREST)
            instance = np.asarray(mask.resize((640, 480), Image.Resampling.NEAREST)) > 0
            instance = instance.astype(np.uint8)
    image = image.resize((640, 480), Image.Resampling.LANCZOS)
    k = np.array([[1., 0., 320.], [0., 1., 240.], [0., 0., 1.]], dtype=np.float32)
    depth = np.zeros((480, 640), dtype=np.float32)
    size = (width, height)
    image, depth, k, _, _, instance = cropping.rescale_image_depthmap(
        image, depth, k, size, instance_map=instance)
    out_k = cropping.camera_matrix_of_crop(k, image.size, size, offset_factor=.5)
    box = cropping.bbox_from_intrinsics_in_out(k, out_k, size)
    image, _, _, _, _, instance = cropping.crop_image_depthmap(
        image, depth, k, box, instance_map=instance)
    rgb = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.
    mask = torch.zeros(height, width) if instance is None else torch.from_numpy((instance > 0).copy()).float()
    return rgb, mask


class RefLerfFineTuneDataset(Dataset):
    def __init__(self, records, tokenizer, num_views=4, width=224, height=224, training=False,
                 sampling_unit='record', seed=42, mask_size_policy='strict', max_size_difference=.02,
                 eval_neighbor_radius=0, eval_neighbor_step=1):
        self.records, self.tokenizer = records, tokenizer
        self.num_views, self.width, self.height, self.training = num_views, width, height, training
        self.mask_size_policy, self.max_size_difference = mask_size_policy, max_size_difference
        self.eval_neighbor_radius, self.eval_neighbor_step = eval_neighbor_radius, eval_neighbor_step
        if eval_neighbor_radius < 0 or eval_neighbor_step < 1:
            raise ValueError('Invalid evaluation neighbor radius/step')
        if training and eval_neighbor_radius:
            raise ValueError('Neighbor augmentation is evaluation-only')
        if sampling_unit not in ('query', 'record'):
            raise ValueError('sampling_unit must be query or record')
        self.sampling_unit = sampling_unit if training else 'record'
        self.groups = list(query_groups(records).values()) if self.sampling_unit == 'query' else None
        self.epoch = 0
        rng = np.random.default_rng(seed)
        self.anchor_offsets = [int(rng.integers(0, len(rows))) for rows in (self.groups or [])]
        self.known = {}
        for r in records:
            key = (r['scene'], r['category'], normalized(r['text']))
            self.known.setdefault(key, {})[r['frame']] = r['mask']
            if len(r['context_frames']) < num_views - 1:
                raise ValueError(f'Not enough unique context views for {r["id"]}')

    def __len__(self):
        return len(self.groups) if self.groups is not None else len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def anchor_record(self, idx):
        if self.groups is None:
            return self.records[idx]
        rows = self.groups[idx]
        # Seeded initial frame, then rotate across frames over epochs.
        return rows[(self.anchor_offsets[idx] + self.epoch) % len(rows)]

    def __getitem__(self, idx):
        record = self.anchor_record(idx)
        candidates = [i for i in record['context_frames'] if i != record['frame']]
        if len(candidates) < self.num_views - 1:
            raise ValueError('Not enough distinct context frames')
        if self.training:
            chosen = np.random.choice(candidates, self.num_views - 1, replace=False).tolist()
            frames = [record['frame']] + chosen
        else:
            frames = select_eval_frames(record, self.num_views, self.eval_neighbor_radius,
                                        self.eval_neighbor_step)
        known = self.known[(record['scene'], record['category'], normalized(record['text']))]
        images, masks, supervised = [], [], []
        for i in frames:
            path = known.get(i) if self.training else (record['mask'] if i == record['frame'] else None)
            rgb, mask = preprocess(record['images'][i], path, self.width, self.height,
                                   self.mask_size_policy, self.max_size_difference)
            images.append(rgb); masks.append(mask); supervised.append(path is not None)
        text = self.tokenizer(record['text'], max_length=64, padding='max_length', truncation=True, return_tensors='pt')
        return dict(images=torch.stack(images), masks=torch.stack(masks),
                    supervised=torch.tensor(supervised), input_ids=text['input_ids'][0],
                    attention_mask=text['attention_mask'][0], id=record['id'],
                    query_key='\t'.join(query_key(record)), scene=record['scene'],
                    input_frame_ids=torch.tensor(frames, dtype=torch.long))

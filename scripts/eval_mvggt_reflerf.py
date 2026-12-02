"""Image-conditioned MVGGT or Omega-GS referring evaluation on Ref-LERF."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/vggt-omega'))
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

RAMEN_TEST_IDS = (6, 24, 60, 65, 81, 119, 128)
SCENE_TEST_IDS = {
    'ramen': RAMEN_TEST_IDS,
    'figurines': (83, 97, 146, 179),
    'teatime': (2, 25, 43, 107, 129, 140),
    'waldo': (19, 35, 67, 105, 162),
    'waldo_kitchen': (19, 35, 67, 105, 162),
}


def frame_id(path):
    match = re.search(r'(\d+)$', Path(path).stem)
    if not match:
        raise ValueError(f'Cannot determine frame index: {path}')
    return int(match[1])


def collect_records(scene, test_ids=RAMEN_TEST_IDS):
    scene = Path(scene)
    images = {}
    for path in sorted((scene / 'images').iterdir()):
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            idx = frame_id(path)
            if idx in images:
                raise ValueError(f'Ambiguous duplicate image frame {idx}')
            images[idx] = path
    missing = set(test_ids) - images.keys()
    if missing:
        raise FileNotFoundError(f'Missing test image indices: {sorted(missing)}')
    mask_root = scene / 'gt_mask' if (scene / 'gt_mask').is_dir() else scene / 'mask'
    records = []
    for idx in test_ids:
        image = images[idx]
        # Explicitly prefer held-out expression annotations over train_json.
        candidates = [scene / folder / (stem + '.json')
                      for folder in ('json/test_json', 'test_json', 'json/train_json', 'train_json')
                      for stem in dict.fromkeys((image.stem, f'frame_{idx:05d}'))]
        annotation = next((p for p in candidates if p.is_file()), None)
        if annotation is None:
            raise FileNotFoundError(f'No referring annotation for {image.name}; checked {candidates}')
        data = json.loads(annotation.read_text(encoding='utf-8'))
        for object_index, obj in enumerate(data['object']):
            mask = mask_root / obj['segmentation']
            if not mask.is_file():
                raise FileNotFoundError(mask)
            sentences = obj['sentence']
            if isinstance(sentences, str):
                sentences = [sentences]
            for sentence_index, sentence in enumerate(sentences):
                if not isinstance(sentence, str) or not sentence.strip():
                    raise ValueError(f'Invalid sentence in {annotation}')
                records.append(dict(id=f'{idx:05d}_o{object_index:03d}_q{sentence_index:03d}',
                    frame_id=idx, image=str(image), annotation=str(annotation),
                    gt=str(mask), category=str(obj.get('category', object_index)), text=sentence))
    if not records:
        raise ValueError('No test referring expressions found')
    return images, records


def select_views(images, target_id, count, test_ids=RAMEN_TEST_IDS):
    # No target masks or object labels are used to select context images.
    candidates = sorted(idx for idx in images if idx not in set(test_ids))
    if count < 1 or count - 1 > len(candidates):
        raise ValueError('num_views exceeds available training-context frames')
    context = [] if count == 1 else [candidates[i] for i in
                np.linspace(0, len(candidates) - 1, count - 1).round().astype(int)]
    return [images[target_id]] + [images[idx] for idx in context]


def letterbox(path, width, height, mode='letterbox'):
    with Image.open(path) as source:
        image = source.convert('RGB')
    original_size = image.size
    if mode == 'resize':
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(image).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float() / 255., (width, height), original_size
    scale = min(width / image.width, height / image.height)
    rw, rh = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    image = image.resize((rw, rh), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (width, height))
    canvas.paste(image, (0, 0))
    array = np.asarray(canvas).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255., (rw, rh), original_size


def mvggt_view(path, width, height, mask_path=None):
    """Use the ScanNet eval resize/crop utilities for RGB and optional GT."""
    from mvggt.utils import cropping
    with Image.open(path) as source:
        image = source.convert('RGB').resize((640, 480), Image.Resampling.LANCZOS)
    instance = None
    if mask_path is not None:
        with Image.open(mask_path) as source:
            instance = np.asarray(source.convert('L').resize((640, 480), Image.Resampling.NEAREST))
    # Intrinsics only track the shared center crop here. The model predicts cameras.
    intrinsics = np.array([[1., 0., 320.], [0., 1., 240.], [0., 0., 1.]], dtype=np.float32)
    depth = np.zeros((480, 640), dtype=np.float32)
    size = (width, height)
    image, depth, intrinsics, _, _, instance = cropping.rescale_image_depthmap(
        image, depth, intrinsics, size, instance_map=instance)
    cropped_intrinsics = cropping.camera_matrix_of_crop(intrinsics, image.size, size, offset_factor=.5)
    box = cropping.bbox_from_intrinsics_in_out(intrinsics, cropped_intrinsics, size)
    image, _, _, _, _, instance = cropping.crop_image_depthmap(
        image, depth, intrinsics, box, instance_map=instance)
    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.
    return tensor, None if instance is None else instance > 0


def binary_iou(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError(f'Mask shape mismatch: {prediction.shape} vs {target.shape}')
    if not target.any():
        return None  # Match ReferSplat test_miou.py: empty GT excluded.
    intersection = np.logical_and(prediction, target).sum()
    union = np.logical_or(prediction, target).sum()
    return float(intersection / union)


def load_mvggt(checkpoint, text_model, device):
    from mvggt.models.mvggt_training import MVGGT
    path = Path(checkpoint)
    if path.is_dir():
        path = next((path / name for name in ('model.safetensors', 'pytorch_model.bin')
                     if (path / name).is_file()), path / 'model.safetensors')
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('model', 'state_dict'):
        if key in state and isinstance(state[key], dict):
            state = state[key]
    if all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    if not any(k.startswith('multimodal_decoder.') for k in state):
        raise ValueError('Expected trained original MVGGT referring weights, not Pi3-only or Omega weights')
    model = MVGGT(use_referring_segmentation=True, freeze_visual_modules=True,
                  text_model_name=text_model, pretrained_model_name_or_path=None)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, help='Ref-LERF ramen directory')
    parser.add_argument('--checkpoint', help='Full trained referring checkpoint file/directory')
    parser.add_argument('--referring-checkpoint', help='Transfer only branch.* from a trained Omega 2D referring model')
    parser.add_argument('--model-type', choices=['mvggt', 'omega-native', 'omega-probability-gs', 'omega-feature-gs'], default='mvggt')
    parser.add_argument('--gs-checkpoint', help='Original full frozen GS reconstruction checkpoint')
    parser.add_argument('--semantic-dim', type=int, default=64)
    parser.add_argument('--semantic-hidden-dim', type=int, default=128)
    parser.add_argument('--gaussian-hidden-dim', type=int, default=256)
    parser.add_argument('--sh-degree', type=int, default=4)
    parser.add_argument('--voxel-size', type=float, default=.002)
    parser.add_argument('--branch-start', choices=['initial_tokens', 'pretrained_input'], default='initial_tokens')
    parser.add_argument('--branch-inter-frame-mode', choices=['native', 'global'], default='native')
    parser.add_argument('--pwam-token-scope', choices=['all', 'patch'], default='all')
    parser.add_argument('--semantic-fusion', choices=['voxel', 'geometry'], default='voxel')
    parser.add_argument('--geometry-relative-tolerance', type=float, default=.05)
    parser.add_argument('--geometry-absolute-tolerance', type=float, default=.01)
    parser.add_argument('--geometry-min-views', type=int, default=2)
    parser.add_argument('--geometry-chunk-size', type=int, default=65536)
    parser.add_argument('--text-model', default='./ckpts/roberta-base')
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-views', type=int, default=4)
    parser.add_argument('--width', type=int, default=518)
    parser.add_argument('--height', type=int, default=336)
    parser.add_argument('--image-preprocessing', choices=['letterbox', 'resize', 'mvggt'], default='letterbox')
    parser.add_argument('--mask-source', choices=['rendered', 'direct'], default='rendered')
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
    parser.add_argument('--test-ids', type=int, nargs='+',
                        help='Override official test frames inferred from the scene directory name')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--max-records', type=int, default=0, help='Limit queries for diagnostics; 0 evaluates all')
    args = parser.parse_args()
    if args.test_ids is None:
        scene_name = Path(args.scene).name
        if scene_name not in SCENE_TEST_IDS:
            parser.error(f'Unknown scene {scene_name!r}; supply --test-ids explicitly')
        args.test_ids = list(SCENE_TEST_IDS[scene_name])
    is_gs = args.model_type in ('omega-probability-gs', 'omega-feature-gs')
    patch_size = 14 if args.model_type == 'mvggt' else 16
    if args.width < 1 or args.height < 1 or args.width % patch_size or args.height % patch_size:
        parser.error(f'Image dimensions must be positive multiples of patch size {patch_size}')
    if not 0 < args.threshold < 1:
        parser.error('threshold must lie in (0, 1)')
    if args.checkpoint and args.referring_checkpoint:
        parser.error('Choose --checkpoint OR --referring-checkpoint, not both')
    if args.referring_checkpoint and args.model_type != 'omega-probability-gs':
        parser.error('2D branch transfer requires --model-type omega-probability-gs; a feature-GS MLP needs trained weights')
    if args.semantic_fusion == 'geometry' and args.model_type != 'omega-probability-gs':
        parser.error('Geometry probability fusion requires --model-type omega-probability-gs')
    images, records = collect_records(args.scene, args.test_ids)
    if args.max_records < 0:
        parser.error('max-records must be nonnegative')
    if args.max_records:
        records = records[:args.max_records]
    output = Path(args.output)
    if (output / 'manifest.json').exists():
        parser.error('Output already contains a manifest; use a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    for record in records:
        record['input_views'] = [str(p) for p in select_views(images, record['frame_id'], args.num_views, args.test_ids)]
    manifest = dict(protocol=('image-conditioned 2D referring; target RGB is an input'
                             if not is_gs or args.mask_source == 'direct'
                             else 'image-conditioned GS-rendered referring; target RGB is an input; predicted cameras'),
                    queries='every sentence; no category-based filename overwrites',
                    evaluation_grid=('MVGGT cropped input grid' if args.image_preprocessing == 'mvggt'
                                     else 'original GT grid'),
                    mask_source=args.mask_source,
                    arguments=vars(args), records=records)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.dry_run:
        print(f'Prepared {len(records)} image-expression records from {len(args.test_ids)} test views')
        return
    if not (args.checkpoint or args.referring_checkpoint) or not Path(args.text_model).is_dir():
        parser.error('Provide --checkpoint or --referring-checkpoint and an existing local --text-model directory')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    if args.model_type == 'mvggt':
        model = load_mvggt(args.checkpoint, args.text_model, args.device)
    elif args.model_type == 'omega-native':
        if not args.checkpoint:
            parser.error('omega-native requires the complete 2D referring --checkpoint')
        from mvggt.models.omg_referring import OMGReferringModel
        from mvggt.models.omg_rendered_referring import resolve_gs_checkpoint
        checkpoint = resolve_gs_checkpoint(args.checkpoint)
        model = OMGReferringModel(
            backbone_checkpoint=checkpoint, ckpt=checkpoint,
            text_model_name=args.text_model, decoder_type='omega',
            branch_start=args.branch_start,
            branch_inter_frame_mode=args.branch_inter_frame_mode,
            pwam_token_scope=args.pwam_token_scope,
            use_checkpoint=False).to(args.device).eval()
    else:
        if not args.gs_checkpoint:
            parser.error('Omega-GS requires --gs-checkpoint')
        from mvggt.models.omg_rendered_referring import OMGRenderedReferringModel
        model = OMGRenderedReferringModel(
            gs_checkpoint=args.gs_checkpoint, ckpt=args.checkpoint,
            referring_checkpoint=args.referring_checkpoint, text_model_name=args.text_model,
            semantic_mode='feature' if args.model_type == 'omega-feature-gs' else 'probability',
            semantic_dim=args.semantic_dim, semantic_hidden_dim=args.semantic_hidden_dim,
            gaussian_hidden_dim=args.gaussian_hidden_dim, sh_degree=args.sh_degree,
            voxel_size=args.voxel_size, branch_start=args.branch_start,
            branch_inter_frame_mode=args.branch_inter_frame_mode,
            pwam_token_scope=args.pwam_token_scope,
            semantic_fusion=args.semantic_fusion,
            geometry_relative_tolerance=args.geometry_relative_tolerance,
            geometry_absolute_tolerance=args.geometry_absolute_tolerance,
            geometry_min_views=args.geometry_min_views,
            geometry_chunk_size=args.geometry_chunk_size,
            verify_referring_backbone=bool(args.referring_checkpoint),
            decoder_type='omega', use_checkpoint=False).to(args.device).eval()
    amp = args.precision == 'bf16'
    if amp and not str(args.device).startswith('cuda'):
        parser.error('Use --precision fp32 for CPU evaluation')
    (output / 'pred').mkdir()
    (output / 'gt').mkdir()
    if is_gs:
        (output / 'direct_pred').mkdir()
        (output / 'probability').mkdir()
    rows = []
    with torch.inference_mode():
        for i, record in enumerate(records):
            if args.image_preprocessing == 'mvggt':
                target, cropped_gt = mvggt_view(record['image'], args.width, args.height, record['gt'])
                tensors = [target] + [mvggt_view(p, args.width, args.height)[0]
                                      for p in record['input_views'][1:]]
                batch = torch.stack(tensors)[None].to(args.device)
            else:
                processed = [letterbox(p, args.width, args.height, args.image_preprocessing)
                             for p in record['input_views']]
                batch = torch.stack([x[0] for x in processed])[None].to(args.device)
            tokens = tokenizer(record['text'], padding='max_length', truncation=True,
                               max_length=64, return_tensors='pt').to(args.device)
            with torch.autocast(device_type=torch.device(args.device).type,
                                dtype=torch.bfloat16, enabled=amp):
                prediction = model(batch, input_ids=tokens['input_ids'], attention_mask=tokens['attention_mask'])
            if args.image_preprocessing == 'mvggt':
                rw, rh = args.width, args.height
                gt = cropped_gt
            else:
                rw, rh = processed[0][1]
                ow, oh = processed[0][2]
                with Image.open(record['gt']) as source:
                    gt = np.asarray(source.convert('L')) > 0
            gh, gw = gt.shape
            if args.image_preprocessing != 'mvggt' and abs((gw / gh) / (ow / oh) - 1) > .01:
                raise ValueError(f'GT and image aspect ratios differ: {record["gt"]} vs {record["image"]}')
            mask_key = ('direct_referring_mask_pred' if args.mask_source == 'direct'
                        and is_gs else 'referring_mask_pred')
            logits = prediction[mask_key][0, 0, :rh, :rw].float()[None, None]
            probability = F.interpolate(logits, size=(gh, gw), mode='bilinear', align_corners=False)[0, 0].sigmoid()
            if not torch.isfinite(probability).all():
                raise FloatingPointError(f'Non-finite rendered probabilities for {record["id"]}')
            pred = probability.cpu().numpy() > args.threshold
            score = binary_iou(pred, gt)
            for folder, mask in [('pred', pred), ('gt', gt)]:
                Image.fromarray(mask.astype(np.uint8) * 255).save(output / folder / (record['id'] + '.png'))
            rows.append(dict(id=record['id'], frame_id=record['frame_id'], text=record['text'],
                             category=record['category'], iou=score, empty_gt=score is None,
                             gt_foreground_pixels=int(gt.sum()), pred_foreground_pixels=int(pred.sum()),
                             intersection_pixels=int(np.logical_and(pred, gt).sum()),
                             probability_min=float(probability.min()),
                             probability_max=float(probability.max()),
                             probability_mean=float(probability.mean())))
            if is_gs:
                direct_logits = prediction['direct_referring_mask_pred'][0, 0, :rh, :rw].float()[None, None]
                direct_prob = F.interpolate(direct_logits, size=(gh, gw), mode='bilinear', align_corners=False)[0, 0].sigmoid()
                if not torch.isfinite(direct_prob).all():
                    raise FloatingPointError(f'Non-finite direct probabilities for {record["id"]}')
                direct_pred = direct_prob.cpu().numpy() > args.threshold
                rows[-1]['direct_iou'] = binary_iou(direct_pred, gt)
                rows[-1].update(direct_foreground_pixels=int(direct_pred.sum()),
                                direct_probability_min=float(direct_prob.min()),
                                direct_probability_max=float(direct_prob.max()),
                                direct_probability_mean=float(direct_prob.mean()))
                Image.fromarray(direct_pred.astype(np.uint8) * 255).save(output / 'direct_pred' / (record['id'] + '.png'))
                Image.fromarray((probability.cpu().numpy() * 255).round().astype(np.uint8)).save(
                    output / 'probability' / (record['id'] + '.png'))
            print(f'[{i+1}/{len(records)}] {record["id"]}: {score}')
    valid = [row['iou'] for row in rows if row['iou'] is not None]
    summary = dict(protocol=manifest['protocol'], evaluated=len(valid), empty_gt=len(rows)-len(valid),
                   mean_iou=float(np.mean(valid)) if valid else None,
                   acc25=float(np.mean(np.asarray(valid) >= .25)) if valid else None,
                   acc50=float(np.mean(np.asarray(valid) >= .5)) if valid else None)
    if is_gs:
        direct_valid = [row['direct_iou'] for row in rows if row['direct_iou'] is not None]
        summary['direct_mean_iou'] = float(np.mean(direct_valid)) if direct_valid else None
    with (output / 'per_query.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

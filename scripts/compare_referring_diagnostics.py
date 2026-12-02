"""Paired MVGGT/Pi3 vs Omega-native probes on a single immutable batch cache.

No optimizer, clipping or parameter update. Run each model separately to bound VRAM.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/vggt-omega')]
import numpy as np
import torch
from utils.referring_diagnostics import ReferringDiagnostics


def fingerprint(batch):
    digest = hashlib.sha256()
    for key in ('images', 'gt', 'input_ids', 'attention_mask'):
        value = batch[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def prepare_config(args, config_dir=None):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(config_dir or ROOT / 'configs'), version_base='1.2'):
        cfg = compose(config_name='default', overrides=['train=train_mvggt_refer_lowres'])
    # Official and modified checkouts define different optional keys. Apply
    # typed values after composition, accepting either present or absent keys.
    values = {
        'model.text_model_name': args.text_model,
        'test_dataset.ScanNet.text_model_name': args.text_model,
        'test_dataset.ScanNet.data_root': args.data_root,
        'test.num_workers': 0,
        'test.batch_size': 1,
        'test.max_img_per_gpu': args.views,
        'test.image_num_range': [args.views, args.views],
        'test.resolution': [[args.width, args.height]],
        'work_dir': str(ROOT),
    }
    for key, value in values.items():
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    return cfg


def prepare_batches(cfg, args):
    import hydra
    from datasets.base.base_dataset import unified_collate_fn
    # Avoid version-dependent dynamic sampler defaults and multiprocessing
    # kwargs. A diagnostic cache only needs a few exact batch-size-1 samples.
    dataset = hydra.utils.instantiate(cfg.test_dataset.ScanNet,
                                     resolution=[[args.width, args.height]])
    if hasattr(dataset, 'convert_attributes'):
        dataset.convert_attributes()
    print(f'[Paired probe] Direct sampling: views={args.views}, '
          f'resolution={args.width}x{args.height}, batch_size=1, no DataLoader')
    strategy = getattr(args, 'sample_strategy', 'sequential')
    maximum = min(getattr(args, 'max_candidates', args.samples), len(dataset))
    indices = (np.linspace(0, len(dataset)-1, maximum).round().astype(int).tolist()
               if strategy == 'spread' else list(range(maximum)))
    accepted = 0
    for index in indices:
        views, text = unified_collate_fn([dataset[(index, 0, args.views)]])
        if len(views) != args.views:
            raise ValueError(f'Requested {args.views} views but dataset returned {len(views)}')
        for view in views:
            if tuple(view['img'].shape) != (1, 3, args.height, args.width):
                raise ValueError(f'Unexpected input shape: {tuple(view["img"].shape)}')
        visible = sum(bool((view['referring_mask'] > 0).any()) for view in views) if getattr(args, 'min_visible_views', 0) else None
        if visible is not None and visible < args.min_visible_views:
            continue
        text['_probe_dataset_index'] = index
        yield views, text
        accepted += 1
        if accepted >= args.samples:
            break
    if accepted < args.samples:
        print(f'[Paired probe] Accepted {accepted}/{args.samples}; increase --max-candidates if needed')


def prepare(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = prepare_config(args)
    records = []
    for views, text in prepare_batches(cfg, args):
        record = dict(images=torch.stack([v['img'] for v in views], 1).cpu(),
                      gt=torch.stack([v['referring_mask'] for v in views], 1).cpu(),
                      input_ids=text['input_ids'].cpu(), attention_mask=text['attention_mask'].cpu())
        record['dataset_index'] = text['_probe_dataset_index']
        record['fingerprint'] = fingerprint(record)
        records.append(record)
        if len(records) >= args.samples:
            break
    if not records:
        raise ValueError('Empty dataset')
    path = Path(args.cache)
    if path.exists():
        raise FileExistsError('Use a new cache path; do not overwrite paired samples')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(records=records, seed=args.seed, text_model=args.text_model,
                    data_root=args.data_root, width=args.width, height=args.height,
                    views=args.views), path)
    print(f'Saved {len(records)} identical-input cases to {path}')


def run(args):
    from transformers import AutoTokenizer
    from mvggt.models.omg_referring import OMGReferringModel
    from mvggt.models.loss import ReferringMaskLoss
    from scripts.eval_mvggt_reflerf import load_mvggt
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cache = torch.load(args.cache, map_location='cpu', weights_only=True)
    for record in cache['records']:
        if fingerprint(record) != record['fingerprint']:
            raise ValueError('Batch cache fingerprint mismatch')
    if args.model_type == 'mvggt':
        model = load_mvggt(args.checkpoint, args.text_model, args.device)
    else:
        if not args.backbone_checkpoint:
            raise ValueError('Omega-native requires --backbone-checkpoint')
        model = OMGReferringModel(backbone_checkpoint=args.backbone_checkpoint,
            text_model_name=args.text_model, ckpt=args.checkpoint,
            branch_start='initial_tokens', decoder_type='omega', use_checkpoint=False,
            pwam_token_scope=getattr(args, 'pwam_token_scope', 'all'),
            branch_inter_frame_mode=getattr(args, 'branch_inter_frame_mode', 'native')).to(args.device).eval()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    amp = args.precision == 'bf16'
    if amp and torch.device(args.device).type != 'cuda':
        raise ValueError('CPU probe requires --precision fp32')
    summaries = []
    for case, record in enumerate(cache['records']):
        images = record['images'].to(args.device)
        target = record['gt'].to(args.device)
        ids = record['input_ids'].to(args.device)
        word_mask = record['attention_mask'].to(args.device)
        views = [{'referring_mask': target[:, i]} for i in range(target.shape[1])]
        text = dict(input_ids=ids, attention_mask=word_mask)
        for label, auxiliary_weight in (('final_only', 0.), ('with_auxiliary', args.aux_weight)):
            model.zero_grad(set_to_none=True)
            diagnostics = ReferringDiagnostics(model, output / f'case_{case:03d}' / label,
                                               max_steps=1, max_words=args.max_words)
            diagnostics.begin(0, images, views, text)
            with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp):
                prediction = model(images, input_ids=ids, attention_mask=word_mask)
                loss, metrics = ReferringMaskLoss(layer_weight=auxiliary_weight)(
                    prediction, {'referring_masks': target})
            diagnostics.observe_predictions(prediction)
            if not diagnostics.attentions:
                diagnostics.close()
                raise RuntimeError('No PWAM attention captured. Upload the latest utils/referring_diagnostics.py')
            loss.backward()
            diagnostics.write()
            diagnostics.close()
            summaries.append(dict(case=case, fingerprint=record['fingerprint'], objective=label,
                loss=float(loss.detach()), iou=float(metrics['refer_iou_score']),
                text=tokenizer.decode(ids[0], skip_special_tokens=True),
                tokens=tokenizer.convert_ids_to_tokens(ids[0].tolist())))
            del prediction, loss, diagnostics
        if args.counterfactual_text:
            changed = tokenizer(args.counterfactual_text, max_length=ids.shape[-1], padding='max_length',
                                truncation=True, return_tensors='pt').to(args.device)
            with torch.no_grad(), torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp):
                original = model(images, input_ids=ids, attention_mask=word_mask)['referring_mask_pred'].float().sigmoid()
                swapped = model(images, input_ids=changed['input_ids'], attention_mask=changed['attention_mask'])['referring_mask_pred'].float().sigmoid()
            summaries[-1]['text_swap_probability_mae'] = (original - swapped).abs().mean().item()
            summaries[-1]['counterfactual_text'] = args.counterfactual_text
    (output / 'summary.json').write_text(json.dumps(dict(model_type=args.model_type,
        checkpoint=args.checkpoint, precision=args.precision, aux_weight=args.aux_weight,
        pwam_token_scope=getattr(args, 'pwam_token_scope', 'all'),
        branch_inter_frame_mode=getattr(args, 'branch_inter_frame_mode', 'native'),
        model_mode='eval with gradients; no updates',
        records=summaries), ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wrote paired diagnostics to {output}')


def compare(args):
    left, right = Path(args.mvggt_output), Path(args.omega_output)
    summaries = [json.loads((p / 'summary.json').read_text(encoding='utf-8')) for p in (left, right)]
    if summaries[0]['model_type'] != 'mvggt' or summaries[1]['model_type'] != 'omega-native':
        raise ValueError('Expected MVGGT output first and Omega-native second')
    if summaries[0]['precision'] != summaries[1]['precision']:
        raise ValueError('Precision must match')
    if summaries[0].get('aux_weight') != summaries[1].get('aux_weight'):
        raise ValueError('Auxiliary loss weights must match')
    keys = [[(r['case'], r['objective'], r['fingerprint']) for r in s['records']] for s in summaries]
    if keys[0] != keys[1]:
        raise ValueError('Cases, objectives or input fingerprints differ')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    from PIL import Image, ImageDraw
    for case, objective, fingerprint_value in keys[0]:
        folders = [p / f'case_{case:03d}' / objective / 'diagnostics/step_00000000' for p in (left, right)]
        reports = [json.loads((p / 'report.json').read_text()) for p in folders]
        for group in sorted(set(reports[0]['groups']) & set(reports[1]['groups'])):
            a, b = (r['groups'][group] for r in reports)
            rows.append(dict(case=case, objective=objective, group=group,
                mvggt_grad_rms=a['grad_rms'], omega_grad_rms=b['grad_rms'],
                mvggt_grad_weight_ratio=a['grad_weight_ratio'], omega_grad_weight_ratio=b['grad_weight_ratio'],
                mvggt_missing_fraction=a['missing_grad'] / a['parameters'],
                omega_missing_fraction=b['missing_grad'] / b['parameters']))
        destination = output / f'case_{case:03d}' / objective
        destination.mkdir(parents=True, exist_ok=True)
        for image_path in folders[0].glob('*.png'):
            other_name = image_path.name if image_path.name.startswith('mask_') else 'branch.' + image_path.name
            other = folders[1] / other_name
            if not other.is_file():
                continue
            with Image.open(image_path) as first, Image.open(other) as second:
                size = (max(first.width, second.width), max(first.height, second.height))
                canvas = Image.new('RGB', (size[0] * 2, size[1] + 24), 'white')
                canvas.paste(first.convert('RGB').resize(size), (0, 24))
                canvas.paste(second.convert('RGB').resize(size), (size[0], 24))
                draw = ImageDraw.Draw(canvas)
                draw.text((4, 4), 'MVGGT', fill='black')
                draw.text((size[0] + 4, 4), 'Omega native', fill='black')
                canvas.save(destination / image_path.name)
    if rows:
        with (output / 'gradient_comparison.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / 'paired_summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wrote comparison CSV and paired maps to {output}; displayed word maps use separate normalization')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'compare'])
    parser.add_argument('--cache')
    parser.add_argument('--text-model')
    parser.add_argument('--mvggt-output')
    parser.add_argument('--omega-output')
    parser.add_argument('--data-root')
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--sample-strategy', choices=['spread', 'sequential'], default='spread')
    parser.add_argument('--max-candidates', type=int, default=64)
    parser.add_argument('--min-visible-views', type=int, default=1)
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model-type', choices=['mvggt', 'omega-native'])
    parser.add_argument('--checkpoint')
    parser.add_argument('--backbone-checkpoint')
    parser.add_argument('--pwam-token-scope', choices=['all', 'patch'], default='all')
    parser.add_argument('--branch-inter-frame-mode', choices=['native', 'global'], default='native')
    parser.add_argument('--output')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
    parser.add_argument('--aux-weight', type=float, default=.5)
    parser.add_argument('--max-words', type=int, default=32)
    parser.add_argument('--counterfactual-text')
    args = parser.parse_args()
    if args.mode == 'compare':
        if not args.mvggt_output or not args.omega_output or not args.output:
            parser.error('compare requires mvggt-output, omega-output and output')
        compare(args)
        return
    if not args.cache or not args.text_model:
        parser.error('prepare/run requires cache and text-model')
    if args.mode == 'prepare':
        if not args.data_root or args.samples < 1 or args.views < 1:
            parser.error('prepare requires data-root and positive samples/views')
        if min(args.width, args.height) < 1 or args.width % 112 or args.height % 112:
            parser.error('Use shared dimensions divisible by 112 (LCM of Pi3 patch14 and Omega patch16)')
        prepare(args)
    else:
        if not args.model_type or not args.checkpoint or not args.output:
            parser.error('run requires model-type, checkpoint and output')
        run(args)


if __name__ == '__main__':
    main()

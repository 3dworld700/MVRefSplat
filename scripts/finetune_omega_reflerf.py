"""Standalone Ref-LERF adaptation; official test queries never select checkpoints."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/vggt-omega')]
from utils.reflerf_index import build_index, serializable_records, validation_anchors, query_groups


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/omega_reflerf_finetune.yaml')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--train-mask-root', type=Path)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--gs-checkpoint')
    parser.add_argument('--referring-checkpoint', help='2D referring checkpoint: transfer branch.* only')
    parser.add_argument('--checkpoint', help='Full Omega rendered-referring model, mutually exclusive with branch transfer')
    parser.add_argument('--text-model')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--num-views', type=int, help='Base input budget before neighbor augmentation')
    parser.add_argument('--eval-neighbor-radius', type=int, help='Append up to this many neighbors on each side of the test anchor')
    parser.add_argument('--eval-neighbor-step', type=int, help='Frame-ID spacing for appended neighbors; default 1')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--steps-per-epoch', type=int, help='-1 traverses the entire training loader')
    parser.add_argument('--sampling-unit', choices=['query', 'record'], help='query balances expressions; record traverses frame-expression pairs')
    parser.add_argument('--mask-size-policy', choices=['strict', 'resize-small'], help='Opt-in nearest-neighbor alignment for small same-FOV size differences')
    parser.add_argument('--audit-only', action='store_true', help='No torch, tokenizer, CUDA or model weights needed')
    parser.add_argument('--eval-only', action='store_true', help='Explicit official test evaluation, image-conditioned')
    missing_policy = parser.add_mutually_exclusive_group()
    missing_policy.add_argument('--allow-missing-training-masks', action='store_true', help='Adapt on available masks only; logged in manifest')
    missing_policy.add_argument('--require-all-training-masks', action='store_true', help='Stop if any eligible training mask is missing')
    return parser.parse_args()


def evaluate(model, loader, device, precision, export=None):
    import torch
    import numpy as np
    from PIL import Image
    model.eval()
    rendered, direct, empty = [], [], 0
    scene_values, query_rows = {}, []
    if export:
        for sub in ('pred', 'direct_pred', 'gt'):
            (export / sub).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == 'cuda' and precision == 'bf16'):
                pred = model(batch['images'].to(device), input_ids=batch['input_ids'].to(device),
                             attention_mask=batch['attention_mask'].to(device))
            # Only anchor view is evaluated. Context RGB can be an input, its GT is never read.
            gt = batch['masks'][:, 0].bool()
            rp = pred['rendered_referring_mask_pred'][:, 0].float().sigmoid().cpu() >= .5
            dp = pred['direct_referring_mask_pred'][:, 0].float().sigmoid().cpu() >= .5
            for i, name in enumerate(batch['id']):
                scene = batch['scene'][i]
                input_frames = batch.get('input_frame_ids')
                provenance = (dict(input_frame_ids=json.dumps(input_frames[i].tolist()),
                                   num_input_views=int(input_frames.shape[1]))
                              if input_frames is not None else {})
                bucket = scene_values.setdefault(scene, dict(rendered=[], direct=[], empty_gt=0))
                if export:
                    for folder, mask in [('pred', rp[i]), ('direct_pred', dp[i]), ('gt', gt[i])]:
                        Image.fromarray(mask.numpy().astype(np.uint8)*255).save(export / folder / f'{name}.png')
                if not gt[i].any():
                    empty += 1
                    bucket['empty_gt'] += 1
                    query_rows.append(dict(scene=scene, id=name, empty_gt=True, **provenance,
                                           rendered_iou=None, direct_iou=None))
                    continue
                row = dict(scene=scene, id=name, empty_gt=False, **provenance)
                for source, target_list, mask in (('rendered', rendered, rp[i]), ('direct', direct, dp[i])):
                    value = float((mask & gt[i]).sum() / (mask | gt[i]).sum())
                    target_list.append(value)
                    bucket[source].append(value)
                    row[source+'_iou'] = value
                query_rows.append(row)
    if not rendered:
        raise ValueError('No nonempty GT masks remain after preprocessing')
    def stats(values):
        if not values:
            return dict(mean_iou=None, acc25=None, acc50=None)
        a = np.asarray(values)
        return dict(mean_iou=float(a.mean()), acc25=float((a >= .25).mean()), acc50=float((a >= .5).mean()))
    per_scene = {scene: dict(evaluated=len(bucket['rendered']), empty_gt=bucket['empty_gt'],
                            rendered=stats(bucket['rendered']), direct=stats(bucket['direct']))
                 for scene, bucket in sorted(scene_values.items())}
    nonempty_scenes = [scene for scene, values in per_scene.items() if values['evaluated']]
    scene_macro = dict(evaluated_scenes=len(nonempty_scenes),
        excluded_empty_scenes=[scene for scene in per_scene if scene not in nonempty_scenes],
        aggregation='equal-weight mean over scenes with nonempty GT; not pooled query average')
    for source in ('rendered', 'direct'):
        scene_macro[source] = {metric: float(np.mean([per_scene[scene][source][metric]
            for scene in nonempty_scenes])) for metric in ('mean_iou', 'acc25', 'acc50')}
    result = dict(protocol='image-conditioned GS referring; target RGB is an input; predicted cameras; ScanNet-style cropped grid',
                aggregation='macro mean over expression-anchor-view records; empty GT excluded',
                evaluated=len(rendered), empty_gt=empty, rendered=stats(rendered), direct=stats(direct),
                per_scene=per_scene, scene_macro=scene_macro)
    if export:
        (export/'per_scene').mkdir(exist_ok=True)
        for scene, values in per_scene.items():
            (export/'per_scene'/f'{scene}.json').write_text(json.dumps(values, indent=2), encoding='utf-8')
        with (export/'per_query.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['scene','id','empty_gt','rendered_iou','direct_iou',
                                                       'input_frame_ids','num_input_views'])
            writer.writeheader(); writer.writerows(query_rows)
        fields = ['scope','scene','evaluated','empty_gt'] + [f'{source}_{metric}_percent'
            for source in ('rendered','direct') for metric in ('mean_iou','acc25','acc50')]
        with (export/'scene_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for scope, scene, values in [('scene', s, v) for s,v in per_scene.items()] + [
                    ('overall', 'pooled_queries', result), ('average', 'scene_macro', scene_macro)]:
                row = dict(scope=scope, scene=scene, evaluated=values.get('evaluated', ''),
                           empty_gt=values.get('empty_gt', ''))
                for source in ('rendered','direct'):
                    for metric in ('mean_iou','acc25','acc50'):
                        value = values[source][metric]
                        row[f'{source}_{metric}_percent'] = '' if value is None else f'{100*value:.6f}'
                writer.writerow(row)
    return result


def supervised_loss(prediction, masks, supervised, criterion, cfg):
    """Retain gradients only for labeled views; sum auxiliary layers as in existing GS loss."""
    if not supervised.any():
        raise ValueError('Batch has no supervised views')
    target = {'referring_masks': masks[supervised][:, None]}
    def mask_loss(logits):
        return criterion({'referring_mask_pred': logits[supervised][:, None].float()}, target)[0]
    loss = cfg['render_weight'] * mask_loss(prediction['rendered_referring_mask_pred'])
    loss = loss + cfg['direct_weight'] * mask_loss(prediction['direct_referring_mask_pred'])
    if cfg['layer_weight']:
        loss = loss + cfg['layer_weight'] * sum(mask_loss(p) for p in prediction['layer_referring_mask_preds'])
    return loss


def main():
    import yaml
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    allow_missing = (args.allow_missing_training_masks or cfg.get('allow_missing_training_masks', False)) and not args.require_all_training_masks
    for key in ('data_root', 'train_mask_root', 'scenes', 'gs_checkpoint', 'referring_checkpoint',
                'checkpoint', 'text_model', 'output', 'device', 'epochs', 'steps_per_epoch', 'sampling_unit', 'mask_size_policy',
                'num_views', 'eval_neighbor_radius', 'eval_neighbor_step'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = str(value) if isinstance(value, Path) else value
    cfg.setdefault('eval_neighbor_radius', 0)
    cfg.setdefault('eval_neighbor_step', 1)
    if cfg['eval_neighbor_radius'] < 0 or cfg['eval_neighbor_step'] < 1:
        raise ValueError('Invalid evaluation neighbor radius/step')
    if cfg['eval_neighbor_radius'] and not args.eval_only:
        raise ValueError('Neighbor augmentation requires --eval-only; training is unchanged')
    index = build_index(cfg['data_root'], cfg['scenes'], cfg.get('train_mask_root'),
                        cfg['validation_fraction'], cfg['seed'], progress=True)
    index['validation'] = validation_anchors(index['validation'], cfg.get('validation_views_per_expression', 1))
    print(json.dumps(index['report'], indent=2), flush=True)
    print(f'Internal validation anchors after per-expression cap: {len(index["validation"])}', flush=True)
    coverage = {scene: len(query_groups([r for r in index['train'] if r['scene'] == scene]))
                for scene in cfg['scenes']}
    sampling_unit = cfg.get('sampling_unit', 'record')
    expected_queries = sum(coverage.values())
    examples = expected_queries if sampling_unit == 'query' else len(index['train'])
    steps_per_epoch = examples if cfg['steps_per_epoch'] == -1 else cfg['steps_per_epoch']
    print(json.dumps(dict(sampling_unit=sampling_unit, train_queries_per_scene=coverage,
        total_train_queries=expected_queries, examples_per_epoch=examples,
        updates_per_epoch=steps_per_epoch, full_pass=cfg['steps_per_epoch'] == -1)), flush=True)
    if not args.eval_only:
        skipped = [scene for scene, count in coverage.items() if count == 0]
        if skipped:
            print(f'[Ref-LERF] No usable training queries; skipped scenes: {skipped}', flush=True)
    if args.audit_only:
        return
    if not args.eval_only:
        missing = sum(r['missing_training_masks'] for r in index['report'].values())
        if missing and not allow_missing:
            raise FileNotFoundError(f'{missing} training masks missing. This release may contain test-only mask/. '
                'Supply --train-mask-root with <scene>/<frame>/<object>.png pseudo/GT training masks, '
                'or explicitly --allow-missing-training-masks for a documented subset. Never copy test masks into training.')
        if not index['train'] or not index['validation']:
            raise ValueError('Need training masks for at least two expression groups, with an internal validation split')
    else:
        if not cfg.get('checkpoint'):
            raise ValueError('--eval-only requires --checkpoint pointing to the adapted full model')
        if any(r['test_masks_missing'] for r in index['report'].values()):
            raise FileNotFoundError('Official test GT masks missing')
    if bool(cfg.get('checkpoint')) == bool(cfg.get('referring_checkpoint')):
        raise ValueError('Choose exactly one: full --checkpoint OR 2D --referring-checkpoint')
    if not cfg.get('gs_checkpoint') or not cfg.get('text_model'):
        raise ValueError('Set --gs-checkpoint and --text-model')
    if cfg['epochs'] < 1 or (cfg['steps_per_epoch'] != -1 and cfg['steps_per_epoch'] < 1):
        raise ValueError('epochs must be positive; steps-per-epoch must be -1 or positive')
    for key in ('train_size', 'eval_size'):
        if any(n < 16 or n % 16 for n in cfg[key]):
            raise ValueError(f'{key} must be multiples of Omega patch size 16')
    if cfg['num_views'] < 2:
        raise ValueError('At least two views required by geometry fusion')
    output = Path(cfg['output'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    from utils.reflerf_views import select_eval_frames
    serialized = {s: serializable_records(index[s]) for s in ('train', 'validation', 'test')}
    if args.eval_only:
        for row, record in zip(serialized['test'], index['test']):
            row['input_frame_ids'] = select_eval_frames(record, cfg['num_views'],
                cfg['eval_neighbor_radius'], cfg['eval_neighbor_step'])
            row['input_views'] = [record['images'][i] for i in row['input_frame_ids']]
        counts = [len(r['input_frame_ids']) for r in serialized['test']]
        print(f'[Ref-LERF] Base views={cfg["num_views"]}; neighbor radius={cfg["eval_neighbor_radius"]}; '
              f'actual total views min/max={min(counts)}/{max(counts)}; excludes other official test RGB frames', flush=True)
    manifest = dict(config=cfg, supervision=cfg['supervision_label'],
        sampling_unit=sampling_unit, train_queries_per_scene=coverage,
        updates_per_epoch=steps_per_epoch,
        allow_missing_training_masks=allow_missing,
        split='scene + normalized expression; official test expressions and frames excluded from adaptation',
        report=index['report'], **serialized)
    (output / 'split_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print('[Ref-LERF] Loading training libraries...', flush=True)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from datasets.reflerf_finetune import RefLerfFineTuneDataset
    from mvrefsplat.models.omg_rendered_referring import OMGRenderedReferringModel
    from mvrefsplat.models.loss import ReferringMaskLoss
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; model training requires the server environment')
    print(f'[Ref-LERF] Loading tokenizer: {cfg["text_model"]}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg['text_model'], local_files_only=True, use_fast=True)
    def make_loader(split, training=False):
        width, height = cfg['train_size'] if training else cfg['eval_size']
        dataset = RefLerfFineTuneDataset(index[split], tokenizer, cfg['num_views'], width, height, training,
                                       sampling_unit=sampling_unit, seed=cfg['seed'],
                                       mask_size_policy=cfg.get('mask_size_policy', 'strict'),
                                       max_size_difference=cfg.get('max_mask_size_difference', .02),
                                       eval_neighbor_radius=cfg['eval_neighbor_radius'] if split == 'test' else 0,
                                       eval_neighbor_step=cfg['eval_neighbor_step'])
        return DataLoader(dataset, batch_size=1, shuffle=training, num_workers=cfg['num_workers'])
    print('[Ref-LERF] Loading frozen GS and referring checkpoints; moving model to device...', flush=True)
    model = OMGRenderedReferringModel(gs_checkpoint=cfg['gs_checkpoint'],
        referring_checkpoint=cfg.get('referring_checkpoint'), ckpt=cfg.get('checkpoint'),
        text_model_name=cfg['text_model'], branch_start='initial_tokens',
        branch_inter_frame_mode='global', pwam_token_scope='patch', semantic_mode='probability',
        semantic_fusion=cfg['semantic_fusion'], freeze_referring_branch=False,
        verify_referring_backbone=cfg['verify_referring_backbone']).to(device)
    print('[Ref-LERF] Model ready.', flush=True)
    if any(p.requires_grad for p in model.reconstruction.parameters()):
        raise RuntimeError('Reconstruction must remain frozen')
    if args.eval_only:
        result = evaluate(model, make_loader('test'), device, cfg['precision'], output)
        (output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2)); return

    train_loader, validation_loader = make_loader('train', True), make_loader('validation')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg['lr'],
        total_steps=cfg['epochs'] * steps_per_epoch, pct_start=.1, anneal_strategy='cos', cycle_momentum=False)
    criterion = ReferringMaskLoss(weight_dict={'loss_mask': 1., 'loss_dice': 1.})
    best = -1.
    for epoch in range(cfg['epochs']):
        print(f'[Ref-LERF] Starting epoch {epoch+1}/{cfg["epochs"]}: {steps_per_epoch} updates', flush=True)
        train_loader.dataset.set_epoch(epoch)
        model.train(); iterator = iter(train_loader); total = 0.
        seen_queries, seen_scenes = set(), {}
        for step in range(steps_per_epoch):
            try:
                batch = next(iterator)
            except StopIteration:
                if cfg['steps_per_epoch'] == -1:
                    raise RuntimeError('Full-pass loader ended before expected coverage')
                iterator = iter(train_loader); batch = next(iterator)
            seen_queries.update(batch['query_key'])
            for scene in batch['scene']:
                seen_scenes[scene] = seen_scenes.get(scene, 0) + 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == 'cuda' and cfg['precision'] == 'bf16'):
                prediction = model(batch['images'].to(device), input_ids=batch['input_ids'].to(device),
                                   attention_mask=batch['attention_mask'].to(device))
                # Missing context masks are ignored, never converted into negative labels.
                loss = supervised_loss(prediction, batch['masks'].to(device),
                    batch['supervised'].to(device), criterion, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch+1} step {step+1}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.branch.parameters(), cfg['clip_grad'], error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); total += float(loss.detach())
            if step % cfg['print_every'] == 0:
                print(f'epoch={epoch+1} step={step+1} loss={float(loss.detach()):.5f} grad={float(norm):.3f}', flush=True)
        print('[Ref-LERF] Running internal validation...', flush=True)
        result = evaluate(model, validation_loader, device, cfg['precision'])
        if cfg['steps_per_epoch'] == -1 and len(seen_queries) != expected_queries:
            raise RuntimeError(f'Incomplete query coverage: {len(seen_queries)}/{expected_queries}')
        row = dict(epoch=epoch+1, train_loss=total/steps_per_epoch, validation=result,
                   updates=steps_per_epoch, seen_queries=len(seen_queries), expected_queries=expected_queries,
                   query_coverage=len(seen_queries)/expected_queries, samples_per_scene=seen_scenes)
        print(json.dumps(row), flush=True)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        score = result['rendered']['mean_iou']
        # Save model weights (compatible with eval_mvrefsplat_reflerf.py --checkpoint).
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, output / 'last_model.bin')
        if score > best:
            best = score
            (output / 'best_model').mkdir(exist_ok=True)
            torch.save(state, output / 'best_model/pytorch_model.bin')
            (output / 'best_model/selection.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
        del state
    print(f'Finished. Best internal validation rendered mIoU={best:.5f}. Official test was not evaluated.')


if __name__ == '__main__':
    main()

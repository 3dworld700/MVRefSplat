"""Dependency-free Ref-LERF split and annotation auditing (never falls back to test labels)."""
import hashlib
import json
import re
from pathlib import Path

TEST_IDS = {'ramen': (6, 24, 60, 65, 81, 119, 128),
            'figurines': (83, 97, 146, 179),
            'teatime': (2, 25, 43, 107, 129, 140),
            'waldo_kitchen': (19, 35, 67, 105, 162)}


def frame_id(path):
    match = re.search(r'(\d+)$', Path(path).stem)
    if not match:
        raise ValueError(f'No frame ID: {path}')
    return int(match[1])


def normalized(text):
    return ' '.join(text.casefold().split())


def query_key(record):
    return (record['scene'], record['category'], normalized(record['text']))


def query_groups(records):
    groups = {}
    for record in records:
        groups.setdefault(query_key(record), []).append(record)
    return {key: sorted(rows, key=lambda row: (row['frame'], row['id']))
            for key, rows in sorted(groups.items())}


def safe_mask(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Mask path escapes root: {relative}')
    return path


def annotations(scene, split, progress=False):
    folders = [scene / 'json' / f'{split}_json', scene / f'{split}_json']
    folder = next((p for p in folders if p.is_dir()), None)
    if folder is None:
        raise FileNotFoundError(f'Missing {split}_json in {scene}')
    records = []
    files = sorted(folder.glob('*.json'))
    for fi, file in enumerate(files):
        if progress and fi % 50 == 0:
            print(f'[Ref-LERF index] {scene.name}/{split}: JSON {fi+1}/{len(files)}', flush=True)
        for oi, obj in enumerate(json.loads(file.read_text(encoding='utf-8'))['object']):
            sentences = obj['sentence']
            if isinstance(sentences, str):
                sentences = [sentences]
            for qi, text in enumerate(sentences):
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f'Invalid expression in {file}')
                records.append(dict(scene=scene.name, frame=frame_id(file),
                    category=str(obj.get('category', oi)), text=text.strip(),
                    segmentation=obj['segmentation'], annotation=str(file),
                    id=f'{scene.name}_{file.stem}_o{oi:03d}_q{qi:03d}'))
    return records


def build_index(root, scenes, train_mask_root=None, validation_fraction=.2, seed=42, progress=False):
    """Split by scene + normalized expression, not by correlated view records.

    Train masks ONLY come from explicit train_mask_root/<scene>/<segmentation>
    or scene/gt_mask. scene/mask (official test GT) is never used for training.
    """
    root = Path(root)
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must lie in (0,1)')
    train, validation, test, report = [], [], [], {}
    for name in scenes:
        if name not in TEST_IDS:
            raise ValueError(f'Unknown official scene {name}')
        if progress:
            print(f'[Ref-LERF index] Starting {name}', flush=True)
        scene = root / name
        images = {}
        for p in sorted((scene / 'images').iterdir()):
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                idx = frame_id(p)
                if idx in images:
                    raise ValueError(f'Duplicate RGB frame: {p}')
                images[idx] = str(p)
        heldout = set(TEST_IDS[name])
        if heldout - images.keys():
            raise FileNotFoundError(f'{name}: missing official test RGB frames')
        train_rows, test_rows = annotations(scene, 'train', progress), annotations(scene, 'test', progress)
        test_texts = {normalized(r['text']) for r in test_rows}
        train_masks = Path(train_mask_root) / name if train_mask_root else scene / 'gt_mask'
        test_masks = scene / 'gt_mask' if (scene / 'gt_mask').is_dir() else scene / 'mask'
        # One cache per scene: multiple expressions often share exactly one mask.
        roots, root_exists, mask_cache = {}, {}, {}
        def lookup_mask(mask_root, relative):
            rel = Path(relative)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(f'Unsafe relative mask path: {relative}')
            root_key = str(mask_root)
            if root_key not in roots:
                roots[root_key] = mask_root.resolve()
                root_exists[root_key] = roots[root_key].is_dir()
                if progress and not root_exists[root_key]:
                    print(f'[Ref-LERF index] Missing mask directory: {mask_root}; skipping file probes', flush=True)
            key = (root_key, str(rel))
            if key not in mask_cache:
                if root_exists[root_key]:
                    path = safe_mask(roots[root_key], relative)
                    mask_cache[key] = (path, path.is_file())
                else:
                    # There can be no child files below an absent directory.
                    mask_cache[key] = (roots[root_key] / rel, False)
            return mask_cache[key]
        context_frames = sorted(images.keys() - heldout)
        available, missing, excluded, missing_rgb = [], [], 0, set()
        seen = set()
        for row in train_rows:
            if row['frame'] in heldout or normalized(row['text']) in test_texts:
                excluded += 1
                continue
            if row['frame'] not in images:
                missing_rgb.add(row['frame'])
                continue
            key = (row['frame'], row['category'], normalized(row['text']))
            if key in seen:
                continue
            seen.add(key)
            mask, exists = lookup_mask(train_masks, row['segmentation'])
            row.update(image=images[row['frame']], mask=str(mask), images=images,
                       context_frames=context_frames)
            if exists:
                available.append(row)
            else:
                missing.append(str(mask))
        groups = sorted({normalized(r['text']) for r in available}, key=lambda x:
            hashlib.sha256(f'{seed}:{name}:{x}'.encode()).hexdigest())
        # Both partitions are required per scene; repeated views never cross this split.
        nval = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction))) if len(groups) > 1 else 0
        validation_keys = set(groups[:nval])
        for row in available:
            (validation if normalized(row['text']) in validation_keys else train).append(row)
        test_missing = 0
        for row in test_rows:
            if row['frame'] not in heldout:
                raise ValueError(f'Test annotation outside official test frames: {row["id"]}')
            mask, exists = lookup_mask(test_masks, row['segmentation'])
            test_missing += not exists
            # Audit test metadata, but never load its pixels while training.
            row.update(image=images[row['frame']], mask=str(mask), images=images,
                       context_frames=context_frames)
            test.append(row)
        report[name] = dict(train_annotation_records=len(train_rows), usable_records=len(available),
            missing_training_rgb_frames=sorted(missing_rgb),
            train_records=sum(normalized(r['text']) not in validation_keys for r in available),
            validation_records=sum(normalized(r['text']) in validation_keys for r in available),
            available_expression_groups=len(groups), test_records=len(test_rows),
            test_masks_missing=test_missing,
            excluded_test_frame_or_expression_records=excluded,
            missing_training_masks=len(set(missing)), missing_mask_examples=sorted(set(missing))[:5],
            train_mask_root=str(train_masks))
        if progress:
            print(f'[Ref-LERF index] Finished {name}: {len(available)} usable records, '
                  f'{len(set(missing))} missing masks', flush=True)
    return dict(train=train, validation=validation, test=test, report=report)


def serializable_records(records):
    return [{k: v for k, v in r.items() if k not in ('images', 'context_frames')} for r in records]


def validation_anchors(records, max_views=1):
    """Bound repeated-frame internal validation cost without consulting any masks."""
    if max_views < 1:
        raise ValueError('validation_views_per_expression must be positive')
    groups = {}
    for row in records:
        groups.setdefault((row['scene'], row['category'], normalized(row['text'])), []).append(row)
    selected = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda row: row['frame'])
        count = min(len(rows), max_views)
        for i in range(count):
            selected.append(rows[min(len(rows)-1, int((i+.5)*len(rows)/count))])
    return selected

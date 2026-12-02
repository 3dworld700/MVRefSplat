"""Index standard RE10K shards and reserve train scenes for validation."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import is_zipfile
import torch


def scan_chunks(root):
    chunks = sorted(root.glob('*.torch'))
    if not chunks:
        raise FileNotFoundError(f'No .torch files in {root}')
    entries, keys = [], set()
    for i, path in enumerate(chunks):
        # Legacy torch.save shards cannot be memory-mapped.
        chunk = torch.load(path, map_location='cpu', weights_only=True, mmap=is_zipfile(path))
        if not isinstance(chunk, list):
            raise ValueError(f'{path}: expected list of scenes')
        for scene in chunk:
            key = str(scene['key'])
            cameras, images = scene['cameras'], scene['images']
            if key in keys:
                raise ValueError(f'Duplicate scene key: {key}')
            if not torch.is_tensor(cameras) or cameras.ndim != 2 or cameras.shape[1] != 18:
                raise ValueError(f'{path}/{key}: cameras must be [N,18] tensors')
            if len(images) != len(cameras) or not torch.isfinite(cameras).all():
                raise ValueError(f'{path}/{key}: inconsistent image/camera counts or invalid camera values')
            if len(images) and (not torch.is_tensor(images[0]) or images[0].dtype != torch.uint8 or images[0].ndim != 1):
                raise ValueError(f'{path}/{key}: images must contain encoded uint8 byte tensors')
            if 'timestamps' in scene and len(scene['timestamps']) != len(images):
                raise ValueError(f'{path}/{key}: invalid timestamp count')
            keys.add(key)
            entries.append(dict(key=key, chunk=path.name, num_frames=len(images)))
        print(f'{root.name}: {i + 1}/{len(chunks)} chunks, {len(entries)} scenes', flush=True)
        del chunk
    return entries


def prepare(root, val_fraction=.02, min_frames=26, overwrite=False):
    root = Path(root)
    outputs = [root / 'train/nvs_train.json', root / 'train/nvs_val.json']
    if (root / 'test').is_dir():
        outputs.append(root / 'test/nvs_test.json')
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError('NVS index already exists; pass --overwrite only to rebuild it')
    if not 0 < val_fraction < 1 or min_frames < 4:
        raise ValueError('Require 0 < val_fraction < 1 and min_frames >= 4')
    all_train = scan_chunks(root / 'train')
    eligible = [e for e in all_train if e['num_frames'] >= min_frames]
    if len(eligible) < 2:
        raise ValueError('Need at least two eligible train scenes for a disjoint validation split')
    ordered = sorted(eligible, key=lambda e: hashlib.sha256(e['key'].encode()).hexdigest())
    nval = min(len(ordered) - 1, max(1, round(len(ordered) * val_fraction)))
    splits = [ordered[nval:], ordered[:nval]]
    if len(outputs) == 3:
        test = scan_chunks(root / 'test')
        overlap = {e['key'] for e in all_train} & {e['key'] for e in test}
        if overlap:
            raise ValueError(f'Train/test scene overlap: {sorted(overlap)[:5]}')
        splits.append([e for e in test if e['num_frames'] >= min_frames])
    for path, entries in zip(outputs, splits):
        entries.sort(key=lambda e: e['key'])
        path.write_text(json.dumps(dict(format='re10k-nvs-v1', scenes=entries), indent=2), encoding='utf-8')
        print(f'Wrote {path}: {len(entries)} scenes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--val-fraction', type=float, default=.02)
    parser.add_argument('--min-frames', type=int, default=26)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    prepare(args.root, args.val_fraction, args.min_frames, args.overwrite)

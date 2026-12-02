"""RGB-only evaluation context and original-view prediction selection."""
from bisect import bisect_left
import torch
import numpy as np


def select_fixed_views(frame_ids, count, strategy='first'):
    frames = sorted(int(i) for i in frame_ids)
    if strategy not in ('first', 'uniform') or count < 1:
        raise ValueError('Invalid fixed validation frame selection')
    if strategy == 'first' or len(frames) <= count:
        return frames[:count]
    return [frames[i] for i in np.linspace(0, len(frames)-1, count).round().astype(int)]


def select_neighbors(anchors, available, per_side=1):
    """Use nearest available sequence frames on either side, deduplicated."""
    if per_side < 0:
        raise ValueError('per_side must be nonnegative')
    available = sorted(set(available))
    chosen = set(anchors)
    added = []
    for anchor in anchors:
        pos = bisect_left(available, anchor)
        if pos == len(available) or available[pos] != anchor:
            raise ValueError(f'Anchor RGB missing from available sequence: {anchor}')
        candidates = available[max(0, pos-per_side):pos] + available[pos+1:pos+1+per_side]
        for frame in candidates:
            if frame not in chosen:
                added.append(frame)
                chosen.add(frame)
    return added


def original_view_predictions(prediction, batch_size, original_count, total_count):
    """Trim view-aligned outputs only; Gaussian primitives remain untouched."""
    keys = {'referring_mask_pred', 'referring_mask_probability',
            'rendered_referring_mask_pred', 'direct_referring_mask_pred',
            'rendered_alpha', 'camera_poses', 'camera_intrinsics', 'pose_enc',
            'depth', 'depth_conf', 'local_points', 'points', 'conf',
            'world_points', 'world_points_conf', 'rgb', 'alpha'}
    def trim(value):
        if not torch.is_tensor(value) or value.ndim < 2 or value.shape[:2] != (batch_size, total_count):
            raise ValueError('Expected batch/view aligned model output for neighbor evaluation')
        return value[:, :original_count]
    out = dict(prediction)
    for key in keys & out.keys():
        out[key] = trim(out[key])
    if 'layer_referring_mask_preds' in out:
        out['layer_referring_mask_preds'] = [trim(v) for v in out['layer_referring_mask_preds']]
    return out

"""Deterministic image-conditioned Ref-LERF evaluation context selection."""
import numpy as np


def select_eval_frames(record, num_views=4, neighbor_radius=0, neighbor_step=1):
    """Keep anchor/base order; append available non-test RGB at +/-k*step.

    Missing or held-out neighbors are skipped, never replaced or duplicated.
    context_frames excludes official test frames. Only the anchor may be a
    test frame. The same RGB set is used by geometry and referring branches.
    """
    if num_views < 2 or neighbor_radius < 0 or neighbor_step < 1:
        raise ValueError('Need num_views >= 2, radius >= 0, step >= 1')
    anchor = record['frame']
    candidates = [i for i in record['context_frames'] if i != anchor]
    if len(set(candidates)) != len(candidates) or len(candidates) < num_views - 1:
        raise ValueError('Not enough distinct context frames')
    selected = [candidates[i] for i in
                np.linspace(0, len(candidates)-1, num_views-1).round().astype(int)]
    frames = [anchor] + selected
    allowed = set(candidates)
    for offset in sorted([sign * k * neighbor_step for k in range(1, neighbor_radius+1)
                          for sign in (-1, 1)]):
        idx = anchor + offset
        if idx in allowed and idx in record['images'] and idx not in frames:
            frames.append(idx)
    return frames

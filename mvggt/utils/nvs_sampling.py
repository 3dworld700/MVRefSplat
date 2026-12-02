"""Scene-level pose-rank sampling adapted from AnySplat's ScanNet++ protocol.

Call BEFORE loading images, with all eligible scene camera-to-world poses.
Returned indices address the supplied pose array (not original frame IDs).
This module deliberately has no dependency on the referring dataset package.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseRankSampler:
    num_context_views: int = 6
    num_target_views: int = 2
    min_distance_between_context_views: int = 128
    max_distance_between_context_views: int = 512

    def sample(self, camera_to_world, rng):
        """Return disjoint context/target indices using an explicit numpy RNG.

        Training: use the dataset's worker/epoch RNG. Evaluation: use a fixed
        seed per scene/sample or persist the returned indices in a manifest.
        Distances are pose ranks, NOT temporal frame strides. Like upstream,
        translations are normalized by the mean camera-center norm.
        Only the reference row is computed, avoiding an N x N distance matrix.
        """
        poses = np.asarray(camera_to_world, dtype=np.float64)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Expected camera-to-world poses with shape (N, 4, 4)")
        c, t = self.num_context_views, self.num_target_views
        if c < 2 or t < 1:
            raise ValueError("Need at least two context views and one target")
        if not 0 <= self.min_distance_between_context_views <= self.max_distance_between_context_views:
            raise ValueError("Invalid pose-rank distance bounds")
        valid_ids = np.flatnonzero(np.isfinite(poses).all(axis=(1, 2)))
        if len(valid_ids) < c + t:
            raise ValueError("Not enough finite, distinct frames for the NVS split")
        poses = poses[valid_ids]
        min_gap = max(c + t - 1, min(c * 3, self.min_distance_between_context_views))
        max_gap = min(max(c * 5, c ** 2), self.max_distance_between_context_views, len(poses) - 1)
        if min_gap > max_gap:
            raise ValueError("Scene is too short for the configured pose-rank neighborhood")
        reference = int(rng.integers(len(poses)))
        centers = poses[:, :3, 3]
        scale = max(float(np.linalg.norm(centers, axis=1).mean()), 1e-8)
        relative = poses[reference, :3, :3].T @ poses[:, :3, :3]
        angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)) / np.pi
        distances = angles + np.linalg.norm(centers - centers[reference], axis=1) / scale
        # Explicitly exclude the reference, including when several poses tie.
        candidates = np.arange(len(poses))
        candidates = candidates[candidates != reference]
        ranking = candidates[np.argsort(distances[candidates], kind="stable")]
        gap = int(rng.integers(min_gap, max_gap + 1))
        endpoint = int(ranking[gap - 1])
        interior = ranking[:gap - 1]
        chosen = rng.choice(interior, size=t + c - 2, replace=False)
        targets = chosen[:t]
        contexts = np.concatenate(([reference], chosen[t:], [endpoint]))
        return valid_ids[contexts], valid_ids[targets]

"""Explicit external-camera conventions and context-only alignment diagnostics."""
import numpy as np
import torch


def parse_pose(camera, convention='auto', layout='auto', flip_yz=False):
    known = {'camera_to_world': 'c2w', 'cameraToWorld': 'c2w', 'c2w': 'c2w',
             'world_to_camera': 'w2c', 'w2c': 'w2c'}
    matrix = None
    direction = None
    named = False
    for key, direction_value in known.items():
        if key in camera:
            matrix = np.asarray(camera[key], dtype=np.float64).reshape(4, 4)
            direction, named = direction_value, True
            break
    if matrix is None:
        transform = camera.get('transform_matrix', camera.get('T', camera.get('translation', camera.get('t'))))
        if transform is None:
            raise ValueError('Missing camera transform')
        transform = np.asarray(transform, dtype=np.float64)
        if transform.size == 16:
            matrix = transform.reshape(4, 4)
        else:
            rotation = camera.get('R', camera.get('rotation'))
            if rotation is None or transform.size != 3:
                raise ValueError('Separate R/T requires a 3x3 rotation and a 3-vector')
            if layout == 'row':
                raise ValueError('For separate R/T, provide column-vector R/t or convert to a full row-vector matrix')
            matrix = np.eye(4)
            matrix[:3, :3] = np.asarray(rotation).reshape(3, 3)
            matrix[:3, 3] = transform.reshape(3)
            layout = 'column'
    if convention == 'auto':
        if direction is None:
            raise ValueError('Generic T/R or transform_matrix cannot determine pose direction; set --pose_convention c2w or w2c')
        convention = direction
    elif named and direction != convention:
        raise ValueError('Explicit pose convention contradicts the named camera field')
    if layout == 'auto':
        column_ok = np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)
        row_ok = np.allclose(matrix[:, 3], [0, 0, 0, 1], atol=1e-5)
        if named:
            # Named c2w/w2c fields use the conventional column-vector schema.
            layout = 'column'
        elif column_ok and row_ok and not np.allclose(matrix, matrix.T, atol=1e-5):
            raise ValueError('Zero-translation pose has ambiguous storage; set --pose_layout row or column')
        elif column_ok:
            layout = 'column'
        elif row_ok:
            layout = 'row'
        else:
            raise ValueError('Invalid homogeneous transform layout')
    if layout == 'row':
        matrix = matrix.T.copy()
    if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('Invalid homogeneous transform')
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-3):
        raise ValueError('Camera rotation must be a proper rotation (det=+1)')
    if convention == 'w2c':
        matrix = np.linalg.inv(matrix)
    if flip_yz:
        matrix = matrix @ np.diag([1., -1., -1., 1.])
    return matrix.astype(np.float32)


def align_with_diagnostics(source, prediction, query, method='centers'):
    """Fit one Sim(3) using contexts only; return query, context and residuals.

    Orientation fitting is an explicit alternative for collinear trajectories,
    not a search over conventions using held-out image quality.
    """
    if source.shape[0] != 1:
        raise ValueError('Standalone diagnostic alignment expects one scene')
    source, prediction, query = source.double(), prediction.double(), query.double()
    x, y = source[0, :, :3, 3], prediction[0, :, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    variance = xc.square().sum()
    if variance < 1e-12 or yc.square().sum() < 1e-12:
        raise ValueError('Camera baseline is zero; context centers cannot determine Sim(3) scale')
    center_singular = torch.linalg.svdvals(xc)
    if method == 'centers':
        if center_singular[1] / center_singular[0] < 1e-3:
            raise ValueError('Near-collinear context centers: rotation is underconstrained; inspect poses or explicitly use --alignment orientation')
        matrix = yc.T @ xc
    elif method == 'orientation':
        matrix = (prediction[0, :, :3, :3] @ source[0, :, :3, :3].transpose(-1, -2)).sum(0)
    else:
        raise ValueError('Unknown alignment method')
    u, _, vh = torch.linalg.svd(matrix)
    sign = torch.eye(3, device=x.device, dtype=x.dtype)
    sign[-1, -1] = torch.sign(torch.det(u @ vh))
    rotation = u @ sign @ vh
    scale = (yc * (xc @ rotation.T)).sum() / variance
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError('Non-positive/degenerate alignment scale; check camera correspondence and conventions')
    translation = y.mean(0) - scale * (rotation @ x.mean(0))
    def transform(poses):
        result = poses.clone()
        result[..., :3, :3] = rotation @ poses[..., :3, :3]
        result[..., :3, 3] = scale * (poses[..., :3, 3] @ rotation.T) + translation
        return result.float()
    aligned_context = transform(source)
    center_error = (aligned_context[0, :, :3, 3] - y).norm(dim=-1)
    relative = aligned_context[0, :, :3, :3].double().transpose(-1, -2) @ prediction[0, :, :3, :3]
    angles = torch.rad2deg(torch.acos(((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    diagnostics = {'method': method, 'scale': float(scale),
        'context_center_rmse': float(center_error.square().mean().sqrt()),
        'context_center_relative_rmse': float(center_error.square().mean().sqrt() / yc.square().sum(-1).mean().sqrt()),
        'context_rotation_mean_deg': float(angles.mean()),
        'context_rotation_per_view_deg': angles.tolist(),
        'source_center_singular_values': center_singular.tolist()}
    return transform(query), aligned_context, diagnostics

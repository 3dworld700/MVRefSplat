"""Extract the frozen RGB reconstruction from a probability-GS referring run."""
from pathlib import Path
import torch


def reconstruction_state(state):
    for key in ('model', 'state_dict'):
        if key in state and isinstance(state[key], dict):
            state = state[key]
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    selected = {k.removeprefix('reconstruction.'): v for k, v in state.items()
                if k.startswith('reconstruction.')}
    if not selected:
        raise ValueError('Expected full omega_probability_gs_finetune weights with reconstruction.* keys')
    return selected


def build_reconstruction(ckpt, gaussian_hidden_dim=256, sh_degree=4, voxel_size=.002,
                         frames_chunk_size=4, use_checkpoint=False,
                         geometry_checkpoint=None, feature_layers=None):
    if geometry_checkpoint is not None or feature_layers is not None:
        raise ValueError('Omega reconstruction evaluation does not accept Pi3 geometry/features')
    path = Path(ckpt)
    if path.is_dir():
        path = path / 'pytorch_model.bin'
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location='cpu', weights_only=True)
    state = reconstruction_state(state)
    from .omega_gaussian import OmegaGaussianModel
    model = OmegaGaussianModel(require_geometry_checkpoint=False, freeze_geometry=True,
        gaussian_hidden_dim=gaussian_hidden_dim, sh_degree=sh_degree, voxel_size=voxel_size,
        frames_chunk_size=frames_chunk_size, use_checkpoint=use_checkpoint)
    model.load_state_dict(state, strict=True)
    return model.eval()

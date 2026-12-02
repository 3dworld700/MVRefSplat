"""Independent frozen MVGGT/Pi3 geometry + Omega-style DPT Gaussian head.

No changes to mvggt_training.py and no Omega geometry network are required.
"""
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from .mvggt_training import MVGGT
from .pi3_omega_gs_head import MVGGTOmegaGaussianHead


def read_state(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'model.safetensors'
    state = (load_file(str(path)) if path.suffix == '.safetensors' else
             torch.load(path, map_location='cpu', weights_only=True))
    for key in ('model', 'state_dict'):
        if key in state and isinstance(state[key], dict):
            state = state[key]
    return {k.removeprefix('module.'): v for k, v in state.items()}


class Pi3OmegaGaussianModel(nn.Module):
    def __init__(self, geometry_checkpoint, ckpt=None, gaussian_hidden_dim=256,
                 sh_degree=4, voxel_size=.002, frames_chunk_size=4,
                 use_checkpoint=True, feature_layers=(8, 17, 26, 35)):
        super().__init__()
        self.backbone = MVGGT(use_referring_segmentation=False, train_conf=False,
                              pretrained_model_name_or_path=None, ckpt=None)
        self.feature_layers = tuple(feature_layers)
        if len(set(self.feature_layers)) != 4 or not all(
                0 <= i < len(self.backbone.decoder) for i in self.feature_layers):
            raise ValueError('Select four distinct valid decoder block indices')
        self.gaussian_head = MVGGTOmegaGaussianHead(
            dim_in=self.backbone.dec_embed_dim, features=gaussian_hidden_dim,
            patch_size=14, patch_start_idx=self.backbone.patch_start_idx,
            sh_degree=sh_degree, voxel_size=voxel_size,
            frames_chunk_size=frames_chunk_size, use_checkpoint=use_checkpoint)
        if ckpt:
            # Full experiment checkpoints are strict: no randomly reset GS head.
            self.load_state_dict(read_state(ckpt), strict=True)
        else:
            if not geometry_checkpoint:
                raise ValueError('geometry_checkpoint must contain pretrained Pi3 geometry')
            state = read_state(geometry_checkpoint)
            if any(k.startswith('backbone.') for k in state):
                state = {k.removeprefix('backbone.'): v for k, v in state.items()
                         if k.startswith('backbone.')}
            expected = self.backbone.state_dict()
            # Official Pi3 weights do not always persist normalization constants.
            missing = set(expected) - set(state) - {'image_mean', 'image_std'}
            if missing:
                raise ValueError(f'Incomplete Pi3 geometry checkpoint: {sorted(missing)[:20]}')
            self.backbone.load_state_dict({k: state.get(k, v) for k, v in expected.items()}, strict=True)
        self.backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_geometry(self, images):
        """Frozen geometry and four [B,V,tokens,1024] features (including prefix)."""
        if images.ndim != 5 or images.shape[2] != 3 or any(s % 14 for s in images.shape[-2:]):
            raise ValueError('Expected RGB [B,V,3,H,W], H/W divisible by 14')
        b, v = images.shape[:2]
        features, handles = {}, []

        def capture(index):
            def hook(module, args, output):
                features[index] = output.detach().reshape(b, v, -1, self.backbone.dec_embed_dim)
            return hook

        try:
            for index in self.feature_layers:
                handles.append(self.backbone.decoder[index].register_forward_hook(capture(index)))
            with torch.no_grad():
                prediction = self.backbone(images)
        finally:
            for handle in handles:
                handle.remove()
        if not torch.isfinite(prediction['points']).all():
            raise FloatingPointError('Nonfinite Pi3 geometry before voxel fusion')
        return prediction, [features[i] for i in self.feature_layers]

    def referring_visual_state_dict(self):
        """Unprefixed Pi3 visual weights for an original MVGGT referring model.

        Load these into the original referring model with strict=False, then
        initialize/train its text branch separately. GS attributes are carried
        by this model's gaussian_head, not by the original MVGGT class.
        """
        return self.backbone.state_dict()

    def forward(self, images, semantic_features=None, gaussian_feature_head=None,
                return_features=False):
        prediction, features = self.extract_geometry(images)
        if gaussian_feature_head is not None:
            if semantic_features is not None:
                raise ValueError('Provide semantic_features or gaussian_feature_head, not both')
            # Outside no_grad: a future referring adapter can learn on frozen Pi3.
            semantic_features = gaussian_feature_head(features, images, self.backbone.patch_start_idx)
        prediction['gaussians'] = self.gaussian_head(
            features, images, prediction['points'], semantic_features=semantic_features)
        if return_features:
            prediction['decoder_features'] = features
        return prediction

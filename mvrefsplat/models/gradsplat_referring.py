"""GradSplat geometry with the pretrained Omega global/patch referring branch."""
import sys
from pathlib import Path

import torch

from .gaussian_renderer import GaussianRenderer
from .geometric_semantic_fusion import fuse_visible_probabilities
from .omg_referring import OMGReferringModel


class GradSplatReferringModel(OMGReferringModel):
    def __init__(self, gradsplat_checkpoint, gradsplat_variant=None,
                 finetune_referring=False, train_backbone_pairs=0,
                 geometry_relative_tolerance=.05, geometry_absolute_tolerance=.01,
                 geometry_min_views=2, geometry_chunk_size=65536, geometry_check_depth=True,
                 **referring_options):
        try:
            from gradsplat import GradSplat
        except ModuleNotFoundError as error:
            if error.name != 'gradsplat':
                raise
            raise ModuleNotFoundError(
                f'GradSplat is missing from {sys.executable}. Clone '
                'https://github.com/Jingong-Chen/GradSplat and install it with '
                f'"{sys.executable}" -m pip install -e /path/to/GradSplat.',
                name='gradsplat') from error

        if train_backbone_pairs < 0 or (train_backbone_pairs and not finetune_referring):
            raise ValueError('train_backbone_pairs must be nonnegative and requires finetune_referring')
        if not referring_options.get('ckpt'):
            raise ValueError('Set model.ckpt to the trained global/patch referring checkpoint')
        checkpoint = Path(gradsplat_checkpoint).expanduser()
        if checkpoint.suffix == '.safetensors' and not checkpoint.is_dir():
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            filenames = {'model.safetensors': None, 'model.dl3dv.safetensors': 'dl3dv'}
            if checkpoint.name not in filenames:
                raise ValueError('Use the official GradSplat filename model.safetensors or model.dl3dv.safetensors')
            variant = filenames[checkpoint.name]
            if gradsplat_variant is not None and gradsplat_variant != variant:
                raise ValueError(f'GradSplat checkpoint filename conflicts with variant {gradsplat_variant!r}')
            gradsplat_variant = variant
            checkpoint = checkpoint.parent
        if checkpoint.is_dir():
            gradsplat_checkpoint = str(checkpoint)
        elif checkpoint.is_absolute():
            raise FileNotFoundError(checkpoint)
        super().__init__(**referring_options)
        if not finetune_referring:
            self.branch.requires_grad_(False)
        aggregator = self.backbone.aggregator
        if train_backbone_pairs > len(self.fusion_pairs):
            raise ValueError(f'train_backbone_pairs must be at most {len(self.fusion_pairs)}')
        if train_backbone_pairs:
            self.train_backbone = True
            for index in range(aggregator.depth - train_backbone_pairs, aggregator.depth):
                aggregator.frame_blocks[index].requires_grad_(True)
                # The final inter-frame visual state arrives after the last mask.
                if index < aggregator.depth - 1:
                    aggregator.inter_frame_blocks[index].requires_grad_(True)
        self.reconstruction = GradSplat.from_pretrained(
            gradsplat_checkpoint, variant=gradsplat_variant)
        self.reconstruction.requires_grad_(False)
        self.renderer = GaussianRenderer(background_color=[0., 0., 0.])
        self.fusion_options = dict(
            relative_tolerance=geometry_relative_tolerance, absolute_tolerance=geometry_absolute_tolerance,
            min_views=geometry_min_views, chunk_size=geometry_chunk_size, check_depth=geometry_check_depth)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.reconstruction.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        size = self.reconstruction.cfg.resolution
        if images.shape[-2:] != (size, size):
            raise ValueError(f'Set test.resolution to [[{size}, {size}]] for GradSplat')
        if images.shape[1] < self.fusion_options['min_views']:
            raise ValueError('GradSplat fusion requires at least geometry_min_views input views')
        # GradSplat temporarily enables autograd for its photometric refinement.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast(images.device.type, enabled=False):
            reconstruction = self.reconstruction(images.float())
        masks = super().forward(images, input_ids, attention_mask)
        logits = masks['referring_mask_pred']
        probabilities = logits.float().sigmoid()
        source = reconstruction['gaussians']
        # Flattening follows the upstream [view, row, column] Gaussian order.
        fallback = probabilities.flatten(1)
        gaussians = dict(
            means=source['means'], rotations=source['quats'], scales=source['scales'],
            opacities=source['opacities'], colors=source['sh'],
            valid=torch.ones_like(source['opacities'], dtype=torch.bool),
            sh_degree=self.reconstruction.cfg.sh_degree)
        poses, intrinsics = reconstruction['c2w'], reconstruction['K']
        depth = reconstruction['depth']
        probability, diagnostics = fuse_visible_probabilities(
            gaussians['means'], gaussians['valid'], probabilities, depth, poses, intrinsics,
            fallback, (size, size), **self.fusion_options)
        gaussians['referring_probability'] = probability
        mask_gaussians = dict(gaussians, colors=probability[..., None].expand(-1, -1, 3),
                              sh_degree=None)
        with torch.autocast(images.device.type, enabled=False):
            rendered = self.renderer(mask_gaussians, poses, intrinsics, (size, size))
        mask = rendered['rgb'][:, :, 0].float().clamp(1e-6, 1 - 1e-6)
        rendered_logits = torch.logit(mask)
        return dict(
            gaussians=gaussians, depth=depth, camera_poses=poses, camera_intrinsics=intrinsics,
            render_image_size=(size, size), geometry_fusion_diagnostics=diagnostics,
            referring_mask_pred=rendered_logits, referring_mask_probability=mask,
            rendered_referring_mask_pred=rendered_logits, direct_referring_mask_pred=logits,
            layer_referring_mask_preds=masks['layer_referring_mask_preds'],
            rendered_alpha=rendered['alpha'])

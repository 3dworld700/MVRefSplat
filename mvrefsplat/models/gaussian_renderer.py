"""Thin gsplat renderer using pixel-space ScanNet intrinsics."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class GaussianRenderer(nn.Module):
    def __init__(self, near_plane: float = 0.01, far_plane: float = 100.0,
                 view_chunk_size: int = 1, background_color=None, radius_clip: float = 0.0):
        super().__init__()
        self.near_plane = near_plane
        self.far_plane = far_plane
        self.background_color = background_color
        self.radius_clip = float(radius_clip)
        self.view_chunk_size = int(view_chunk_size)
        if self.view_chunk_size < 1:
            raise ValueError('view_chunk_size must be positive')

    def forward(
        self,
        gaussians: dict[str, torch.Tensor],
        camera_to_world: torch.Tensor,
        intrinsics: torch.Tensor,
        image_size: tuple[int, int],
        record_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        try:
            from gsplat import rasterization
        except ImportError as error:
            raise ImportError(
                "Gaussian training requires gsplat. Install a build compatible "
                "with your PyTorch/CUDA environment."
            ) from error

        height, width = image_size
        if intrinsics.shape[-2:] != (3, 3):
            raise ValueError(f"Expected [...,3,3] intrinsics, got {intrinsics.shape}")
        if camera_to_world.shape[-2:] != (4, 4):
            raise ValueError(f"Expected [...,4,4] poses, got {camera_to_world.shape}")

        # Model outputs use camera-to-world poses. gsplat expects world-to-camera.
        world_to_camera = torch.linalg.inv(camera_to_world.float())
        intrinsics = intrinsics.float()  # ScanNet K is in pixel units after crop/resize.

        def render_chunk(means, rotations, scales, opacities, colors, poses, ks):
            rendered, alpha, meta = rasterization(
                means=means,
                quats=rotations,
                scales=scales,
                opacities=opacities,
                colors=colors,
                sh_degree=gaussians.get('sh_degree'),
                viewmats=poses,
                Ks=ks,
                width=width,
                height=height,
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                render_mode="RGB+D",
                packed=False,
                backgrounds=(means.new_tensor(self.background_color).expand(len(poses), 3)
                             if self.background_color is not None else None),
                radius_clip=self.radius_clip,
            )
            if record_diagnostics:
                from mvrefsplat.models.gaussian_diagnostics import radius_statistics
                if 'radii' not in meta:
                    raise RuntimeError('This gsplat version does not expose metadata radii')
                valid = gaussians.get('valid')
                mask = valid[batch_index] if valid is not None else torch.ones_like(opacities, dtype=torch.bool)
                diagnostic_rows.append(radius_statistics(meta['radii'], mask, opacities))
            return rendered, alpha

        rgb_batches, depth_batches, alpha_batches = [], [], []
        diagnostic_rows = []
        if record_diagnostics and torch.is_grad_enabled():
            raise ValueError('Renderer diagnostics require torch.no_grad()')
        for batch_index in range(gaussians["means"].shape[0]):
            attributes = [gaussians[key][batch_index].float() for key in
                          ('means', 'rotations', 'scales', 'opacities', 'colors')]
            chunks, alphas = [], []
            for start in range(0, world_to_camera.shape[1], self.view_chunk_size):
                args = (*attributes,
                        world_to_camera[batch_index, start:start + self.view_chunk_size],
                        intrinsics[batch_index, start:start + self.view_chunk_size])
                # Bound SH's [views, gaussians, coefficients, 3] backward
                # allocation and avoid retaining rasterizer state for all views.
                if torch.is_grad_enabled() and any(x.requires_grad for x in args):
                    rendered, alpha = checkpoint(render_chunk, *args, use_reentrant=False)
                else:
                    rendered, alpha = render_chunk(*args)
                chunks.append(rendered)
                alphas.append(alpha)
            rendered, alpha = torch.cat(chunks), torch.cat(alphas)
            rgb_batches.append(rendered[..., :3].permute(0, 3, 1, 2))
            depth_batches.append(rendered[..., 3])
            alpha_batches.append(alpha.squeeze(-1))

        result = {
            "rgb": torch.stack(rgb_batches),
            "depth": torch.stack(depth_batches),
            "alpha": torch.stack(alpha_batches),
        }
        if record_diagnostics:
            result['diagnostics'] = diagnostic_rows
        return result

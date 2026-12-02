"""VGGT-Omega geometry with an AnySplat-style DPT/SH Gaussian branch.

Install the pinned official dependency from third_party/vggt-omega. The
pretrained checkpoint is an Omega checkpoint, never a Pi3/MVGGT checkpoint.
"""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vggt_omega.models import VGGTOmega
from vggt_omega.models.heads.dense_head import DenseHead
from vggt_omega.utils.pose_enc import encoding_to_camera


def unproject_depth(depth, extrinsics, intrinsics):
    """Differentiable z-depth -> local/world points; Omega extrinsics are w2c."""
    height, width = depth.shape[-3:-1]
    yy, xx = torch.meshgrid(torch.arange(height, device=depth.device, dtype=depth.dtype),
                            torch.arange(width, device=depth.device, dtype=depth.dtype), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('bvij,hwj->bvhwi', torch.linalg.inv(intrinsics), pixels)
    local = rays * depth
    rotation, translation = extrinsics[..., :3], extrinsics[..., 3]
    inverse_rotation = rotation.transpose(-1, -2)
    center = -(inverse_rotation @ translation.unsqueeze(-1)).squeeze(-1)
    world = torch.einsum('bvij,bvhwj->bvhwi', inverse_rotation, local) + center[..., None, None, :]
    upper = torch.cat((inverse_rotation, center.unsqueeze(-1)), -1)
    bottom = upper.new_tensor([0, 0, 0, 1]).expand(*upper.shape[:2], 1, 4)
    return local, world, torch.cat((upper, bottom), -2)


def voxel_fuse(means, attributes, voxel_size, diagnostics=None):
    """Softmax confidence fusion, without pre-sampling or a hard Gaussian cap."""
    xyz_list, attr_list = [], []
    for xyz, raw in zip(means, attributes):
        # Membership is discrete; coordinates and confidence retain gradients.
        _, inverse = torch.unique(torch.round(xyz.detach() / voxel_size).long(), dim=0, return_inverse=True)
        count = int(inverse.max()) + 1
        if diagnostics is not None:
            from mvggt.models.gaussian_diagnostics import distribution
            occupancy = torch.bincount(inverse, minlength=count)
            diagnostics.append(dict(n_before=len(xyz), n_after=count,
                                    fusion_ratio=count / len(xyz),
                                    occupancy=distribution(occupancy)))
        score = raw[:, -1]
        maxima = score.new_full((count,), -torch.inf)
        maxima.scatter_reduce_(0, inverse, score, reduce='amax', include_self=True)
        weight = (score - maxima[inverse]).exp()
        denominator = score.new_zeros(count).index_add(0, inverse, weight)
        weight = weight / denominator[inverse].clamp_min(1e-8)
        xyz_list.append(xyz.new_zeros(count, 3).index_add(0, inverse, xyz * weight[:, None]))
        attr_list.append(raw.new_zeros(count, raw.shape[-1]).index_add(0, inverse, raw * weight[:, None]))
    length = max(x.shape[0] for x in xyz_list)
    xyz = torch.stack([F.pad(x, (0, 0, 0, length - len(x))) for x in xyz_list])
    raw = torch.stack([F.pad(x, (0, 0, 0, length - len(x))) for x in attr_list])
    counts = torch.tensor([len(x) for x in xyz_list], device=means.device)
    valid = torch.arange(length, device=means.device)[None] < counts[:, None]
    return xyz, raw, valid


class OmegaGaussianHead(DenseHead):
    """Omega DPT multiscale fusion + shallow RGB features + SH regression."""
    def __init__(self, dim_in=2048, features=256, sh_degree=4, voxel_size=0.002,
                 frames_chunk_size=4, use_checkpoint=True):
        super().__init__(dim_in=dim_in, patch_size=16, features=features,
                         out_channels=[features, features * 2, features * 4, features * 4])
        if not 0 <= sh_degree <= 4 or voxel_size <= 0 or frames_chunk_size < 1:
            raise ValueError('Expected SH degree 0..4, positive voxel size and chunk size')
        del self.proj, self.proj_conf
        self.sh_degree, self.voxel_size = sh_degree, voxel_size
        self.frames_chunk_size, self.use_checkpoint = frames_chunk_size, use_checkpoint
        self.sh_count = (sh_degree + 1) ** 2
        appearance_dim = features // 2
        self.feature_projection = nn.Conv2d(features, appearance_dim, 3, padding=1)
        self.rgb_projection = nn.Sequential(nn.Conv2d(3, appearance_dim, 7, padding=3), nn.ReLU())
        # density, scale, quaternion (wxyz), channel-major SH, confidence
        self.output = nn.Sequential(nn.Conv2d(appearance_dim, appearance_dim, 3, padding=1),
                                    nn.ReLU(), nn.Conv2d(appearance_dim, 9 + 3 * self.sh_count, 1))
        mask = torch.ones(self.sh_count)
        for degree in range(1, sh_degree + 1):
            mask[degree**2:(degree + 1)**2] = 0.1 * 0.25**degree
        self.register_buffer('sh_mask', mask, persistent=False)

    def _predict_attributes(self, tokens, images, patch_start):
        batch, views, _, height, width = images.shape
        pyramid = []
        for i, layer in enumerate(self.intermediate_layer_idx):
            x = tokens[layer][:, :, patch_start:].float().reshape(batch * views, -1, tokens[layer].shape[-1])
            x = self.norm(x).transpose(1, 2).reshape(batch * views, -1, height // 16, width // 16)
            x = self.projects[i](x)
            pyramid.append(self.resize_layers[i](self._apply_pos_embed(x, width, height)))
        x = self.feature_projection(self.scratch_forward(pyramid))
        x = F.interpolate(x, (height, width), mode='bilinear', align_corners=True)
        x = x + self.rgb_projection(images.flatten(0, 1).float())
        raw = self.output(self._apply_pos_embed(x, width, height))
        return raw.permute(0, 2, 3, 1).reshape(batch, views, height, width, -1)

    def forward(self, tokens, images, means, patch_start, semantic_features=None):
        chunks = []
        for start in range(0, images.shape[1], self.frames_chunk_size):
            stop = start + self.frames_chunk_size
            chunk_tokens = [None if x is None else x[:, start:stop] for x in tokens]
            args = (chunk_tokens, images[:, start:stop], patch_start)
            raw = (checkpoint(self._predict_attributes, *args, use_reentrant=False)
                   if self.training and self.use_checkpoint else self._predict_attributes(*args))
            chunks.append(raw)
        raw = torch.cat(chunks, 1).flatten(1, 3)
        attribute_dim = raw.shape[-1]
        if semantic_features is not None:
            if semantic_features.shape[:4] != (*images.shape[:2], *images.shape[-2:]):
                raise ValueError('Expected semantic features [B,V,H,W,C]')
            # Keep confidence last: one fusion pass gives semantics exactly the
            # same voxel membership, weights, ordering and padding as the GS.
            raw = torch.cat((raw[..., :-1], semantic_features.flatten(1, 3).float(), raw[..., -1:]), -1)
        diagnostics = [] if getattr(self, 'record_diagnostics', False) else None
        means, raw, valid = voxel_fuse(means.flatten(1, 3).float(), raw, self.voxel_size, diagnostics)
        self.last_diagnostics = diagnostics
        fused_features = None
        if semantic_features is not None:
            fused_features = raw[..., attribute_dim - 1:-1]
            raw = torch.cat((raw[..., :attribute_dim - 1], raw[..., -1:]), -1)
        quat = raw[..., 4:8]
        identity = torch.zeros_like(quat)
        identity[..., 0] = 1
        quat = torch.where(quat.norm(dim=-1, keepdim=True) > 1e-8, quat, identity)
        sh = raw[..., 8:-1].reshape(*raw.shape[:2], 3, self.sh_count) * self.sh_mask
        result = dict(means=means, scales=(0.001 * F.softplus(raw[..., 1:4])).clamp(1e-8, 0.3),
                    rotations=F.normalize(quat, dim=-1), colors=sh.transpose(-1, -2).contiguous(),
                    sh_degree=self.sh_degree, opacities=raw[..., 0].sigmoid() * valid,
                    valid=valid, confidence=raw[..., -1].sigmoid())
        if fused_features is not None:
            result['semantic_features'] = fused_features
        return result


class OmegaGaussianModel(nn.Module):
    """Frozen image encoder; trainable aggregator, depth, camera and GS heads."""
    def __init__(self, geometry_ckpt=None, ckpt=None, use_gaussian_head=True,
                 gaussian_hidden_dim=256, sh_degree=4, voxel_size=0.002,
                 frames_chunk_size=4, use_checkpoint=True, require_geometry_checkpoint=True,
                 freeze_geometry=False):
        super().__init__()
        if require_geometry_checkpoint and not (geometry_ckpt or ckpt):
            raise ValueError('Supply an official Omega geometry_ckpt or a full Omega-GS ckpt')
        for path in (geometry_ckpt, ckpt):
            if path and not Path(path).is_file():
                raise FileNotFoundError(path)
        self.backbone = VGGTOmega(use_checkpoint=use_checkpoint, autocast=False)
        if geometry_ckpt:
            self.backbone.load_state_dict(self._load(geometry_ckpt), strict=True)
        self.gaussian_head = (OmegaGaussianHead(features=gaussian_hidden_dim, sh_degree=sh_degree,
                              voxel_size=voxel_size, frames_chunk_size=frames_chunk_size,
                              use_checkpoint=use_checkpoint) if use_gaussian_head else None)
        if ckpt:
            self.load_state_dict(self._load(ckpt), strict=True)
        # Confidence prediction has no differentiable role: teacher confidence
        # supplies masks. Freeze only its output projection to avoid DDP unused params.
        self.backbone.aggregator.patch_embed.requires_grad_(False)
        self.backbone.dense_head.proj_conf.requires_grad_(False)
        self.freeze_geometry = bool(freeze_geometry)
        if self.freeze_geometry:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    @staticmethod
    def _load(path):
        if Path(path).suffix == '.safetensors':
            from safetensors.torch import load_file
            return load_file(str(path), device='cpu')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        return state

    def train(self, mode=True):
        super().train(mode)
        self.backbone.aggregator.patch_embed.eval()
        if self.freeze_geometry:
            self.backbone.eval()
        return self

    def forward(self, images, run_referring=False, global_step=None, target_images=None, context_intrinsics=None,
                gaussian_feature_head=None):
        if images.ndim != 5 or images.shape[2] != 3 or any(x % 16 for x in images.shape[-2:]):
            raise ValueError('Omega expects [B,V,3,H,W] RGB in [0,1], H/W multiples of 16')
        count = images.shape[1]
        if target_images is None:
            tokens, patch_start = self.backbone.aggregator(images)
        else:
            from mvggt.models.omega_masked import aggregate_masked, camera_masked
            if (target_images.ndim != 5 or target_images.shape[0] != images.shape[0]
                    or target_images.shape[2:] != images.shape[2:] or target_images.shape[1] < 1):
                raise ValueError('target_images must match context batch, channels and resolution')
            tokens, patch_start = aggregate_masked(self.backbone.aggregator,
                                                  torch.cat((images, target_images), dim=1), count)
        # As in Omega, geometry and DPT heads execute in fp32 under AMP.
        with torch.autocast(device_type=images.device.type, enabled=False):
            if target_images is None:
                pose = self.backbone.camera_head(tokens, patch_token_start=patch_start)
            else:
                all_pose = camera_masked(self.backbone.camera_head, tokens, patch_start, count,
                                         self.backbone.aggregator.use_checkpoint)
                pose = all_pose[:, :count]
                tokens = [None if x is None else x[:, :count] for x in tokens]
            depth, confidence = self.backbone.dense_head(tokens, images=images,
                                                        patch_token_start=patch_start)
            extrinsics, intrinsics = encoding_to_camera(pose.float(), images.shape[-2:])
            if context_intrinsics is not None:
                if self.training:
                    raise ValueError('context_intrinsics override is evaluation-only')
                if context_intrinsics.shape != intrinsics.shape:
                    raise ValueError('Expected context intrinsics [B,V,3,3] in cropped pixel coordinates')
                provided = context_intrinsics.to(device=intrinsics.device, dtype=torch.float32)
                if not torch.isfinite(provided).all() or (provided[..., 0, 0] <= 0).any() or (provided[..., 1, 1] <= 0).any():
                    raise ValueError('Invalid context GT intrinsics')
                intrinsics = provided
            local, world, c2w = unproject_depth(depth, extrinsics, intrinsics)
            result = dict(pose_enc=pose, depth=depth[..., 0], depth_conf=confidence,
                          local_points=local, points=world, camera_poses=c2w,
                          camera_intrinsics=intrinsics)
            if target_images is not None:
                target_w2c, target_k = encoding_to_camera(all_pose[:, count:].float(), images.shape[-2:])
                bottom = target_w2c.new_tensor([0, 0, 0, 1]).expand(*target_w2c.shape[:2], 1, 4)
                result.update(target_pose_enc=all_pose[:, count:],
                              target_camera_poses=torch.linalg.inv(torch.cat((target_w2c, bottom), dim=-2)),
                              target_camera_intrinsics=target_k)
            if self.gaussian_head is not None:
                if gaussian_feature_head is None:
                    result['gaussians'] = self.gaussian_head(tokens, images, world, patch_start)
                else:
                    features = gaussian_feature_head(tokens, images, patch_start)
                    result['gaussians'] = self.gaussian_head(tokens, images, world, patch_start,
                                                           semantic_features=features)
                if getattr(self.gaussian_head, 'record_diagnostics', False):
                    from mvggt.models.gaussian_diagnostics import scene_statistics
                    gs = result['gaussians']
                    gs['voxel_size'] = self.gaussian_head.voxel_size
                    gs['diagnostics'] = scene_statistics(
                        result['depth'], c2w, gs, getattr(self, 'diagnostic_reference_views', 3))
                    for row, fusion in zip(gs['diagnostics'], self.gaussian_head.last_diagnostics):
                        row.update(fusion)
        return result

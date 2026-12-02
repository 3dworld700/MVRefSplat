"""Omega DPT/SH design adapted to four Pi3 features and patch size 14.

DPT building blocks come from the pinned third_party/vggt-omega dependency.
No Omega geometry model or checkpoint is constructed.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from vggt_omega.models.heads.dense_head import DenseHead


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


class MVGGTOmegaGaussianHead(DenseHead):
    """Omega DPT multiscale fusion + shallow RGB features + SH regression."""
    def __init__(self, dim_in=2048, features=256, sh_degree=4, voxel_size=0.002,
                 frames_chunk_size=4, use_checkpoint=True, patch_size=14, patch_start_idx=5):
        super().__init__(dim_in=dim_in, patch_size=16, features=features,
                         out_channels=[features, features * 2, features * 4, features * 4])
        if not 0 <= sh_degree <= 4 or voxel_size <= 0 or frames_chunk_size < 1:
            raise ValueError('Expected SH degree 0..4, positive voxel size and chunk size')
        # DenseHead's divisible-by-four constraint belongs to its discarded
        # depth pixel-shuffle output. DPT fusion itself supports patch 14.
        self.patch_size = patch_size
        self.patch_start_idx = patch_start_idx
        self.intermediate_layer_idx = [0, 1, 2, 3]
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
            x = self.norm(x).transpose(1, 2).reshape(batch * views, -1, height // self.patch_size, width // self.patch_size)
            x = self.projects[i](x)
            pyramid.append(self.resize_layers[i](self._apply_pos_embed(x, width, height)))
        x = self.feature_projection(self.scratch_forward(pyramid))
        x = F.interpolate(x, (height, width), mode='bilinear', align_corners=True)
        x = x + self.rgb_projection(images.flatten(0, 1).float())
        raw = self.output(self._apply_pos_embed(x, width, height))
        return raw.permute(0, 2, 3, 1).reshape(batch, views, height, width, -1)

    def forward(self, tokens, input_images, means, global_step=None, semantic_features=None):
        with torch.autocast(device_type=input_images.device.type, enabled=False):
            return self._forward_fp32(tokens, input_images, means.float(), semantic_features)

    def _forward_fp32(self, tokens, input_images, means, semantic_features=None):
        images, patch_start = input_images, self.patch_start_idx
        if len(tokens) != 4:
            raise ValueError('Expected four MVGGT decoder features')
        b, v, _, h, w = images.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError('Image dimensions must be multiples of patch_size')
        expected = (h // self.patch_size) * (w // self.patch_size) + patch_start
        if any(t.shape[:3] != (b, v, expected) for t in tokens):
            raise ValueError('Decoder token grid does not match input images')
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


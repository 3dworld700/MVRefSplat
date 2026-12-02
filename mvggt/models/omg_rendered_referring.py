"""2D probabilities -> frozen pretrained GS fusion -> differentiable mask rendering."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .omega_gaussian import OmegaGaussianModel
from .gaussian_renderer import GaussianRenderer
from .omg_referring import (load_checkpoint, MVGGTTextSegmentationBranch,
                            OmegaNativeTextSegmentationBranch)
from .loss import ReferringMaskLoss


def resolve_gs_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        for name in ('model.safetensors', 'pytorch_model.bin'):
            candidate = path / name
            if candidate.is_file():
                return str(candidate)
        raise FileNotFoundError(f'No model.safetensors or pytorch_model.bin in {path}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


class OMGRenderedReferringModel(nn.Module):
    def __init__(self, gs_checkpoint, text_model_name='./ckpts/roberta-base',
                 decoder_type='omega', branch_start='initial_tokens',
                 decoder_init_checkpoint=None, use_checkpoint=True, ckpt=None,
                 backbone_checkpoint=None, gaussian_hidden_dim=256, sh_degree=4,
                 voxel_size=.002, frames_chunk_size=4, referring_checkpoint=None,
                 semantic_mode='probability', semantic_dim=64, semantic_hidden_dim=128,
                 freeze_referring_branch=False, branch_inter_frame_mode='native',
                 pwam_token_scope='all', verify_referring_backbone=False,
                 require_referring_checkpoint=False, semantic_fusion='voxel',
                 geometry_relative_tolerance=.05, geometry_absolute_tolerance=.01,
                 geometry_min_views=2, geometry_chunk_size=65536, geometry_check_depth=True):
        super().__init__()
        if require_referring_checkpoint and not referring_checkpoint:
            raise ValueError('Set referring_checkpoint to the trained global/patch 2D checkpoint')
        if semantic_mode not in ('probability', 'feature'):
            raise ValueError('semantic_mode must be probability or feature')
        if semantic_dim < 1 or semantic_hidden_dim < 1:
            raise ValueError('Semantic dimensions must be positive')
        self.semantic_mode = semantic_mode
        if semantic_fusion not in ('voxel', 'geometry') or (semantic_fusion == 'geometry' and semantic_mode != 'probability'):
            raise ValueError('semantic_fusion must be voxel or geometry; geometry requires probability mode')
        self.semantic_fusion = semantic_fusion
        self.geometry_fusion_options = dict(relative_tolerance=geometry_relative_tolerance,
            absolute_tolerance=geometry_absolute_tolerance, min_views=geometry_min_views,
            chunk_size=geometry_chunk_size, check_depth=geometry_check_depth)
        if freeze_referring_branch and semantic_mode != 'feature':
            raise ValueError('A frozen referring branch requires feature mode to retain trainable semantic heads')
        self.freeze_referring_branch = freeze_referring_branch
        if decoder_type != 'omega' and (branch_inter_frame_mode != 'native' or pwam_token_scope != 'all'):
            raise ValueError('Global/patch PWAM options require the Omega native branch')
        if backbone_checkpoint is not None:
            raise ValueError('Set backbone_checkpoint=null; the full GS checkpoint supplies the backbone')
        if decoder_type not in ('omega', 'mvggt') or branch_start not in ('initial_tokens', 'pretrained_input'):
            raise ValueError('Invalid decoder_type / branch_start')
        if decoder_type == 'mvggt' and (not decoder_init_checkpoint or branch_start != 'initial_tokens'):
            raise ValueError('MVGGT branch requires Pi3 decoder_init_checkpoint and initial_tokens')
        if decoder_type == 'omega' and decoder_init_checkpoint:
            raise ValueError('Omega decoder copies GS backbone blocks; do not supply Pi3 weights')
        self.branch_start, self.decoder_type = branch_start, decoder_type
        self.reconstruction = OmegaGaussianModel(
            ckpt=resolve_gs_checkpoint(gs_checkpoint), freeze_geometry=True,
            gaussian_hidden_dim=gaussian_hidden_dim, sh_degree=sh_degree,
            voxel_size=voxel_size, frames_chunk_size=frames_chunk_size)
        self.reconstruction.requires_grad_(False).eval()
        aggregator = self.reconstruction.backbone.aggregator
        if aggregator.depth < 7:
            raise ValueError('Expected at least seven Omega pairs')
        self.fusion_pairs = tuple(range(aggregator.depth - 6, aggregator.depth))
        aggregator.cached_layer_indices.update(self.fusion_pairs)
        aggregator.cached_layer_indices.add(self.fusion_pairs[0] - 1)
        if decoder_type == 'omega':
            self.branch = OmegaNativeTextSegmentationBranch(
                text_model_name, aggregator, self.fusion_pairs, use_checkpoint=use_checkpoint,
                inter_frame_mode=branch_inter_frame_mode, pwam_token_scope=pwam_token_scope)
        else:
            self.branch = MVGGTTextSegmentationBranch(
                text_model_name, dim=aggregator.camera_token.shape[-1],
                heads=aggregator.frame_blocks[0].attn.num_heads,
                patch_size=aggregator.patch_size, patch_start_idx=aggregator.patch_token_start,
                decoder_init_checkpoint=decoder_init_checkpoint, use_checkpoint=use_checkpoint)
        if referring_checkpoint:
            # Transfer ONLY the trained text branch. Never overwrite the known
            # GS reconstruction with the separate 2D model's backbone weights.
            state = load_checkpoint(resolve_gs_checkpoint(referring_checkpoint))
            state = {k.removeprefix('module.'): value for k, value in state.items()}
            if verify_referring_backbone:
                expected = aggregator.state_dict()
                visual = {k[len('backbone.aggregator.'):]: value for k, value in state.items()
                          if k.startswith('backbone.aggregator.')}
                missing = set(expected) - set(visual)
                different = [k for k in expected if k in visual and not torch.equal(expected[k], visual[k])]
                if missing or different:
                    raise ValueError('The 2D and GS aggregators differ; direct-mask parity is not guaranteed. '
                                     f'Missing={sorted(missing)[:5]}, different={different[:5]}. '
                                     'Use the matching frozen Omega GS checkpoint; only disable '
                                     'verify_referring_backbone for an explicitly intended transfer experiment.')
            branch_state = {k[len('branch.'):]: v for k, v in state.items() if k.startswith('branch.')}
            if not branch_state:
                raise ValueError('Expected a referring checkpoint with branch.* weights')
            self.branch.load_state_dict(branch_state, strict=True)
        if freeze_referring_branch:
            self.branch.requires_grad_(False).eval()
        if semantic_mode == 'feature':
            self.semantic_projection = nn.Sequential(
                nn.Conv2d(self.branch.dec_embed_dim, semantic_dim, 1), nn.GELU())
            self.gaussian_classifier = nn.Sequential(
                nn.LayerNorm(semantic_dim), nn.Linear(semantic_dim, semantic_hidden_dim),
                nn.GELU(), nn.Linear(semantic_hidden_dim, 1))
        self.renderer = GaussianRenderer(background_color=[0., 0., 0.])
        if ckpt:
            self.load_state_dict(load_checkpoint(resolve_gs_checkpoint(ckpt)), strict=True)
        print(f'[Rendered referring] strict GS init={gs_checkpoint}; decoder={decoder_type}; '
              f'start={branch_start}; inter_frame={branch_inter_frame_mode}; PWAM={pwam_token_scope}; '
              f'branch init={referring_checkpoint or "new"}; reconstruction frozen')

    @property
    def encoder(self):
        return self.reconstruction.backbone.aggregator.patch_embed

    def train(self, mode=True):
        super().train(mode)
        self.reconstruction.eval()
        if self.freeze_referring_branch:
            self.branch.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        b, v, _, h, w = images.shape
        aggregator = self.reconstruction.backbone.aggregator
        for name in ('_resnet_mean', '_resnet_std'):
            value = getattr(aggregator, name)
            if value.device != images.device:
                setattr(aggregator, name, value.to(images.device))
        patch = aggregator.patch_size
        padded = F.pad(images.flatten(0, 1), (0, (-w) % patch, 0, (-h) % patch), mode='replicate')
        padded = padded.reshape(b, v, 3, *padded.shape[-2:])
        amp_enabled = torch.is_autocast_enabled(images.device.type)
        amp_dtype = torch.get_autocast_dtype(images.device.type)
        captured, masks = [], []
        def capture(module, args):
            captured.append(args[0].detach())
        def semantic_head(tokens, rgb, prefix):
            if len(captured) != 1 or prefix != self.branch.patch_start_idx:
                raise RuntimeError('Unexpected Omega initial tokens / prefix')
            states = [part for i in self.fusion_pairs for part in tokens[i].chunk(2, -1)]
            seed = captured[0]
            if self.branch_start == 'pretrained_input':
                seed = tokens[self.fusion_pairs[0] - 1].chunk(2, -1)[1]
                seed = seed.reshape(b * v, seed.shape[2], seed.shape[3])
            with torch.autocast(images.device.type, enabled=amp_enabled, dtype=amp_dtype):
                if self.semantic_mode == 'feature':
                    with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_referring_branch):
                        predictions, features = self.branch(
                            seed, states, rgb, input_ids, attention_mask, return_features=True)
                    masks.extend(predictions)
                    features = self.semantic_projection(features)
                    features = F.interpolate(features, rgb.shape[-2:], mode='bilinear', align_corners=False)
                    return features.reshape(b, v, -1, *rgb.shape[-2:]).permute(0, 1, 3, 4, 2).float()
                masks.extend(self.branch(seed, states, rgb, input_ids, attention_mask))
            return masks[-1].float().sigmoid()[..., None]
        handle = aggregator.frame_blocks[0].register_forward_pre_hook(capture)
        try:
            # Do NOT use no_grad here: frozen geometry has no parameter graph,
            # but the callback, voxel fusion and renderer must carry mask grads.
            result = self.reconstruction(padded, gaussian_feature_head=semantic_head)
        finally:
            handle.remove()
        gs = result['gaussians']
        semantic_features = gs.pop('semantic_features')
        if self.semantic_mode == 'feature':
            # Classify AFTER shared voxel fusion; each feature row belongs to
            # exactly the Gaussian at that row. Geometry remains frozen.
            probability = self.gaussian_classifier(semantic_features).squeeze(-1).float().sigmoid()
        else:
            probability = semantic_features[..., 0]
            if self.semantic_fusion == 'geometry':
                from .geometric_semantic_fusion import fuse_visible_probabilities
                probability, fusion_stats = fuse_visible_probabilities(
                    gs['means'], gs['valid'], masks[-1].float().sigmoid(),
                    result['depth'], result['camera_poses'], result['camera_intrinsics'],
                    probability, (h, w), **self.geometry_fusion_options)
                result['geometry_fusion_diagnostics'] = fusion_stats
        probability = probability * gs['valid']
        # Joint attribute fusion can make geometry slices share an autograd
        # container with semantics even though their derivatives are zero.
        # Keep geometry explicitly constant; only semantic probability trains.
        for key in ('means', 'rotations', 'scales', 'opacities', 'colors', 'confidence'):
            gs[key] = gs[key].detach()
        gs['referring_probability'] = probability
        mask_gs = {**gs, 'colors': probability[..., None].expand(-1, -1, 3), 'sh_degree': None}
        with torch.autocast(images.device.type, enabled=False):
            rendered = self.renderer(mask_gs, result['camera_poses'], result['camera_intrinsics'],
                                     padded.shape[-2:])
            mask = rendered['rgb'][:, :, 0, :h, :w].float().clamp(1e-6, 1 - 1e-6)
        result.update(referring_mask_pred=torch.logit(mask), referring_mask_probability=mask,
                      rendered_referring_mask_pred=torch.logit(mask),
                      direct_referring_mask_pred=masks[-1][..., :h, :w],
                      layer_referring_mask_preds=[m[..., :h, :w] for m in masks[:-1]],
                      rendered_alpha=rendered['alpha'][..., :h, :w])
        return result


class RenderedReferringLoss(nn.Module):
    def __init__(self, weight_dict=None, layer_weight=0., render_weight=1., direct_weight=0.):
        super().__init__()
        import math
        if any(not math.isfinite(x) or x < 0 for x in (layer_weight, render_weight, direct_weight)):
            raise ValueError('Loss weights must be finite and nonnegative')
        if render_weight + direct_weight + layer_weight <= 0:
            raise ValueError('At least one supervision term is required')
        self.render_weight, self.direct_weight, self.layer_weight = render_weight, direct_weight, layer_weight
        self.mask_loss = ReferringMaskLoss(weight_dict=weight_dict, layer_weight=1.)

    def forward(self, prediction, views, **kwargs):
        gt = {'referring_masks': torch.stack([view['referring_mask'] for view in views], 1)}
        rendered, details = self.mask_loss({'referring_mask_pred': prediction['referring_mask_pred']}, gt)
        with torch.set_grad_enabled(torch.is_grad_enabled() and (self.direct_weight > 0 or self.layer_weight > 0)):
            direct, direct_details = self.mask_loss({'referring_mask_pred': prediction['direct_referring_mask_pred']}, gt)
            auxiliary = direct.new_zeros(())
            if self.layer_weight > 0:
                for mask in prediction['layer_referring_mask_preds']:
                    value, _ = self.mask_loss({'referring_mask_pred': mask}, gt)
                    auxiliary = auxiliary + value
        total = self.render_weight * rendered + self.direct_weight * direct + self.layer_weight * auxiliary
        # Preserve paired per-sample/per-view tensors for full Direct accuracy tables.
        # The scalar logger already excludes these tensors.
        details.update({f'direct_{key}': value for key, value in direct_details.items()})
        details.update(loss_rendered_2d=rendered.detach(), loss_direct_2d=direct.detach(),
                       loss_auxiliary_2d=auxiliary.detach())
        if 'geometry_fusion_diagnostics' in prediction:
            rows = prediction['geometry_fusion_diagnostics']
            for key in ('supported_fraction', 'fallback_fraction', 'mean_valid_views'):
                details['geometry_fusion_' + key] = rendered.new_tensor(sum(row[key] for row in rows) / len(rows))
        if 'rendered_alpha' in prediction:
            alpha = prediction['rendered_alpha'].detach()
            target = gt['referring_masks'].float()
            details['gs_alpha_mean'] = alpha.mean()
            details['gs_target_alpha_mean'] = (alpha * target).sum() / target.sum().clamp_min(1)
        return total, details

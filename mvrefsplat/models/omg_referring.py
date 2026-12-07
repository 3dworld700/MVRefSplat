"""Omega backbone with a trainable 2D referring decoder."""
from pathlib import Path
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import RobertaModel
from safetensors.torch import load_file
from .pwam import PWAM
from .loss import ReferringMaskLoss


def load_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'model.safetensors'
    if not path.is_file():
        raise FileNotFoundError(path)
    state = (load_file(str(path)) if path.suffix == '.safetensors' else
             torch.load(path, map_location='cpu', weights_only=True))
    for key in ('model', 'state_dict'):
        if key in state and isinstance(state[key], dict):
            state = state[key]
    return state


class OMGReferringModel(nn.Module):
    def __init__(self, backbone_checkpoint, text_model_name='./ckpts/roberta-base',
                 use_checkpoint=True, ckpt=None, branch_start='initial_tokens',
                 branch_inter_frame_mode='native', pwam_token_scope='all'):
        super().__init__()
        if branch_inter_frame_mode not in ('native', 'global'):
            raise ValueError('branch_inter_frame_mode must be native or global')
        if pwam_token_scope not in ('all', 'patch'):
            raise ValueError('pwam_token_scope must be all or patch')
        if branch_start not in ('initial_tokens', 'pretrained_input'):
            raise ValueError('branch_start must be initial_tokens or pretrained_input')
        self.branch_start = branch_start
        from vggt_omega.models import VGGTOmega
        self.backbone = VGGTOmega(enable_camera=False, enable_depth=False,
                                  enable_alignment=False, autocast=False)
        state = load_checkpoint(backbone_checkpoint)
        combined_state = None
        if ckpt and Path(ckpt) == Path(backbone_checkpoint):
            state = {k.removeprefix('module.'): v for k, v in state.items()}
            combined_state = state
        if any(k.startswith('backbone.') for k in state):
            state = {k[len('backbone.'):]: v for k, v in state.items() if k.startswith('backbone.')}
        state = {k[len('aggregator.'):]: v for k, v in state.items() if k.startswith('aggregator.')}
        if not state:
            raise ValueError('Expected Omega aggregator weights, not Pi3 weights')
        aggregator = self.backbone.aggregator
        aggregator.load_state_dict(state, strict=True)
        self.backbone.requires_grad_(False).eval()
        self.train_backbone = False
        if aggregator.depth < 7:
            raise ValueError('Expected at least seven frame/inter-frame pairs')
        self.fusion_pairs = tuple(range(aggregator.depth - 6, aggregator.depth))
        aggregator.cached_layer_indices.update(self.fusion_pairs)
        aggregator.cached_layer_indices.add(self.fusion_pairs[0] - 1)
        self.branch = OmegaNativeTextSegmentationBranch(
            text_model_name, aggregator, self.fusion_pairs, use_checkpoint=use_checkpoint,
            inter_frame_mode=branch_inter_frame_mode, pwam_token_scope=pwam_token_scope)
        if ckpt:
            self.load_state_dict(combined_state if combined_state is not None else load_checkpoint(ckpt), strict=True)
        print(f'[OMG referring] decoder={type(self.branch).__name__}, branch_start={branch_start}, '
              f'inter_frame_mode={branch_inter_frame_mode}, '
              f'pwam_token_scope={pwam_token_scope}, '
              f'decoder_init={backbone_checkpoint}; frozen Omega backbone.')

    @property
    def encoder(self):
        return self.backbone.aggregator.patch_embed

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        aggregator = self.backbone.aggregator
        for name in ('_resnet_mean', '_resnet_std'):
            value = getattr(aggregator, name)
            if value.device != images.device:
                setattr(aggregator, name, value.to(device=images.device))
        for name, module in (('backbone', self.backbone), ('branch', self.branch)):
            device = next(module.parameters()).device
            if device != images.device:
                raise RuntimeError(f'{name} is on {device}, input is on {images.device}; move the model and batch to the same device')
        b, v, _, h, w = images.shape
        patch = aggregator.patch_size
        padded = F.pad(images.flatten(0, 1), (0, (-w) % patch, 0, (-h) % patch), mode='replicate')
        padded = padded.reshape(b, v, 3, *padded.shape[-2:])
        captured = []
        def capture(module, args):
            captured.append(args[0].detach())
        handle = aggregator.frame_blocks[0].register_forward_pre_hook(capture)
        try:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.train_backbone):
                tokens, prefix = aggregator(padded)
        finally:
            handle.remove()
        if len(captured) != 1 or prefix != self.branch.patch_start_idx:
            raise RuntimeError('Unexpected Omega token layout')
        states = [part for i in self.fusion_pairs for part in tokens[i].chunk(2, dim=-1)]
        if self.branch_start == 'initial_tokens':
            seed = captured[0]
        else:
            seed = tokens[self.fusion_pairs[0] - 1].chunk(2, dim=-1)[1]
            seed = seed.reshape(b * v, seed.shape[2], seed.shape[3])
        masks = [mask[..., :h, :w] for mask in self.branch(seed, states, padded, input_ids, attention_mask)]
        return {'referring_mask_pred': masks[-1], 'layer_referring_mask_preds': masks[:-1]}


class OMGReferringLoss(ReferringMaskLoss):
    def forward(self, pred, views, current_epoch=None, total_epochs=None):
        gt = {'referring_masks': torch.stack([view['referring_mask'] for view in views], dim=1)}
        return super().forward(pred, gt, current_epoch=current_epoch, total_epochs=total_epochs)


def referring_prediction_step(owner, local_idx, multimodal_hidden, visual_hidden,
                              text_embeds, attention_mask, batch, views,
                              tokens_per_view, height, width, return_features=False, images=None):
    """Apply PWAM, predict a mask, and inject visual features."""
    if getattr(owner, 'pwam_token_scope', 'all') == 'patch':
        # Split special tokens for EVERY view, also in the concatenated global
        # layout. PWAM InstanceNorm statistics then contain only patch tokens.
        layout = multimodal_hidden.reshape(batch, views, tokens_per_view, -1)
        prefix = owner.patch_start_idx
        special, patches = layout[:, :, :prefix], layout[:, :, prefix:]
        patches = patches.reshape(batch * views if local_idx % 2 == 0 else batch, -1, layout.shape[-1])
        residual = owner.fusion_modules[local_idx](patches, text_embeds, attention_mask)
        patches = patches + owner.res_gate(residual) * residual
        layout = torch.cat((special, patches.reshape(batch, views, tokens_per_view-prefix, -1)), dim=2)
        multimodal_hidden = layout.reshape_as(multimodal_hidden)
    else:
        residual = owner.fusion_modules[local_idx](multimodal_hidden, text_embeds, attention_mask)
        multimodal_hidden = multimodal_hidden + owner.res_gate(residual) * residual
    fused_features = multimodal_hidden
    mask_input = multimodal_hidden.reshape(batch * views, tokens_per_view, -1)
    if getattr(owner.mask_decoder, 'needs_rgb', False):
        mask = owner.predict_mask(mask_input, height, width, images=images)
    else:
        mask = owner.predict_mask(mask_input, height, width)
    mask = mask.reshape(batch, views, height, width)
    if local_idx < len(owner.controlnet_injectors):
        multimodal_hidden = multimodal_hidden + owner.controlnet_injectors[local_idx](visual_hidden)
    if return_features:
        return multimodal_hidden, mask, fused_features
    return multimodal_hidden, mask


class OmegaNativeTextSegmentationBranch(nn.Module):
    def __init__(self, text_model_name, aggregator, fusion_pairs, use_checkpoint=True,
                 inter_frame_mode='native', pwam_token_scope='all'):
        if inter_frame_mode not in ('native', 'global'):
            raise ValueError('inter_frame_mode must be native or global')
        if pwam_token_scope not in ('all', 'patch'):
            raise ValueError('pwam_token_scope must be all or patch')
        blocks = [block for i in fusion_pairs
                  for block in (aggregator.frame_blocks[i], aggregator.inter_frame_blocks[i])]
        super().__init__()
        dim = aggregator.camera_token.shape[-1]
        heads = aggregator.frame_blocks[0].attn.num_heads
        self.dec_embed_dim = dim
        self.patch_size = aggregator.patch_size
        self.patch_start_idx = aggregator.patch_token_start
        self.use_checkpoint = use_checkpoint
        self.text_encoder = RobertaModel.from_pretrained(text_model_name, add_pooling_layer=False,
                                                        local_files_only=True)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, dim)
        self.multimodal_decoder = nn.ModuleList([deepcopy(block) for block in blocks])
        if len(self.multimodal_decoder) != 12:
            raise ValueError('Expected twelve multimodal blocks')
        self.multimodal_decoder.requires_grad_(True)
        self.fusion_modules = nn.ModuleList([
            PWAM(dim=dim, v_in_channels=dim, l_in_channels=dim,
                 key_channels=dim, value_channels=dim, num_heads=heads) for _ in range(12)])
        self.res_gate = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.ReLU(),
                                      nn.Linear(dim, dim, bias=False), nn.Tanh())
        self.mask_decoder = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(),
                                           nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(),
                                           nn.Conv2d(dim, 1, 1))
        self.controlnet_injectors = nn.ModuleList([nn.Linear(dim, dim) for _ in range(12)])
        for layer in self.controlnet_injectors:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # As in the original ordering, the last injection follows the last
        # prediction and has no downstream consumer. Do not optimize dead params.
        self.controlnet_injectors[-1].requires_grad_(False)
        self.omega_rope = deepcopy(aggregator.rope_embed)
        self.pwam_token_scope = pwam_token_scope
        self.inter_frame_types = (tuple(aggregator.inter_frame_attention_types[i] for i in fusion_pairs)
                                  if inter_frame_mode == 'native' else ('global',) * len(fusion_pairs))

    def predict_mask(self, hidden, height, width, images=None):
        patches = hidden[:, self.patch_start_idx:]
        patches = patches.reshape(-1, height // self.patch_size, width // self.patch_size,
                                  self.dec_embed_dim).permute(0, 3, 1, 2)
        if getattr(self.mask_decoder, 'needs_rgb', False):
            return self.mask_decoder(patches, images.flatten(0, 1), (height, width))
        return F.interpolate(self.mask_decoder(patches), (height, width), mode='bilinear', align_corners=False)

    def frame_rope(self, height, width, device):
        with torch.no_grad():
            sin, cos = self.omega_rope(H=height // self.patch_size, W=width // self.patch_size)
        return sin.to(device=device, dtype=torch.float32), cos.to(device=device, dtype=torch.float32)

    def run_native_block(self, index, hidden, batch, views, tokens_per_view, frame_rope):
        block = self.multimodal_decoder[index]
        def execute(tokens, rope):
            if self.training and self.use_checkpoint:
                return checkpoint(block, tokens, rope, use_reentrant=False)
            return block(tokens, rope)
        if index % 2 == 0:
            return execute(hidden.reshape(batch * views, tokens_per_view, -1), frame_rope)
        hidden = hidden.reshape(batch, views, tokens_per_view, -1)
        attention_type = self.inter_frame_types[index // 2]
        if attention_type == 'global':
            return execute(hidden.reshape(batch, views * tokens_per_view, -1), None)
        if attention_type != 'register':
            raise ValueError(f'Unknown Omega attention type: {attention_type}')
        prefix = self.patch_start_idx
        special = hidden[:, :, :prefix].reshape(batch, views * prefix, -1)
        special = execute(special, None).reshape(batch, views, prefix, -1)
        # Official register-only attention leaves patch tokens untouched.
        return torch.cat((special, hidden[:, :, prefix:]), 2).reshape(batch, views * tokens_per_view, -1)

    def forward(self, initial_tokens, visual_states, images, input_ids, attention_mask, return_features=False):
        if len(visual_states) != 12:
            raise ValueError('Omega branch requires twelve visual states')
        b, v, _, h, w = images.shape
        n = initial_tokens.shape[1]
        text = self.text_proj(self.text_encoder(
            input_ids=input_ids.long(), attention_mask=attention_mask).last_hidden_state)
        frame_rope = self.frame_rope(h, w, images.device)
        hidden, masks = initial_tokens, []
        for index, visual in enumerate(visual_states):
            hidden = self.run_native_block(index, hidden, b, v, n, frame_rope)
            if index % 2 == 0:
                visual = visual.reshape(b * v, n, -1)
                words = text[:, None].expand(-1, v, -1, -1).reshape(b * v, text.shape[1], -1)
                word_mask = attention_mask[:, None].expand(-1, v, -1).reshape(b * v, -1, 1).float()
            else:
                visual = visual.reshape(b, v * n, -1)
                words, word_mask = text, attention_mask[..., None].float()
            hidden, mask, features = referring_prediction_step(
                self, index, hidden, visual, words, word_mask, b, v, n, h, w,
                return_features=True, images=images)
            masks.append(mask)
        if return_features:
            features = features.reshape(b * v, n, -1)[:, self.patch_start_idx:]
            features = features.reshape(b * v, h // self.patch_size, w // self.patch_size, -1).permute(0, 3, 1, 2)
            return masks, features
        return masks

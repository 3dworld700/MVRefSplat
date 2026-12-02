"""Omega backbone with selectable MVGGT or native Omega 2D referring decoder."""
from pathlib import Path
from functools import partial
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import RobertaModel
from safetensors.torch import load_file
from .mvggt_training import PWAM
from .layers.block import BlockRope
from .layers.attention import FlashAttentionRope
from .layers.pos_embed import RoPE2D, PositionGetter
from .dinov2.layers import Mlp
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
                 decoder_type='omega', decoder_init_checkpoint=None,
                 branch_inter_frame_mode='native', pwam_token_scope='all'):
        super().__init__()
        if decoder_type not in ('omega', 'mvggt'):
            raise ValueError('decoder_type must be omega or mvggt')
        if branch_inter_frame_mode not in ('native', 'global'):
            raise ValueError('branch_inter_frame_mode must be native or global')
        if decoder_type != 'omega' and branch_inter_frame_mode != 'native':
            raise ValueError('branch_inter_frame_mode only applies to native Omega branches')
        if pwam_token_scope not in ('all', 'patch'):
            raise ValueError('pwam_token_scope must be all or patch')
        if decoder_type != 'omega' and pwam_token_scope != 'all':
            raise ValueError('This patch-only experiment requires native Omega decoder')
        if branch_start not in ('initial_tokens', 'pretrained_input'):
            raise ValueError('branch_start must be initial_tokens or pretrained_input')
        if decoder_type == 'mvggt' and not decoder_init_checkpoint:
            raise ValueError('MVGGT control requires decoder_init_checkpoint pointing to Pi3 weights')
        if decoder_type == 'omega' and decoder_init_checkpoint:
            raise ValueError('Native Omega decoder copies backbone weights; do not supply Pi3 weights')
        if decoder_type == 'mvggt' and branch_start != 'initial_tokens':
            raise ValueError('MVGGT control starts from initial_tokens')
        self.branch_start, self.decoder_type = branch_start, decoder_type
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
        if ckpt:
            self.load_state_dict(combined_state if combined_state is not None else load_checkpoint(ckpt), strict=True)
        print(f'[OMG referring] decoder={type(self.branch).__name__}, branch_start={branch_start}, '
              f'inter_frame_mode={branch_inter_frame_mode}, '
              f'pwam_token_scope={pwam_token_scope}, '
              f'decoder_init={decoder_init_checkpoint or backbone_checkpoint}; frozen Omega backbone.')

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


def referring_fusion_step(owner, local_idx, multimodal_hidden, visual_hidden,
                          text_embeds, attention_mask, pos, batch, views,
                          tokens_per_view, height, width, use_checkpoint, return_features=False):
    """Original MVGGT step: decoder -> PWAM/gate -> mask -> zero injection."""
    block = owner.multimodal_decoder[local_idx]
    if use_checkpoint:
        multimodal_hidden = checkpoint(block, multimodal_hidden, xpos=pos, use_reentrant=False)
    else:
        multimodal_hidden = block(multimodal_hidden, xpos=pos)
    return referring_prediction_step(owner, local_idx, multimodal_hidden, visual_hidden,
                                      text_embeds, attention_mask, batch, views,
                                      tokens_per_view, height, width, return_features=return_features)


def referring_prediction_step(owner, local_idx, multimodal_hidden, visual_hidden,
                              text_embeds, attention_mask, batch, views,
                              tokens_per_view, height, width, return_features=False, images=None):
    """Shared PWAM/gate/mask/injection after either MVGGT or Omega attention."""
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


class MVGGTTextSegmentationBranch(nn.Module):
    """Same 12-block/PWAM/gate/zero-injector/shared-mask design as MVGGT."""
    def predict_mask(self, hidden, height, width, images=None):
        patches = hidden[:, self.patch_start_idx:]
        patches = patches.reshape(-1, height // self.patch_size, width // self.patch_size,
                                  self.dec_embed_dim).permute(0, 3, 1, 2)
        if getattr(self.mask_decoder, 'needs_rgb', False):
            return self.mask_decoder(patches, images.flatten(0, 1), (height, width))
        return F.interpolate(self.mask_decoder(patches), (height, width), mode='bilinear', align_corners=False)

    def __init__(self, text_model_name, dim=1024, heads=16, patch_size=16,
                 patch_start_idx=17, decoder_init_checkpoint=None, use_checkpoint=True,
                 decoder_blocks=None):
        super().__init__()
        self.dec_embed_dim = dim
        self.patch_size, self.patch_start_idx = patch_size, patch_start_idx
        self.use_checkpoint = use_checkpoint
        self.rope = RoPE2D(freq=100)
        self.position_getter = PositionGetter()
        self.text_encoder = RobertaModel.from_pretrained(text_model_name, add_pooling_layer=False,
                                                        local_files_only=True)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, dim)
        self.multimodal_decoder = (nn.ModuleList([
            BlockRope(dim=dim, num_heads=heads, mlp_ratio=4, qkv_bias=True,
                      proj_bias=True, ffn_bias=True, drop_path=0.,
                      norm_layer=partial(nn.LayerNorm, eps=1e-6), act_layer=nn.GELU,
                      ffn_layer=Mlp, init_values=.01, qk_norm=True,
                      attn_class=FlashAttentionRope, rope=self.rope) for _ in range(12)])
                                  if decoder_blocks is None else
                                  nn.ModuleList([deepcopy(block) for block in decoder_blocks]))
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
        if decoder_init_checkpoint:
            # Original MVGGT initializes its copied decoder from Pi3 layers
            # 24..35. Keep this option separate from the Omega-GS checkpoint.
            state = load_checkpoint(decoder_init_checkpoint)
            remapped = {}
            for key, value in state.items():
                if not key.startswith('decoder.'):
                    continue
                index, rest = key[len('decoder.'):].split('.', 1)
                if 24 <= int(index) <= 35:
                    remapped[f'{int(index) - 24}.{rest}'] = value
            self.multimodal_decoder.load_state_dict(remapped, strict=True)

    def forward(self, initial_tokens, visual_states, images, input_ids, attention_mask, return_features=False):
        if len(visual_states) != 12:
            raise ValueError('MVGGT branch requires twelve alternating visual states')
        b, v, _, h, w = images.shape
        n = initial_tokens.shape[1]
        text = self.text_encoder(input_ids=input_ids.long(), attention_mask=attention_mask).last_hidden_state
        text = self.text_proj(text)
        pos = self.position_getter(b * v, h // self.patch_size, w // self.patch_size, images.device).to(images.device) + 1
        special_pos = pos.new_zeros(b * v, self.patch_start_idx, 2)
        pos = torch.cat((special_pos, pos), 1)
        mm = initial_tokens
        masks = []
        for i, visual in enumerate(visual_states):
            if i % 2 == 0:
                mm, visual, pos = (x.reshape(b * v, n, -1) for x in (mm, visual, pos))
                words = text[:, None].expand(-1, v, -1, -1).reshape(b * v, text.shape[1], -1)
                word_mask = attention_mask[:, None].expand(-1, v, -1).reshape(b * v, -1, 1).float()
            else:
                mm, visual, pos = (x.reshape(b, v * n, -1) for x in (mm, visual, pos))
                words, word_mask = text, attention_mask[..., None].float()
            mm, mask, features = referring_fusion_step(
                self, i, mm, visual, words, word_mask, pos, b, v, n, h, w,
                use_checkpoint=self.training and self.use_checkpoint, return_features=True)
            masks.append(mask)
        if return_features:
            features = features.reshape(b * v, n, -1)[:, self.patch_start_idx:]
            features = features.reshape(b * v, h // self.patch_size, w // self.patch_size, -1).permute(0, 3, 1, 2)
            return masks, features
        return masks


class OmegaNativeTextSegmentationBranch(MVGGTTextSegmentationBranch):
    def __init__(self, text_model_name, aggregator, fusion_pairs, use_checkpoint=True,
                 inter_frame_mode='native', pwam_token_scope='all'):
        if inter_frame_mode not in ('native', 'global'):
            raise ValueError('inter_frame_mode must be native or global')
        if pwam_token_scope not in ('all', 'patch'):
            raise ValueError('pwam_token_scope must be all or patch')
        blocks = [block for i in fusion_pairs
                  for block in (aggregator.frame_blocks[i], aggregator.inter_frame_blocks[i])]
        super().__init__(text_model_name, dim=aggregator.camera_token.shape[-1],
                         heads=aggregator.frame_blocks[0].attn.num_heads,
                         patch_size=aggregator.patch_size, patch_start_idx=aggregator.patch_token_start,
                         use_checkpoint=use_checkpoint, decoder_blocks=blocks)
        self.omega_rope = deepcopy(aggregator.rope_embed)
        self.pwam_token_scope = pwam_token_scope
        self.inter_frame_types = (tuple(aggregator.inter_frame_attention_types[i] for i in fusion_pairs)
                                  if inter_frame_mode == 'native' else ('global',) * len(fusion_pairs))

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

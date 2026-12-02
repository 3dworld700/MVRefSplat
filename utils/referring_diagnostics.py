"""Opt-in pre-clipping gradient and bounded PWAM token-attention diagnostics."""
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image


def rms(tensor):
    return tensor.detach().float().square().mean().sqrt().item()


class ReferringDiagnostics:
    def __init__(self, model, output_dir, interval=100, max_steps=4, max_words=12):
        if interval < 1 or max_steps < 1 or max_words < 1:
            raise ValueError('Diagnostic limits must be positive')
        self.model, self.interval, self.max_steps, self.max_words = model, interval, max_steps, max_words
        self.root = Path(output_dir) / 'diagnostics'
        self.active = False
        self.saved = 0
        self.handles = []
        self.attention_modules = []
        for name, module in model.named_modules():
            if name.endswith('image_lang_att'):
                module._diagnostic_callback = lambda weights, name=name: self.attention(name, weights)
                self.attention_modules.append(module)
                self.handles.append(module.register_forward_hook(self.attention_fallback(name)))
            if any(part in name.split('.') for part in ('fusion_modules', 'controlnet_injectors')):
                # Capture top-level modules, not their internal convolutions.
                if name.split('.')[-1].isdigit():
                    self.handles.append(module.register_forward_hook(self.activation_hook(name)))
            if name.endswith('res_gate'):
                self.handles.append(module.register_forward_hook(self.activation_hook(name, gate=True)))

    def begin(self, step, images, views, text):
        self.active = self.saved < self.max_steps and step % self.interval == 0
        if not self.active:
            return
        self.step = int(step)
        self.shape = tuple(images.shape)
        self.ids = text['input_ids'][0].detach().cpu()
        self.word_mask = text['attention_mask'][0].detach().cpu().bool()
        self.gt = torch.stack([view['referring_mask'][0] for view in views]).detach().float().cpu()
        self.activations, self.attentions = {}, {}
        self.attention_sources = {}
        self.layer_masks = []
        self.gate_calls = {}

    def close(self):
        self.active = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module in self.attention_modules:
            module._diagnostic_callback = None

    def observe_predictions(self, prediction):
        if self.active and 'referring_mask_pred' in prediction:
            masks = list(prediction.get('layer_referring_mask_preds', [])) + [prediction['referring_mask_pred']]
            self.layer_masks = [mask[0].detach().float().sigmoid().cpu() for mask in masks]

    def activation_hook(self, name, gate=False):
        def hook(module, args, output):
            if not self.active or not isinstance(output, torch.Tensor):
                return
            record_name = name
            if gate:
                index = self.gate_calls.get(name, 0)
                self.gate_calls[name] = index + 1
                if index >= 12:
                    return
                record_name = f'{name}.forward_call_{index:02d}'
            value = output.detach().float()
            row = dict(input_rms=rms(args[0]), output_rms=rms(value))
            for label, tensor in (('input', args[0]), ('output', value)):
                selected = self.patch_tokens(tensor)
                if selected is not None:
                    row[f'{label}_patch_rms'] = rms(selected)
            row['output_input_ratio'] = row['output_rms'] / max(row['input_rms'], 1e-12)
            if gate:
                row['gate_abs_mean'] = value.abs().mean().item()
                row['gate_saturated_fraction'] = (value.abs() > .95).float().mean().item()
                row['gated_residual_rms'] = rms(value * args[0].detach().float())
                selected = self.patch_tokens(value * args[0].detach().float())
                if selected is not None:
                    row['gated_residual_patch_rms'] = rms(selected)
                    row['gate_patch_saturated_fraction'] = (self.patch_tokens(value).abs() > .95).float().mean().item()
            self.activations[record_name] = row
            if output.requires_grad:
                def capture_gradient(gradient):
                    row['output_grad_rms_scaled'] = rms(gradient)
                output.register_hook(capture_gradient)
        return hook

    def patch_tokens(self, tensor):
        owner = self.model.branch if hasattr(self.model, 'branch') else self.model
        dim = getattr(owner, 'dec_embed_dim', None)
        if tensor.ndim != 3 or tensor.shape[-1] != dim:
            return None
        _, views, _, height, width = self.shape
        n = owner.patch_start_idx + math.ceil(height / owner.patch_size) * math.ceil(width / owner.patch_size)
        patches = n - owner.patch_start_idx
        if getattr(owner, 'pwam_token_scope', 'all') == 'patch' and tensor.shape[1] in (patches, views * patches):
            return tensor
        if tensor.shape[1] == n:
            return tensor[:, owner.patch_start_idx:]
        if tensor.shape[1] == views * n:
            return tensor.reshape(-1, views, n, dim)[:, :, owner.patch_start_idx:]
        return None

    def attention_fallback(self, name):
        def hook(module, args, output):
            if not self.active or name in self.attentions:
                return
            # Older server copies of PWAM have no in-forward callback. Rebuild
            # only Q/K text attention (not visual self-attention), without grad.
            # Suppress our activation hooks while invoking query/key modules.
            was_active = self.active
            self.active = False
            try:
                with torch.no_grad():
                    x, language, mask = args
                    batch, tokens, _ = x.shape
                    mask = mask.permute(0, 2, 1)
                    query = module.f_query(x.permute(0, 2, 1)).permute(0, 2, 1)
                    key = module.f_key(language.permute(0, 2, 1)) * mask
                    query = query.reshape(batch, tokens, module.num_heads, -1).permute(0, 2, 1, 3)
                    key = key.reshape(batch, module.num_heads, -1, language.shape[1])
                    scores = (query @ key) * (module.key_channels ** -.5)
                    weights = (scores + (1e4 * mask.unsqueeze(1) - 1e4)).softmax(-1)
            finally:
                self.active = was_active
            self.attention(name, weights.detach(), source='reconstructed_qk')
        return hook

    def attention(self, name, weights, source='in_forward'):
        if not self.active or name in self.attentions:
            return  # Reentrant/checkpoint recomputation must not duplicate maps.
        b, v, _, h, w = self.shape
        # Works with Pi3 patch14 and Omega patch16, including padded input sizes.
        owner = self.model.branch if hasattr(self.model, 'branch') else self.model
        patch = owner.patch_size
        prefix = owner.patch_start_idx
        gh, gw = math.ceil(h / patch), math.ceil(w / patch)
        n = prefix + gh * gw
        offset = prefix
        if weights.shape[2] == n:
            selected = weights[:v].float().mean(1)
        elif weights.shape[2] == v * n:
            selected = weights[0].float().mean(0).reshape(v, n, -1)
        elif weights.shape[2] == gh * gw:
            selected = weights[:v].float().mean(1)
            offset = 0
        elif weights.shape[2] == v * gh * gw:
            selected = weights[0].float().mean(0).reshape(v, gh * gw, -1)
            offset = 0
        else:
            return
        indices = self.word_mask.nonzero().flatten()[:self.max_words]
        maps = selected[:, offset:, indices.to(selected.device)].permute(0, 2, 1)
        maps = maps.reshape(v, len(indices), gh, gw).cpu()
        self.attentions[name] = (indices, maps)
        self.attention_sources[name] = source

    def write(self, scale=1.):
        if not self.active:
            return
        folder = self.root / f'step_{self.step:08d}'
        folder.mkdir(parents=True, exist_ok=True)
        groups = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            parts = name.split('.')
            if parts[0] == 'branch':
                parts = parts[1:]
            key = '.'.join(parts[:2]) if parts[0] in (
                'fusion_modules', 'multimodal_decoder', 'controlnet_injectors') else parts[0]
            row = groups.setdefault(key, dict(parameters=0, missing_grad=0, nonfinite_grad=0,
                                              grad_sq=0., weight_sq=0., max_abs_grad=0.))
            row['parameters'] += parameter.numel()
            row['weight_sq'] += parameter.detach().float().square().sum().item()
            if parameter.grad is None:
                row['missing_grad'] += parameter.numel()
                continue
            grad = parameter.grad.detach().float() / scale
            finite = torch.isfinite(grad)
            row['nonfinite_grad'] += (~finite).sum().item()
            if finite.all():
                row['grad_sq'] += grad.square().sum().item()
                row['max_abs_grad'] = max(row['max_abs_grad'], grad.abs().max().item())
        for row in groups.values():
            row['grad_l2'] = math.sqrt(row.pop('grad_sq')) if not row['nonfinite_grad'] else None
            row['weight_l2'] = math.sqrt(row.pop('weight_sq'))
            row['grad_rms'] = (row['grad_l2'] / math.sqrt(row['parameters'])
                               if row['grad_l2'] is not None else None)
            row['grad_weight_ratio'] = (row['grad_l2'] / max(row['weight_l2'], 1e-12)
                                        if row['grad_l2'] is not None else None)
        alignment = {}
        mask_scores = []
        for layer, masks in enumerate(self.layer_masks):
            binary = masks > .5
            gt_binary = self.gt > .5
            intersection = (binary & gt_binary).sum().item()
            union = (binary | gt_binary).sum().item()
            mask_scores.append(dict(layer=layer, global_iou=(intersection + 1e-6) / (union + 1e-6)))
            for view, probability in enumerate(masks):
                Image.fromarray((probability.numpy() * 255).round().astype('uint8')).save(
                    folder / f'mask_layer{layer:02d}_v{view:02d}.png')
        for row in self.activations.values():
            if 'output_grad_rms_scaled' in row:
                row['output_grad_rms'] = row.pop('output_grad_rms_scaled') / scale
        for name, (indices, maps) in self.attentions.items():
            torch.save(dict(token_indices=indices, input_ids=self.ids, attention=maps), folder / f'{name}.pt')
            target = F.interpolate(self.gt[:, None], maps.shape[-2:], mode='area')[:, 0]
            for j, token_index in enumerate(indices.tolist()):
                for view, heat in enumerate(maps[:, j]):
                    up = F.interpolate(heat[None, None], self.gt.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
                    normalized = (up - up.min()) / (up.max() - up.min()).clamp_min(1e-8)
                    Image.fromarray((normalized.numpy() * 255).astype('uint8')).save(
                        folder / f'{name}_v{view:02d}_token{token_index:02d}.png')
            foreground = target.sum().item()
            if foreground > 0:
                # Report per-word relative concentration, not a foreground probability.
                mean_in = (maps * target[:, None]).sum((0, 2, 3)) / foreground
                mean_out = (maps * (1 - target[:, None])).sum((0, 2, 3)) / max((1 - target).sum().item(), 1e-8)
                alignment[name] = dict(token_indices=indices.tolist(),
                    foreground_background_attention_ratio=(mean_in / mean_out.clamp_min(1e-8)).tolist())
        report = dict(step=self.step, gradients='unscaled, before clipping', gradient_scale=scale,
                      groups=groups, activations=self.activations, attention_alignment=alignment,
                      attention_sources=self.attention_sources,
                      per_layer_masks=mask_scores,
                      input_ids=self.ids.tolist(),
                      frozen_module_modes={name: module.training for name, module in self.model.named_modules()
                          if name in ('encoder', 'decoder', 'backbone', 'reconstruction')},
                      warning='PWAM normalizes over words, not pixels. Heatmaps are independently normalized; use raw tensors for comparison.')
        (folder / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        self.saved += 1
        self.active = False

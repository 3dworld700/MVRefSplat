"""AnySplat-style reconstruction objectives with numerical safeguards."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class GaussianReconstructionLoss(nn.Module):
    def __init__(
        self,
        mse_weight=1.0,
        lpips_weight=0.05,
        depth_weight=0.1,
        opacity_weight=1.0e-4,
        depth_consistency_weight=0.0,
        detach_consistency_reference=True,
        strict_finite=False,
        clamp_rgb=True,
        lpips_chunk_size=1,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.lpips_weight = lpips_weight
        self.depth_weight = depth_weight
        self.opacity_weight = opacity_weight
        self.depth_consistency_weight = depth_consistency_weight
        self.detach_consistency_reference = detach_consistency_reference
        self.strict_finite = strict_finite
        self.clamp_rgb = clamp_rgb
        self.lpips_chunk_size = int(lpips_chunk_size)
        if self.lpips_chunk_size < 1:
            raise ValueError('lpips_chunk_size must be positive')

    def _perceptual_loss(self, perceptual, rgb, target):
        # Recompute each chunk on backward instead of retaining VGG activations
        # for every view. Weight the final partial chunk by its image count.
        def evaluate(a, b):
            return perceptual(a * 2.0 - 1.0, b * 2.0 - 1.0).mean()

        total = rgb.new_zeros(())
        for start in range(0, len(rgb), self.lpips_chunk_size):
            a = rgb[start:start + self.lpips_chunk_size]
            b = target[start:start + self.lpips_chunk_size]
            if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
                value = checkpoint(evaluate, a, b, use_reentrant=False)
            else:
                value = evaluate(a, b)
            total = total + value * (len(a) / len(rgb))
        return total

    @staticmethod
    def _scale_invariant_depth(pred, target, valid):
        """Scale-invariant log-depth loss over finite positive pixels only."""
        pred = pred.float()
        target = target.float()
        valid = (
            valid.bool()
            & torch.isfinite(pred)
            & torch.isfinite(target)
            & (pred > 1.0e-4)
            & (target > 1.0e-4)
        )

        if not valid.any():
            # Keep a differentiable zero without propagating NaN/Inf.
            return torch.nan_to_num(
                pred,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).sum() * 0.0

        pred_valid = pred[valid].clamp_min(1.0e-4)
        target_valid = target[valid].clamp_min(1.0e-4)
        delta = torch.log(pred_valid) - torch.log(target_valid)

        depth_loss = (
            delta.square().mean()
            - 0.5 * delta.mean().square()
        )
        return torch.nan_to_num(
            depth_loss,
            nan=0.0,
            posinf=10.0,
            neginf=0.0,
        )

    def forward(
        self,
        prediction,
        target_rgb,
        target_depth=None,
        perceptual=None,
        apply_depth_consistency=True,
    ):
        rendered = prediction["rendered"]

        raw_rgb = rendered["rgb"].float()
        invalid_rgb_pixels = (~torch.isfinite(raw_rgb)).sum()
        rgb = torch.nan_to_num(
            raw_rgb,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        if self.clamp_rgb:
            rgb = rgb.clamp(0.0, 1.0)

        target_rgb = torch.nan_to_num(
            target_rgb.float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        mse = F.mse_loss(rgb, target_rgb)

        if perceptual is None or self.lpips_weight == 0:
            lpips_loss = mse.detach() * 0.0
        else:
            lpips_loss = self._perceptual_loss(
                perceptual, rgb.flatten(0, 1), target_rgb.flatten(0, 1))

        if not self.strict_finite:
            lpips_loss = torch.nan_to_num(lpips_loss, nan=0.0, posinf=10.0, neginf=0.0)

        if target_depth is None:
            depth_loss = mse.detach() * 0.0
            invalid_depth_pixels = torch.zeros(
                (),
                device=mse.device,
                dtype=torch.long,
            )
        else:
            rendered_depth = rendered["depth"].float()
            target_depth = target_depth.float()
            invalid_depth_pixels = (
                (~torch.isfinite(rendered_depth))
                | (~torch.isfinite(target_depth))
            ).sum()
            depth_loss = self._scale_invariant_depth(
                rendered_depth,
                target_depth,
                torch.isfinite(target_depth),
            )

        consistency_loss = mse.detach() * 0.0
        if self.depth_consistency_weight > 0 and apply_depth_consistency:
            # Context-only, in the same predicted camera frame and scale as GS.
            # This is not the metric ScanNet sensor depth objective above.
            reference = prediction.get("consistency_depth")
            if reference is None:
                raise ValueError("Depth consistency requires context prediction depth")
            reference = (reference.detach() if self.detach_consistency_reference else reference).float()
            rendered_depth = rendered["depth"].float()
            if reference.shape != rendered_depth.shape:
                raise ValueError("Depth consistency requires matching view/pixel shapes")
            valid = torch.isfinite(reference) & (reference > 0)
            supplied_mask = prediction.get("consistency_mask")
            if supplied_mask is not None:
                valid = valid & supplied_mask.bool()
            if valid.any():
                consistency_loss = F.mse_loss(rendered_depth[valid], reference[valid])

        gaussian_valid = prediction["gaussians"].get("valid")
        opacity = torch.nan_to_num(
            prediction["gaussians"]["opacities"].float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        if gaussian_valid is not None:
            gaussian_valid = gaussian_valid.bool()

        if gaussian_valid is not None and gaussian_valid.any():
            opacity_reg = opacity[gaussian_valid].mean()
        elif opacity.numel() > 0:
            opacity_reg = opacity.mean()
        else:
            opacity_reg = mse.detach() * 0.0

        alpha = torch.nan_to_num(
            rendered["alpha"].float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        mean_alpha = alpha.mean()

        total = (
            self.mse_weight * mse
            + self.lpips_weight * lpips_loss
            + self.depth_weight * depth_loss
            + self.opacity_weight * opacity_reg
            + self.depth_consistency_weight * consistency_loss
        )

        # This is a final guard for reporting/rare invalid renderer outputs.
        # Persistent non-finite batches should still be diagnosed using the
        # counters below instead of being silently ignored.
        if self.strict_finite:
            # Let the existing all-rank skip guard reject invalid renders/losses.
            finite = torch.isfinite(raw_rgb).all() & torch.isfinite(rendered['depth']).all()
            total = torch.where(finite, total, total.new_full((), float('nan')))
        else:
            total = torch.nan_to_num(total, nan=0.0, posinf=100.0, neginf=0.0)

        return total, {
            "loss_mse": mse.detach(),
            "loss_lpips": lpips_loss.detach(),
            "loss_depth": depth_loss.detach(),
            "loss_depth_consistency": consistency_loss.detach(),
            "loss_opacity": opacity_reg.detach(),
            "psnr_context": (
                -10.0 * torch.log10(mse.clamp_min(1.0e-10))
            ).detach(),
            "mean_alpha": mean_alpha.detach(),
            "invalid_rgb_pixels": invalid_rgb_pixels.detach(),
            "invalid_depth_pixels": invalid_depth_pixels.detach(),
        }

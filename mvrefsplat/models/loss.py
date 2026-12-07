import torch
import torch.nn.functional as F
import torch.nn as nn


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the DICE loss with various strategies.
    Args:
        inputs: A float tensor of shape (B, V, H, W).
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs_sig = inputs.sigmoid()
    
    # Per-view loss calculation
    inputs_flat = inputs_sig.flatten(2)  # (B, V, H*W)
    targets_flat = targets.flatten(2)  # (B, V, H*W)
    numerator = 2 * (inputs_flat * targets_flat).sum(-1)  # (B, V)
    denominator = inputs_flat.sum(-1) + targets_flat.sum(-1)  # (B, V)
    per_view_loss = 1 - (numerator + eps) / (denominator + eps)  # (B, V)

    weights = torch.ones_like(per_view_loss)
    no_target_mask = (targets_flat.sum(-1) == 0)
    if no_target_mask.any():
        num_no_target_per_item = no_target_mask.sum(dim=1, keepdim=True)
        weights_for_no_target = 1.0 / torch.clamp(num_no_target_per_item, min=1)
        weights = torch.where(no_target_mask, weights_for_no_target, weights)
    per_view_loss = per_view_loss * weights
    
    final_loss = per_view_loss.mean()
    
    return final_loss


def iou_score(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the IoU score
    Args:
        inputs: A float tensor of shape (B, V, H, W).
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    # binary
    inputs = (inputs > 0.5).float() # (B, V, H, W)
    # flatten H, W
    inputs = inputs.flatten(2)  # (B, V, H*W)
    targets = targets.flatten(2)  # (B, V, H*W)
    numerator = (inputs * targets).sum(-1)  # (B, V)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator  # (B, V)
    score = (numerator + eps) / (denominator + eps)  # (B, V)
    score = score * (targets.sum(-1) > 0).float() # (B, V)
    score = torch.where((targets.sum(-1) > 0).float().sum(-1) > 0, score.sum(-1) / (targets.sum(-1) > 0).float().sum(-1), torch.zeros_like(score[:, 0])) # (B)
    return score.mean()


def iou_score_global(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Compute the IoU score
    Args:
        inputs: A float tensor of arbitrary shape..
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid() # (B, V, H, W)
    # binary
    inputs = (inputs > 0.5).float() # (B, V, H, W)
    # flatten
    inputs = inputs.flatten(1) # (B, V*H*W)
    targets = targets.flatten(1) # (B, V*H*W)
    numerator = (inputs * targets).sum(-1)  # (B)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator  # (B)
    score = (numerator + eps) / (denominator + eps)  # (B)
    return score.mean()


def iou_score_global_per_sample(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Computes global IoU for each sample in the batch.
    Returns a tensor of shape (B,).
    """
    inputs = inputs.sigmoid()
    inputs = (inputs > 0.5).float()
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    numerator = (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1) - numerator
    score = (numerator + eps) / (denominator + eps)
    return score

def iou_score_per_view(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    eps=1e-6,
):
    """
    Computes IoU for each view for each sample in the batch.
    Returns a tensor of shape (B, V).
    """
    inputs = inputs.sigmoid()
    inputs = (inputs > 0.5).float()  # (B, V, H, W)
    # flatten H, W
    inputs_flat = inputs.flatten(2)  # (B, V, H*W)
    targets_flat = targets.flatten(2)  # (B, V, H*W)
    numerator = (inputs_flat * targets_flat).sum(-1)  # (B, V)
    denominator = inputs_flat.sum(-1) + targets_flat.sum(-1) - numerator  # (B, V)
    score_per_view = (numerator + eps) / (denominator + eps)  # (B, V)
    return score_per_view

class ReferringMaskLoss(nn.Module):
    def __init__(self, weight_dict=None, layer_weight=0.5,):
        super().__init__()
        self.weight_dict = weight_dict if weight_dict is not None else {'loss_mask': 1, 'loss_dice': 1}
        self.layer_weight = layer_weight

    def forward(self, pred, gt, current_epoch=None, total_epochs=None):
        pred_masks = pred['referring_mask_pred']
        gt_masks = gt['referring_masks'] # (B, V, H, W)
        
        num_masks = gt_masks.shape[0] * gt_masks.shape[1]

        losses = {}
        losses["loss_mask"] = F.binary_cross_entropy_with_logits(pred_masks, gt_masks.float())
        losses["loss_dice"] = dice_loss(pred_masks, gt_masks)
        losses["iou_score"] = iou_score_global(pred_masks, gt_masks)
        iou_global_per_sample = iou_score_global_per_sample(pred_masks, gt_masks)
        iou_per_view = iou_score_per_view(pred_masks, gt_masks)
        # iou score just in frame with target
        losses["iou_score_in_frame_with_target"] = iou_score(pred_masks, gt_masks)
        total_loss = self.weight_dict['loss_mask'] * losses['loss_mask'] + self.weight_dict['loss_dice'] * losses['loss_dice']
        # Record the proportion of samples without a target, i.e., the proportion of samples where all views have no target.
        view_has_target = (gt_masks.sum(dim=(-1, -2)) > 0).float() # (B, V)
        sample_no_target = (view_has_target.sum(-1) == 0).float() # (B)
        losses["rate_no_target"] = sample_no_target.mean()

        # Record the average ratio of frames with a target to the total number of frames in each sample.
        view_has_target = gt_masks.sum(dim=(-1, -2)) > 0 # (B, V)
        rate_view_has_target = view_has_target.float().mean(-1) # (B)
        losses["rate_frame_with_target"] = rate_view_has_target.mean()

        # Record the pixel proportion of the target in each sample.
        pixel_rate_per_view = gt_masks.float().mean(dim=(-1, -2)) # (B, V)
        losses["rate_pixel_with_target"] = pixel_rate_per_view.mean()

        # Record the average pixel proportion of the target in frames that contain the target.
        if view_has_target.any():
            rate_pixel_in_target_frame = pixel_rate_per_view[view_has_target].mean()
        else:
            rate_pixel_in_target_frame = torch.tensor(0.0, device=gt_masks.device)
        losses["rate_pixel_in_target_frame"] = rate_pixel_in_target_frame
        # If there are prediction results for intermediate layers, calculate their losses.
        if 'layer_referring_mask_preds' in pred:
            layer_preds = pred['layer_referring_mask_preds']
            layer_losses = {}
            for i, layer_pred in enumerate(layer_preds):
                layer_losses[f"loss_mask_layer_{i}"] = F.binary_cross_entropy_with_logits(layer_pred, gt_masks.float())
                layer_losses[f"loss_dice_layer_{i}"] = dice_loss(layer_pred, gt_masks)
                layer_losses[f"iou_score_layer_{i}"] = iou_score_global(layer_pred, gt_masks)

                # Add intermediate layer losses to the total loss, multiplied by a weight coefficient.
                total_loss += self.layer_weight * (
                    self.weight_dict['loss_mask'] * layer_losses[f"loss_mask_layer_{i}"] + 
                    self.weight_dict['loss_dice'] * layer_losses[f"loss_dice_layer_{i}"]
                )
            
            # Add intermediate layer losses to details.
            losses.update(layer_losses)
        
        # Save detached versions of all losses for logging
        details = {f"refer_{k}": v.detach() for k, v in losses.items()}
        details['refer_iou_score_global_per_sample'] = iou_global_per_sample.detach()
        details['refer_iou_per_view'] = iou_per_view.detach()
        return total_loss, details

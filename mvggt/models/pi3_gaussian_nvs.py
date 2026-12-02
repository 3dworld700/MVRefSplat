"""Camera alignment and image metrics for strict ScanNet NVS."""
import torch
import torch.nn.functional as F

def align_gt_poses_to_prediction(gt_context, pred_context, gt_query):
    # Matrix products must also stay FP32 under the outer BF16 model context.
    with torch.autocast(device_type=gt_context.device.type, enabled=False):
        return _align_poses_fp32(gt_context, pred_context, gt_query)


def _align_poses_fp32(gt_context, pred_context, gt_query):
    """Fit Sim(3) from GT context camera centers to the MVGGT frame."""
    outputs = []
    for source, target, query in zip(gt_context.float(), pred_context.float(), gt_query.float()):
        x, y = source[:, :3, 3], target[:, :3, 3]
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        covariance = yc.T @ xc / max(1, x.shape[0])
        if xc.square().sum() < 1e-10:
            raise ValueError('Context cameras have no baseline; cannot align held-out cameras')
        if torch.linalg.matrix_rank(covariance, atol=1e-7) < 2:
            # Two context centers cannot determine rotation about their baseline.
            # Camera orientations resolve that ambiguity without using target poses.
            orientation = (target[:, :3, :3] @ source[:, :3, :3].transpose(-1, -2)).mean(0)
            u, _, vh = torch.linalg.svd(orientation)
            correction = torch.eye(3, device=x.device)
            correction[-1, -1] = torch.sign(torch.det(u @ vh))
            rotation = u @ correction @ vh
            rotated = xc @ rotation.T
            scale = (rotated * yc).sum() / xc.square().sum()
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError('Invalid context camera alignment scale')
            translation = my - scale * (rotation @ mx)
            aligned = query.clone()
            aligned[:, :3, :3] = rotation @ query[:, :3, :3]
            aligned[:, :3, 3] = scale * (query[:, :3, 3] @ rotation.T) + translation
            outputs.append(aligned)
            continue
        u, singular, vh = torch.linalg.svd(covariance)
        correction = torch.eye(3, device=x.device)
        correction[-1, -1] = torch.sign(torch.det(u @ vh))
        rotation = u @ correction @ vh
        scale = (singular * correction.diag()).sum() / xc.square().sum(1).mean().clamp_min(1e-8)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid context camera alignment scale')
        translation = my - scale * (rotation @ mx)
        aligned = query.clone()
        aligned[:, :3, :3] = rotation @ query[:, :3, :3]
        aligned[:, :3, 3] = scale * torch.einsum("ij,nj->ni", rotation, query[:, :3, 3]) + translation
        outputs.append(aligned)
    return torch.stack(outputs).to(gt_query.dtype)

def psnr(pred, target):
    mse = (pred.float() - target.float()).square().mean(dim=(-3, -2, -1))
    return (-10 * torch.log10(mse.clamp_min(1e-10))).mean()

def ssim(pred, target):
    """11x11 Gaussian-window SSIM, averaged across images and channels."""
    pred, target = pred.float().flatten(0, 1), target.float().flatten(0, 1)
    coords = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    kernel = torch.exp(-(coords.square()) / (2 * 1.5 ** 2))
    kernel = (kernel[:, None] * kernel[None, :])
    kernel = (kernel / kernel.sum()).expand(3, 1, 11, 11)
    mu_x = F.conv2d(pred, kernel, padding=5, groups=3)
    mu_y = F.conv2d(target, kernel, padding=5, groups=3)
    var_x = F.conv2d(pred * pred, kernel, padding=5, groups=3) - mu_x.square()
    var_y = F.conv2d(target * target, kernel, padding=5, groups=3) - mu_y.square()
    cov = F.conv2d(pred * target, kernel, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = .01 ** 2, .03 ** 2
    return (((2 * mu_x * mu_y + c1) * (2 * cov + c2)) /
            ((mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2))).mean()

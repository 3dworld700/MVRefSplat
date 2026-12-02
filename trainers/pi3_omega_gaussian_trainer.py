"""Isolated Accelerate trainer; existing referring trainers are untouched."""
import json
import logging
import time
from pathlib import Path
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image
from datasets.pi3_nvs_loader import build_loader
from mvggt.models.gaussian_renderer import GaussianRenderer
from mvggt.models.pi3_gaussian_nvs import align_gt_poses_to_prediction, psnr, ssim

log = logging.getLogger(__name__)


def split_batch(views, device):
    context, target = [], []
    for view in views:
        roles = view['nvs_role']
        if len(set(roles)) != 1 or roles[0] not in ('context', 'target'):
            raise ValueError('NVS roles must agree within each batch')
        (context if roles[0] == 'context' else target).append(view)
    if not context or not target:
        raise ValueError('Require disjoint context and held-out views')

    def stack(group, key):
        return torch.stack([v[key] for v in group], 1).to(device, non_blocking=True).float()

    return {name: {key: stack(group, key) for key in ('img', 'camera_pose', 'camera_intrinsics')}
            for name, group in (('context', context), ('target', target))}


def reconstruct(model, renderer, batch, validation=False):
    """Target RGB never enters model; train on context, evaluate held-out RGB."""
    context = batch['context']
    output = model(context['img'])
    supervised = batch['target'] if validation else context
    poses = (align_gt_poses_to_prediction(context['camera_pose'], output['camera_poses'],
                                         supervised['camera_pose']) if validation else output['camera_poses'])
    output['rendered'] = renderer(output['gaussians'], poses,
                                  supervised['camera_intrinsics'], supervised['img'].shape[-2:])
    if not validation:
        output['consistency_depth'] = output['local_points'][..., 2].detach()
        output['consistency_mask'] = torch.isfinite(output['consistency_depth']) & (output['consistency_depth'] > 0)
    return output, supervised['img']


class Pi3OmegaGaussianTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.train.get('require_warm_start', False) and not cfg.model.ckpt:
            raise ValueError('This warm-start experiment requires model.ckpt with trained Pi3+GS weights')
        if cfg.train.eval_only and not cfg.model.ckpt:
            raise ValueError('eval_only requires model.ckpt with a trained Pi3+GS checkpoint')
        self.accelerator = Accelerator(mixed_precision=cfg.train.dtype)
        set_seed(cfg.train.seed)
        self.root = Path(cfg.output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.accelerator.is_main_process:
            OmegaConf.save(cfg, self.root / 'config.yaml', resolve=True)
        rank, world = self.accelerator.process_index, self.accelerator.num_processes
        self.test_loader = build_loader(cfg, False, rank, world)
        self.train_loader = None if cfg.train.eval_only else build_loader(cfg, True, rank, world)
        if self.train_loader is not None and self.accelerator.is_main_process:
            dataset = self.train_loader.dataset
            names = getattr(dataset, 'names', [type(d).__name__ for d in dataset.datasets])
            for name, child in zip(names, dataset.datasets):
                scenes = len(child.entries) if hasattr(child, 'entries') else len(child.sequences) if hasattr(child, 'sequences') else 'unknown'
                log.info('Training dataset %s: scenes=%s samples_per_scene=%s samples=%d',
                         name, scenes, getattr(child, 'samples_per_scene', 'unknown'), len(child))
            log.info('Training mixed dataset: global samples=%d; ranks=%d; full traversal per epoch', len(dataset), world)
            log.info('Weight initialization=%s; optimizer and LR schedule start fresh', cfg.model.ckpt)
        model = instantiate(cfg.model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.train.lr, betas=(.9, .95), weight_decay=.05)
        self.model, self.optimizer = self.accelerator.prepare(model, self.optimizer)
        self.renderer = GaussianRenderer(**cfg.renderer).to(self.accelerator.device)
        self.loss = instantiate(cfg.loss)
        import lpips
        self.perceptual = lpips.LPIPS(net='vgg').eval().requires_grad_(False).to(self.accelerator.device)
        self.step, self.best = 0, -float('inf')
        self.scheduler = None
        if self.train_loader is not None:
            lengths = []
            for epoch in range(cfg.train.epochs):
                self.train_loader.batch_sampler.set_epoch(epoch)
                lengths.append(len(self.train_loader))
            total = sum(lengths)
            if cfg.train.max_steps > 0:
                total = min(total, cfg.train.max_steps)
            if total < 4:
                raise ValueError('Training requires at least four optimizer steps')
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=cfg.train.lr, total_steps=total,
                pct_start=max(.0333333, 2 / total), cycle_momentum=False,
                div_factor=25, final_div_factor=100)
            self.epoch_lengths = lengths
            self.total_steps = total
            if self.accelerator.is_main_process:
                log.info('Training plan: epochs=%d batches_per_rank_by_epoch=%s total_optimizer_steps=%d max_steps=%d',
                         cfg.train.epochs, lengths, total, cfg.train.max_steps)

    def save(self, name):
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            path = self.root / 'ckpts' / name
            path.mkdir(parents=True, exist_ok=True)
            torch.save(self.accelerator.unwrap_model(self.model).state_dict(), path / 'pytorch_model.bin')
            torch.save(dict(step=self.step, optimizer=self.optimizer.state_dict(),
                            scheduler=self.scheduler.state_dict() if self.scheduler else None,
                            best_psnr=self.best), path / 'training_state.pt')

    @torch.no_grad()
    def validate(self):
        # Unwrapped model avoids DDP collectives for uneven final validation shards.
        model = self.accelerator.unwrap_model(self.model).eval()
        self.test_loader.dataset.set_epoch(0, self.cfg.train.seed)
        totals = torch.zeros(4, device=self.accelerator.device, dtype=torch.float64)
        exported = 0
        for index, (views, _) in enumerate(self.test_loader):
            if self.cfg.test.iters_per_test > 0 and index >= self.cfg.test.iters_per_test:
                break
            batch = split_batch(views, self.accelerator.device)
            with self.accelerator.autocast():
                prediction, target = reconstruct(model, self.renderer, batch, validation=True)
            rgb = prediction['rendered']['rgb'].float()
            if not torch.isfinite(rgb).all():
                raise FloatingPointError('Nonfinite validation render')
            rgb = rgb.clamp(0, 1)
            distance = self.perceptual(rgb.flatten(0, 1) * 2 - 1, target.flatten(0, 1) * 2 - 1).mean()
            n = len(target)
            totals += torch.stack((psnr(rgb, target) * n, ssim(rgb, target) * n,
                                   distance * n, target.new_tensor(n))).double()
            if self.accelerator.is_main_process and exported < self.cfg.test.export_samples:
                folder = self.root / 'visualizations' / f'step_{self.step}'
                folder.mkdir(parents=True, exist_ok=True)
                pair = torch.cat((target[0, 0], rgb[0, 0]), -1).permute(1, 2, 0)
                Image.fromarray((pair.cpu().numpy() * 255).round().astype('uint8')).save(folder / f'{exported}.png')
                exported += 1
        totals = self.accelerator.reduce(totals, reduction='sum')
        if totals[3] == 0:
            raise ValueError('No validation samples')
        metrics = dict(zip(('nvs_psnr', 'nvs_ssim', 'nvs_lpips'), (totals[:3] / totals[3]).tolist()))
        metrics.update(samples=int(totals[3]), step=self.step)
        if self.accelerator.is_main_process:
            log.info('Held-out validation: %s', metrics)
            with (self.root / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
        if metrics['nvs_psnr'] > self.best:
            self.best = metrics['nvs_psnr']
            if not self.cfg.train.eval_only:
                self.save('best_model')
        return metrics

    def train(self):
        if self.cfg.train.eval_only:
            return self.validate()
        for epoch in range(self.cfg.train.epochs):
            self.train_loader.dataset.set_epoch(epoch, self.cfg.train.seed)
            self.train_loader.batch_sampler.set_epoch(epoch)
            self.model.train()
            epoch_steps = self.epoch_lengths[epoch]
            started = time.perf_counter()
            if self.accelerator.is_main_process:
                log.info('Starting epoch %d/%d: samples=%d global, batches=%d per rank',
                         epoch + 1, self.cfg.train.epochs, len(self.train_loader.dataset), epoch_steps)
            for batch_index, (views, _) in enumerate(self.train_loader):
                self.optimizer.zero_grad(set_to_none=True)
                batch = split_batch(views, self.accelerator.device)
                with self.accelerator.autocast():
                    prediction, target = reconstruct(self.model, self.renderer, batch)
                    loss, stats = self.loss(prediction, target, perceptual=self.perceptual)
                finite = torch.isfinite(loss).to(torch.int32)
                if self.accelerator.reduce(finite, reduction='sum').item() != self.accelerator.num_processes:
                    raise FloatingPointError('Nonfinite reconstruction loss; stopped before optimizer update')
                self.accelerator.backward(loss)
                norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.cfg.train.clip_grad)
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite Gaussian gradients')
                self.optimizer.step()
                self.scheduler.step()
                self.step += 1
                if self.step % self.cfg.train.print_freq == 0 and self.accelerator.is_main_process:
                    elapsed = time.perf_counter() - started
                    log.info('epoch=%d/%d batch=%d/%d step=%d/%d eta_epoch_hours=%.2f loss=%.6f grad=%.4f lr=%.7g components=%s',
                             epoch + 1, self.cfg.train.epochs, batch_index + 1, epoch_steps,
                             self.step, self.total_steps, elapsed / (batch_index + 1) * (epoch_steps - batch_index - 1) / 3600,
                             loss.item(), norm.item(), self.scheduler.get_last_lr()[0],
                             {k: float(v) for k, v in stats.items()})
                if self.step % self.cfg.train.save_freq == 0:
                    self.save(f'step_{self.step}')
                if self.cfg.train.max_steps > 0 and self.step >= self.cfg.train.max_steps:
                    break
            self.validate()
            self.save('last_model')
            if self.cfg.train.max_steps > 0 and self.step >= self.cfg.train.max_steps:
                break

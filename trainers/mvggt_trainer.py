from trainers.base_trainer_accelerate import BaseTrainer
from easydict import EasyDict
import torch
from datasets.base.base_dataset import sample_resolutions
import hydra

from mvggt.models.loss import MVGGTLoss

class MVGGTTrainer(BaseTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.train_loss = hydra.utils.instantiate(cfg.loss.train_loss)
        self.test_loss = hydra.utils.instantiate(cfg.loss.test_loss)

    def build_optimizer(self, cfg_optimizer, model):
        def param_group_fn(model_):
            encoder_params = [param for param in model_.encoder.named_parameters()]
            other_params = [
                (name, param) for name, param in model_.named_parameters()
                if not name.startswith("encoder.") and not '.encoder.' in name
            ]

            print(f'Number of trainable encoder parameters:', sum(p.numel() for _, p in encoder_params if p.requires_grad))
            print(f'Length of trainable others:', sum(p.numel() for _, p in other_params if p.requires_grad))

            def handle_weight_decay(params, weight_decay, lr):
                decay = []
                no_decay = []
                for name, param in params:
                    if not param.requires_grad:
                        continue

                    if param.ndim <= 1 or name.endswith(".bias"):
                        no_decay.append(param)
                    else:
                        decay.append(param)

                return [
                    {"params": no_decay, "weight_decay": 0.0, 'lr': lr},
                    {"params": decay, "weight_decay": weight_decay, 'lr': lr},
                ]

            res = []
            res.extend(handle_weight_decay(encoder_params, cfg_optimizer.weight_decay, cfg_optimizer.encoder_lr))
            res.extend(handle_weight_decay(other_params, cfg_optimizer.weight_decay, cfg_optimizer.lr))

            return res
        
        return super().build_optimizer(cfg_optimizer, model, param_group_fn=param_group_fn)

    def before_epoch(self, epoch):
        self._vis_epoch = epoch
        self._vis_count = 0
        self._vis_scene_counts = {}
        if hasattr(self.train_loader, 'dataset') and hasattr(self.train_loader.dataset, 'set_epoch'):
            self.train_loader.dataset.set_epoch(epoch, base_seed=self.cfg.train.base_seed)
        if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(epoch, base_seed=self.cfg.train.base_seed)
        if hasattr(self.train_loader, 'batch_sampler') and hasattr(self.train_loader.batch_sampler, 'batch_sampler') and hasattr(self.train_loader.batch_sampler.batch_sampler, 'sampler') and hasattr(self.train_loader.batch_sampler.batch_sampler.sampler, 'set_epoch'):       # handle acclerate warpped dataloader (more gpu)
            self.train_loader.batch_sampler.batch_sampler.sampler.set_epoch(epoch, base_seed=self.cfg.train.base_seed)
        if hasattr(self.train_loader, 'batch_sampler') and hasattr(self.train_loader.batch_sampler, 'set_epoch'):       # handle acclerate warpped dataloader (more gpu)
            self.train_loader.batch_sampler.set_epoch(epoch, base_seed=self.cfg.train.base_seed)
        

        if hasattr(self.test_loader, 'dataset') and hasattr(self.test_loader.dataset, 'set_epoch'):
            self.test_loader.dataset.set_epoch(0, base_seed=self.cfg.train.base_seed)
        if hasattr(self.test_loader, 'batch_sampler') and hasattr(self.test_loader.batch_sampler, 'batch_sampler') and hasattr(self.test_loader.batch_sampler.batch_sampler, 'sampler') and hasattr(self.test_loader.batch_sampler.batch_sampler.sampler, 'set_epoch'):       # handle acclerate warpped dataloader (more gpu)
            self.test_loader.batch_sampler.batch_sampler.sampler.set_epoch(epoch, base_seed=self.cfg.train.base_seed)
        if hasattr(self.test_loader, 'batch_sampler') and hasattr(self.train_loader.batch_sampler, 'set_epoch'):       # handle acclerate warpped dataloader (more gpu)
            self.test_loader.batch_sampler.set_epoch(epoch, base_seed=self.cfg.train.base_seed)

        if 'random_reslution' in self.cfg.train and self.cfg.train.random_reslution and self.cfg.train.num_resolution > 0:
            seed = epoch + self.cfg.train.base_seed
            resolutions = sample_resolutions(aspect_ratio_range=self.cfg.train.aspect_ratio_range, pixel_count_range=self.cfg.train.pixel_count_range, patch_size=self.cfg.train.patch_size, num_resolutions=self.cfg.train.num_resolution, seed=seed)
            print('[MVGGT Trainer] Sampled new resolutions:', resolutions)
            datasets = []
            recursive_get_dataset(self.train_loader.dataset, datasets)
            for dataset in datasets:
                dataset._set_resolutions(resolutions)
            
    def forward_batch(self, batch, mode='train'):
        # Unpack the batch
        batched_views, batched_text = batch

        # Prepare image and text inputs
        imgs = torch.stack([view['img'] for view in batched_views], dim=1)
        input_ids = batched_text['input_ids']
        attention_mask = batched_text['attention_mask']

        diagnostic_cfg = self.cfg.get('diagnostics', {})
        if mode == 'train' and diagnostic_cfg.get('enabled', False) and self.accelerator.is_main_process:
            if not hasattr(self, '_referring_diagnostics'):
                from utils.referring_diagnostics import ReferringDiagnostics
                self._referring_diagnostics = ReferringDiagnostics(
                    self.accelerator.unwrap_model(self.model), self.cfg.log.output_dir,
                    interval=int(diagnostic_cfg.get('interval', 100)),
                    max_steps=int(diagnostic_cfg.get('max_steps', 4)),
                    max_words=int(diagnostic_cfg.get('max_words', 12)))
            self._referring_diagnostics.begin(getattr(self, 'global_step', 0), imgs, batched_views, batched_text)

        # Forward pass through the model
        neighbor_images = batched_text.get('neighbor_images')
        model_imgs = imgs
        if neighbor_images is not None:
            if mode == 'train' or imgs.shape[0] != 1:
                raise ValueError('ScanNet neighbor context requires evaluation with batch_size=1')
            if neighbor_images.ndim != 5 or neighbor_images.shape[0] != 1 or neighbor_images.shape[2:] != imgs.shape[2:]:
                raise ValueError('Neighbor RGB tensor shape does not match evaluated images')
            model_imgs = torch.cat((imgs, neighbor_images), dim=1)
        if mode != 'train' and not getattr(self, '_eval_view_count_logged', False):
            print(f'[Eval views] evaluated={imgs.shape[1]}; total RGB inputs={model_imgs.shape[1]}; '
                  f'batch_size={imgs.shape[0]}', flush=True)
            self._eval_view_count_logged = True
        pred = self.model(model_imgs, input_ids=input_ids, attention_mask=attention_mask)
        if neighbor_images is not None:
            from utils.scannet_neighbor_context import original_view_predictions
            pred = original_view_predictions(pred, imgs.shape[0], imgs.shape[1], model_imgs.shape[1])
            if self.accelerator.is_main_process:
                import json
                from pathlib import Path
                folder = Path(self.cfg.log.output_dir)
                folder.mkdir(parents=True, exist_ok=True)
                record = dict(scene=str(batched_text['scene_id'][0]),
                              object_id=str(batched_text['object_id'][0]),
                              ann_id=str(batched_text.get('ann_id', [''])[0]),
                              original_views=imgs.shape[1], total_input_views=model_imgs.shape[1],
                              frames=json.loads(batched_text['context_frame_ids'][0]))
                with (folder / 'neighbor_context.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record) + '\n')
        gs_diagnostic_cfg = self.cfg.get('gs_mask_diagnostics', {})
        if mode != 'train' and gs_diagnostic_cfg.get('enabled', False):
            if not self.cfg.train.eval_only or self.accelerator.num_processes != 1:
                raise ValueError('GS sample ranking currently requires single-process eval_only')
            if not hasattr(self, '_gs_mask_diagnostics'):
                from utils.gs_mask_diagnostics import GSMaskDiagnostics
                self._gs_mask_diagnostics = GSMaskDiagnostics(self.cfg.log.output_dir,
                    top_k=int(gs_diagnostic_cfg.get('top_k', 20)),
                    min_drop=float(gs_diagnostic_cfg.get('min_drop', 0.)))
            self._gs_mask_diagnostics.observe(pred, imgs, batched_views, batched_text)
        if mode == 'train' and hasattr(self, '_referring_diagnostics'):
            self._referring_diagnostics.observe_predictions(pred)
        if mode != 'train' and self.accelerator.is_main_process:
            limit = int(self.cfg.test.get('export_samples', 0))
            count = getattr(self, '_vis_count', 0)
            if count < limit and 'referring_mask_pred' in pred:
                from utils.referring_visualization import export_referring_images
                model = self.accelerator.unwrap_model(self.model)
                if not hasattr(self, '_vis_scene_counts'):
                    self._vis_scene_counts = {}
                count += export_referring_images(
                    pred, imgs, batched_views, batched_text, model,
                    self.cfg.log.output_dir, getattr(self, '_vis_epoch', 0), count, limit - count,
                    scene_counts=self._vis_scene_counts,
                    max_per_scene=int(self.cfg.test.get('export_max_per_scene', 0)),
                    require_visible=bool(self.cfg.test.get('export_require_visible', False)))
                self._vis_count = count
        
        
        return [pred, batch]

    def record_referring_diagnostics(self):
        diagnostics = getattr(self, '_referring_diagnostics', None)
        if diagnostics is not None:
            scaler = getattr(self.accelerator, 'scaler', None)
            diagnostics.write(scale=float(scaler.get_scale()) if scaler is not None else 1.)
    
    def calculate_loss(self, output, batch, mode='train', current_epoch=None, total_epochs=None):
        output, batch = output
        batched_views, batched_text = batch

        if mode == 'train':
            loss, details = self.train_loss(output, batched_views)
            #loss, details = self.train_loss(output, batched_views, current_epoch=current_epoch, total_epochs=total_epochs)
        else:
            loss, details = self.test_loss(output, batched_views)

        return EasyDict(
            loss=loss,
            **details
        )


def recursive_get_dataset(dataset, res=[]):
    if hasattr(dataset, 'datasets'):
        for ds in dataset.datasets:
            recursive_get_dataset(ds, res)
    else:
        if hasattr(dataset, 'dataset'):
            res.append(dataset.dataset)
    return res

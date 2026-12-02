"""Full direct-mask tables using the existing trainer's exact grouping rules."""
from accelerate.utils import gather_object
import numpy as np


class DirectAccuracyMetrics:
    def __init__(self):
        self.values = {}
        self.enabled = False

    def observe(self, trainer, metrics, batch):
        if 'direct_refer_iou_per_view' not in metrics:
            return
        self.enabled = True
        direct = {key.removeprefix('direct_'): value for key, value in metrics.items()
                  if key.startswith('direct_')}
        stats = trainer._collect_uniqueness_stats(direct, batch)
        if trainer.pixel_data:
            stats.update(trainer._collect_difficulty_stats(direct, batch))
        for key, value in stats.items():
            if isinstance(value, list):
                self.values.setdefault(key, []).extend(float(x) for x in value)

    def finish(self, trainer):
        # Object gathering supports unequal category lengths and empty groups.
        gathered = gather_object([dict(enabled=self.enabled, values=self.values)])
        if not any(row['enabled'] for row in gathered):
            return {}
        if not trainer.accelerator.is_main_process:
            return {}
        merged = {}
        for row in gathered:
            for key, values in row['values'].items():
                merged.setdefault(key, []).extend(values)
        log = trainer.log_info
        result = {}

        def category(prefix, label, indent=''):
            global_values = merged.get(prefix + '_global_ious', [])
            all_values = merged.get(prefix + '_sample_avg_view_ious', [])
            visible = merged.get(prefix + '_sample_avg_visible_ious', [])
            invisible = merged.get(prefix + '_sample_avg_invisible_ious', [])
            values = trainer._calculate_metrics_for_category(*[np.asarray(x, dtype=np.float32)
                for x in (global_values, all_values, visible, invisible)])
            log(f'{indent}{"- " if indent else ""}{label} ({len(global_values)} samples):')
            for name, suffix in [('Per-View IoU (all)', 'per_view_all'),
                                 ('Per-View IoU (Visible)', 'per_view_visible'),
                                 ('Per-View IoU (Invisible)', 'per_view_invisible'),
                                 ('Global IoU based', 'global')]:
                mean_key = 'iou_global_mean' if suffix == 'global' else 'iou_' + suffix + '_mean'
                log(f"{indent}  - {name + ':':<27} Acc@0.25: {values['acc25_' + ('global' if suffix == 'global' else suffix)]:.4f}, "
                    f"Acc@0.50: {values['acc50_' + ('global' if suffix == 'global' else suffix)]:.4f}, Mean IoU: {values[mean_key]:.4f}")
            for key, value in values.items():
                result[f'direct_accuracy/{label.lower()}/{key}'] = value
            result[f'direct_accuracy/{label.lower()}/samples'] = len(global_values)

        log('--- Accuracy Metrics [Direct 2D] ---')
        category('all', 'Overall')
        log('--- Pixel-based Difficulty Metrics [Direct 2D] ---')
        category('hard', 'Hard', '  ')
        category('easy', 'Easy', '  ')
        if trainer.lookup and trainer.cfg.train_dataset.ScanNet.get('dataset_source', 'scanrefer') == 'scanrefer':
            category('unique', 'Unique')
            category('multiple', 'Multiple')
        return result

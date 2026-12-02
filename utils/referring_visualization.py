"""Export bounded validation samples for original MVGGT and GS referring."""
import json
import textwrap
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont


@torch.no_grad()
def export_referring_images(pred, images, views, text, model, output_dir, epoch, offset, limit,
                            scene_counts=None, max_per_scene=0, require_visible=False):
    root = Path(output_dir) / 'visualizations' / f'epoch_{epoch:03d}'
    root.mkdir(parents=True, exist_ok=True)
    batch, nviews, _, height, width = images.shape
    if max_per_scene < 0:
        raise ValueError('max_per_scene must be nonnegative')
    if max_per_scene and 'scene_id' not in text:
        raise ValueError('scene_id is required for scene-balanced export')
    if scene_counts is None:
        scene_counts = {}
    selected = []
    pending = dict(scene_counts)
    for item in range(batch):
        if len(selected) >= limit:
            break
        scene = str(text['scene_id'][item]) if 'scene_id' in text else ''
        if max_per_scene and pending.get(scene, 0) >= max_per_scene:
            continue
        if require_visible and not any(bool(v['referring_mask'][item].any()) for v in views):
            continue
        selected.append(item)
        pending[scene] = pending.get(scene, 0) + 1
    count = len(selected)
    if not count:
        return 0
    is_gs = 'rendered_alpha' in pred
    if is_gs:
        size = pred.get('render_image_size')
        if size is None:
            patch = model.reconstruction.backbone.aggregator.patch_size
            size = (height + (-height) % patch, width + (-width) % patch)
        # Render original SH colors with the mask-rendering cameras.
        with torch.autocast(images.device.type, enabled=False):
            rgb = model.renderer(pred['gaussians'], pred['camera_poses'],
                                 pred['camera_intrinsics'], size)['rgb'][..., :height, :width]
        direct = pred['direct_referring_mask_pred'].float().sigmoid()
        rendered = pred['referring_mask_probability'].float()
        labels = ['Input', 'GS RGB', 'GT', 'Direct probability', 'GS probability', 'GS mask > 0.5']
    else:
        rendered = pred['referring_mask_pred'].float().sigmoid()
        labels = ['Input', 'GT', 'Probability', 'Mask > 0.5', 'Prediction overlay']

    def pil(tensor):
        data = tensor.detach().float().cpu().clamp(0, 1)
        if data.ndim == 2:
            data = data[None].expand(3, -1, -1)
        return Image.fromarray((data.permute(1, 2, 0).numpy() * 255).round().astype('uint8'))

    for export_index, item in enumerate(selected):
        folder = root / f'sample_{offset + export_index:04d}'
        folder.mkdir(exist_ok=True)
        # Token IDs let a sample be identified even if the loader omits raw text.
        metadata = {'input_ids': text['input_ids'][item].detach().cpu().tolist()}
        for key in ('description', 'scene_id', 'object_id', 'ann_id', 'context_frame_ids'):
            if key in text:
                value = text[key][item]
                metadata[key] = value.detach().cpu().tolist() if torch.is_tensor(value) else str(value)
        metadata['views'] = []
        for view in range(nviews):
            source = images[item, view].float().clamp(0, 1)
            foreground = (rendered[item, view] > .5).float()[None]
            green = source.new_tensor([0., 1., 0.])[:, None, None]
            overlay = source * (1 - .45 * foreground) + green * (.45 * foreground)
            gt = views[view]['referring_mask'][item]
            panels = ([source, rgb[item, view], gt, direct[item, view], rendered[item, view], overlay]
                      if is_gs else [source, gt, rendered[item, view], foreground[0], overlay])
            canvas = Image.new('RGB', (width * len(panels), height + 24), 'white')
            draw = ImageDraw.Draw(canvas)
            for index, (label, panel) in enumerate(zip(labels, panels)):
                canvas.paste(pil(panel), (index * width, 24))
                draw.text((index * width + 4, 5), label, fill='black')
            canvas.save(folder / f'view_{view:02d}_comparison.png')
            prefix = 'gs_' if is_gs else ''
            pil(rendered[item, view]).convert('L').save(folder / f'view_{view:02d}_{prefix}probability.png')
            pil(foreground[0]).convert('L').save(folder / f'view_{view:02d}_{prefix}mask.png')
            if is_gs:
                # Same input camera/grid for GT, Direct and GS-rendered masks.
                gt_binary = gt > 0
                direct_binary = direct[item, view] > .5
                gs_binary = rendered[item, view] > .5
                def score(mask):
                    if not gt_binary.any():
                        return None  # preserve empty-GT status, do not fabricate IoU
                    return float((mask & gt_binary).sum() / (mask | gt_binary).sum())
                di, gi = score(direct_binary), score(gs_binary)
                row = dict(view_index=view, empty_gt=not bool(gt_binary.any()),
                           direct_iou=di, rendered_iou=gi)
                if 'instance' in views[view]:
                    value = views[view]['instance'][item]
                    row['frame_id'] = str(value.item() if torch.is_tensor(value) else value)
                metadata['views'].append(row)
                for name, tensor in [('rgb', source), ('gt', gt_binary.float()),
                                     ('direct_mask', direct_binary.float()), ('gs_mask', gs_binary.float())]:
                    panel = pil(tensor)
                    if name != 'rgb':
                        panel = panel.convert('L')
                    panel.save(folder / f'view_{view:02d}_{name}.png')
                query = str(metadata.get('description', 'Query token IDs are in metadata.json'))
                font = ImageFont.load_default()
                for path in ('DejaVuSans.ttf', 'C:/Windows/Fonts/arial.ttf'):
                    try:
                        font = ImageFont.truetype(path, 18)
                        break
                    except OSError:
                        pass
                lines = textwrap.wrap('Query: ' + query, width=max(20, width*4//10))
                head = 30 + 24*len(lines)
                names = ['RGB', 'GT', 'Direct', 'GS-rendered']
                for style in ('binary', 'overlay'):
                    masks = [gt_binary, direct_binary, gs_binary]
                    panels = [source]
                    for mask in masks:
                        if style == 'binary':
                            panels.append(mask.float())
                        else:
                            # Apply the same color/opacity to all three masks.
                            a = mask.float()[None] * .5
                            panels.append(source * (1-a) + green * a)
                    board = Image.new('RGB', (width*4, height+head+28), 'white')
                    draw = ImageDraw.Draw(board)
                    for k, line in enumerate(lines):
                        draw.text((4, k*24), line, font=font, fill='black')
                    for col, (name, panel) in enumerate(zip(names, panels)):
                        draw.text((col*width+4, head-25), name, font=font, fill='black')
                        board.paste(pil(panel), (col*width, head))
                    for col, value in ((2, di), (3, gi)):
                        label = 'Empty GT' if value is None else f'IoU: {100*value:.1f}%'
                        draw.text((col*width+4, head+height+3), label, font=font, fill='black')
                    board.save(folder / f'view_{view:02d}_direct_gs_{style}.png')
        with (folder / 'metadata.json').open('w', encoding='utf-8') as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
        scene = str(text['scene_id'][item]) if 'scene_id' in text else ''
        scene_counts[scene] = scene_counts.get(scene, 0) + 1
    return count

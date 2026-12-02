"""Export a fixed Omega probability-GS scene and render reproducible demo videos."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/vggt-omega'))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def camera_path(poses, intrinsics, frames, path_start=0., path_end=1.):
    """Piecewise linear translation/K and SLERP rotation; no extrapolation."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    if len(poses) < 2 or frames < 2:
        raise ValueError('Need at least two input cameras and two output frames')
    if not 0 <= path_start < path_end <= 1:
        raise ValueError('Require 0 <= path_start < path_end <= 1')
    times = np.arange(len(poses), dtype=float)
    samples = np.linspace(path_start * (len(poses)-1), path_end * (len(poses)-1), frames)
    output = np.tile(np.eye(4), (frames, 1, 1))
    output[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(samples).as_matrix()
    for axis in range(3):
        output[:, axis, 3] = np.interp(samples, times, poses[:, axis, 3])
    ks = np.empty((frames, 3, 3))
    for i in range(3):
        for j in range(3):
            ks[:, i, j] = np.interp(samples, times, intrinsics[:, i, j])
    return output.astype('float32'), ks.astype('float32')


def whiten_dark_pixels(rgb, threshold):
    """Optional presentation-only recoloring, not geometry repair or scoring."""
    if not 0 <= threshold <= 1:
        raise ValueError('Dark-pixel whitening threshold must be in [0,1]')
    dark = rgb.amax(dim=-1) < threshold
    return rgb.masked_fill(dark[..., None], 1.), dark


def whiten_dark_gaussians(gaussians, threshold):
    """Recolor dark DC appearance for preview; retain geometry and semantics."""
    if not 0 <= threshold <= 1:
        raise ValueError('Gaussian whitening threshold must be in [0,1]')
    colors = gaussians['colors']
    sh = gaussians.get('sh_degree') is not None
    if sh and (colors.ndim != 4 or colors.shape[-1] != 3):
        raise ValueError('Expected SH colors [batch, gaussian, coefficient, RGB]')
    base_rgb = (.5 + .28209479177387814 * colors[..., 0, :].float()
                if sh else colors.float())
    dark = base_rgb.clamp(0, 1).amax(-1) < threshold
    if 'valid' in gaussians:
        dark = dark & gaussians['valid'].bool()
    edited = colors.clone()
    if sh:
        # Constant white under the renderer's SH convention: RGB = C0*DC + .5.
        edited[dark] = 0
        dc = edited[..., 0, :]
        dc[dark] = .5 / .28209479177387814
    else:
        edited[dark] = 1
    result = {**gaussians, 'colors': edited}
    stats = dict(type='dark_gaussians_to_white', threshold=threshold,
                 recolored_gaussians=int(dark.sum()), selection='max DC RGB below threshold',
                 purpose='appearance-edited visualization; not unmodified reconstruction')
    return result, stats


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def render_output(path, overwrite=False):
    """Replace only recognized render artifacts; preserve unrelated files."""
    output = Path(path)
    if not overwrite:
        return new_output(output)
    output.mkdir(parents=True, exist_ok=True)
    # Validate all targets before deleting anything; never follow directory links.
    targets = []
    for name in ('rgb', 'highlight', 'comparison'):
        folder = output / (name + '_frames')
        if folder.is_symlink():
            raise ValueError(f'Refusing linked frame directory: {folder}')
        if folder.exists():
            if not folder.is_dir():
                raise NotADirectoryError(folder)
            for frame in folder.iterdir():
                if re.fullmatch(r'\d{6,}\.png', frame.name):
                    if frame.is_symlink() or not frame.is_file():
                        raise ValueError(f'Unexpected frame path: {frame}')
                    targets.append(frame)
        targets.append(output / (name + '.mp4'))
    targets += [output / 'camera_path.npz', output / 'render_settings.json']
    for target in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f'Unexpected output artifact: {target}')
    for target in targets:
        if target.exists():
            target.unlink()
    return output


def reflerf_records(scene, test_ids=None):
    defaults = {'ramen': (6, 24, 60, 65, 81, 119, 128),
                'figurines': (83, 97, 146, 179), 'teatime': (2, 25, 43, 107, 129, 140),
                'waldo': (19, 35, 67, 105, 162), 'waldo_kitchen': (19, 35, 67, 105, 162)}
    scene = Path(scene)
    ids = test_ids or defaults.get(scene.name.lower())
    if not ids:
        raise ValueError('Unknown scene name; supply --test-ids explicitly')
    images = reflerf_images(scene)
    records = []
    for idx in ids:
        if idx not in images:
            raise FileNotFoundError(f'Missing annotation image frame {idx}')
        candidates = [scene / folder / (stem + '.json')
                      for folder in ('json/test_json', 'test_json', 'json/train_json', 'train_json')
                      for stem in dict.fromkeys((images[idx].stem, f'frame_{idx:05d}'))]
        annotation = next((p for p in candidates if p.is_file()), None)
        if annotation is None:
            raise FileNotFoundError(f'No referring annotation for frame {idx}: {candidates}')
        data = json.loads(annotation.read_text(encoding='utf-8'))
        for oi, obj in enumerate(data['object']):
            sentences = obj['sentence']
            if isinstance(sentences, str):
                sentences = [sentences]
            for qi, sentence in enumerate(sentences):
                if not isinstance(sentence, str) or not sentence.strip():
                    raise ValueError(f'Invalid sentence in {annotation}')
                records.append(dict(id=f'{idx:05d}_o{oi:03d}_q{qi:03d}', frame_id=idx,
                                    text=sentence, annotation=str(annotation)))
    if not records:
        raise ValueError('No referring expressions found')
    return images, records


def reflerf_images(scene):
    images = {}
    for path in sorted((Path(scene) / 'images').iterdir()):
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            match = re.search(r'(\d+)$', path.stem)
            if match is None:
                raise ValueError(f'Cannot determine frame index: {path}')
            idx = int(match[1])
            if idx in images:
                raise ValueError(f'Duplicate frame index: {idx}')
            images[idx] = path
    return images


def load_demo_image(path, width, height, mode):
    if mode == 'reflerf':
        from datasets.reflerf_finetune import preprocess
        return preprocess(path, None, width, height)[0]
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert('RGB')
    if mode == 'resize':
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    else:
        scale = min(width / image.width, height / image.height)
        image = image.resize((max(1, round(image.width * scale)),
                              max(1, round(image.height * scale))), Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (width, height))
        canvas.paste(image, (0, 0))
        image = canvas
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.


def resolve_inputs(args):
    if not args.scene:
        if not args.images or not args.text or args.frame_ids or args.query_id:
            raise ValueError('Use --images with --text, or --scene with --frame-ids and a query')
        return
    if args.images or not args.frame_ids:
        raise ValueError('--scene requires explicit --frame-ids and cannot be combined with --images')
    if bool(args.text) == bool(args.query_id):
        raise ValueError('Supply exactly one of --text or --query-id')
    images = reflerf_images(args.scene)
    if len(set(args.frame_ids)) != len(args.frame_ids):
        raise ValueError('Input frame IDs must be distinct')
    missing = set(args.frame_ids) - images.keys()
    if missing:
        raise FileNotFoundError(f'Missing input frames: {sorted(missing)}')
    args.images = [str(images[idx]) for idx in args.frame_ids]
    if args.query_id:
        _, records = reflerf_records(args.scene, args.test_ids)
        record = next((r for r in records if r['id'] == args.query_id), None)
        if record is None:
            raise ValueError('Query not found; run list-queries to see available IDs')
        args.text = record['text']
        # Recorded for provenance only; GT masks are never passed into the model.
        args.query_annotation = record['annotation']
        args.query_frame_id = record['frame_id']


def export(args):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoTokenizer
    from mvggt.models.omg_rendered_referring import OMGRenderedReferringModel

    resolve_inputs(args)
    if args.width % 16 or args.height % 16:
        raise ValueError('Use width and height divisible by 16 (e.g. 512 x 336)')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA and a compatible gsplat build are required')
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable; use --precision fp32')
    paths = [Path(p).resolve() for p in args.images]
    if len(paths) < 2 or not all(p.is_file() for p in paths):
        raise ValueError('Supply at least two existing images, in camera traversal order')
    if not args.text.strip():
        raise ValueError('Text cannot be empty')
    if Path(args.output).exists() and not args.overwrite:
        raise FileExistsError('Use a fresh output directory or add --overwrite')
    if Path(args.output).exists() and not Path(args.output).is_dir():
        raise NotADirectoryError(args.output)
    batch = torch.stack([load_demo_image(p, args.width, args.height, args.preprocessing)
                         for p in paths])[None].to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True, use_fast=True)
    tokens = tokenizer(args.text, padding='max_length', truncation=True,
                       max_length=64, return_tensors='pt').to(args.device)
    model = OMGRenderedReferringModel(
        gs_checkpoint=args.gs_checkpoint, ckpt=args.checkpoint,
        referring_checkpoint=args.referring_checkpoint, text_model_name=args.text_model,
        semantic_mode='probability', decoder_type='omega', use_checkpoint=False,
        gaussian_hidden_dim=args.gaussian_hidden_dim, sh_degree=args.sh_degree,
        voxel_size=args.voxel_size, branch_start=args.branch_start,
        branch_inter_frame_mode=args.branch_inter_frame_mode,
        pwam_token_scope=args.pwam_token_scope, semantic_fusion=args.semantic_fusion,
        geometry_relative_tolerance=args.geometry_relative_tolerance,
        geometry_absolute_tolerance=args.geometry_absolute_tolerance,
        geometry_min_views=args.geometry_min_views,
        verify_referring_backbone=bool(args.referring_checkpoint)).to(args.device).eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16,
                                               enabled=args.precision == 'bf16'):
        result = model(batch, tokens['input_ids'], tokens['attention_mask'])
    gs = {k: v.detach().cpu() if torch.is_tensor(v) else v
          for k, v in result['gaussians'].items()}
    for key in ('means', 'rotations', 'scales', 'opacities', 'colors', 'referring_probability'):
        if not torch.isfinite(gs[key]).all():
            raise FloatingPointError(f'Nonfinite Gaussian attribute: {key}')
    if not 0 <= args.export_whiten_dark_threshold <= 1:
        raise ValueError('export whitening threshold must be in [0,1]')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=args.overwrite)
    scene_data = dict(format_version=1, gaussians=gs,
                    camera_poses=result['camera_poses'].float().cpu(),
                    camera_intrinsics=result['camera_intrinsics'].float().cpu(),
                    image_size=(args.height, args.width), text=args.text)
    if args.export_whiten_dark_threshold:
        torch.save(scene_data, output / 'scene_original.pt')
        gs, appearance_edit = whiten_dark_gaussians(gs, args.export_whiten_dark_threshold)
        scene_data = {**scene_data, 'gaussians': gs, 'appearance_edit': appearance_edit}
        print(f'Appearance preview edit: {appearance_edit}', flush=True)
    torch.save(scene_data, output / 'scene.pt')
    # Show the exact preprocessed model inputs, including any letterboxing.
    columns = min(4, len(paths))
    rows = (len(paths) + columns - 1) // columns
    board = Image.new('RGB', (columns * args.width, rows * args.height + 60), 'white')
    for i, image in enumerate(batch[0].cpu()):
        array = (image.permute(1, 2, 0).float().numpy() * 255).round().astype(np.uint8)
        board.paste(Image.fromarray(array), ((i % columns) * args.width, (i // columns) * args.height))
    ImageDraw.Draw(board).text((12, rows * args.height + 15), args.text, fill='black')
    board.save(output / 'inputs.jpg')
    manifest = vars(args).copy()
    manifest['images'] = [str(p) for p in paths]
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Saved fixed scene: {output / "scene.pt"}')


def render(args):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from mvggt.models.gaussian_renderer import GaussianRenderer

    if not 0 <= args.overlay_alpha <= 1 or args.fps < 1 or args.seconds <= 0:
        raise ValueError('Invalid overlay alpha, fps or duration')
    if args.encode and shutil.which('ffmpeg') is None:
        raise RuntimeError('Install ffmpeg or omit --encode to export PNG frames only')
    # Tensor-only archive written by this script; do not load arbitrary pickle files.
    data = torch.load(args.scene, map_location='cpu', weights_only=True)
    poses, ks = camera_path(data['camera_poses'][0].numpy(),
                            data['camera_intrinsics'][0].numpy(),
                            max(2, round(args.seconds * args.fps)),
                            args.path_start, args.path_end)
    h, w = data['image_size']
    if h % 2 or w % 2:
        raise ValueError('Video dimensions must be even')
    gs = {k: v.to(args.device) if torch.is_tensor(v) else v
          for k, v in data['gaussians'].items()}
    probability = gs['referring_probability'].float()
    mask_gs = {**gs, 'colors': probability[..., None].expand(-1, -1, 3), 'sh_degree': None}
    background = [1., 1., 1.] if args.background == 'white' else [0., 0., 0.]
    renderer = GaussianRenderer(background_color=background).to(args.device).eval()
    # Probability rendering must retain zero background even for white RGB.
    mask_renderer = GaussianRenderer(background_color=[0., 0., 0.]).to(args.device).eval()
    output = render_output(args.output, args.overwrite)
    folders = ('rgb', 'highlight', 'comparison')
    for name in folders:
        (output / (name + '_frames')).mkdir(exist_ok=True)
    np.savez(output / 'camera_path.npz', camera_to_world=poses, intrinsics=ks)
    (output / 'render_settings.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    with torch.inference_mode():
        for i, (pose, k) in enumerate(zip(poses, ks)):
            c2w = torch.from_numpy(pose)[None, None].to(args.device)
            intr = torch.from_numpy(k)[None, None].to(args.device)
            rgb = renderer(gs, c2w, intr, (h, w))['rgb'][0, 0].permute(1, 2, 0).float().clamp(0, 1)
            mask = mask_renderer(mask_gs, c2w, intr, (h, w))['rgb'][0, 0, 0].float().clamp(0, 1)
            if not torch.isfinite(rgb).all() or not torch.isfinite(mask).all():
                raise FloatingPointError(f'Nonfinite frame {i}')
            rgb, whitened = whiten_dark_pixels(rgb, args.whiten_dark_threshold)
            a = args.overlay_alpha * mask[..., None]
            highlighted = rgb * (1 - a) + rgb.new_tensor([1., .15, .05]) * a
            highlighted = highlighted.masked_fill(whitened[..., None], 1.)
            images = [Image.fromarray((x.cpu().numpy() * 255).round().astype(np.uint8))
                      for x in (rgb, highlighted)]
            comparison = Image.new('RGB', (2 * w, h + 72), 'white')
            comparison.paste(images[0], (0, 72))
            comparison.paste(images[1], (w, 72))
            draw = ImageDraw.Draw(comparison)
            draw.text((10, 8), 'Query: ' + data['text'], fill='black')
            rgb_label = ('RGB (appearance edited)' if data.get('appearance_edit') else
                         'RGB (dark pixels whitened)' if args.whiten_dark_threshold else 'RGB reconstruction')
            draw.text((10, 40), rgb_label, fill='black')
            draw.text((w + 10, 40), 'Target highlight (soft probability)', fill='black')
            for name, image in zip(folders, [*images, comparison]):
                image.save(output / (name + '_frames') / f'{i:06d}.png')
            if i % args.fps == 0:
                print(f'Rendered {i + 1}/{len(poses)} frames', flush=True)
    if args.encode:
        for name in folders:
            subprocess.run(['ffmpeg', '-n', '-framerate', str(args.fps), '-i',
                            str(output / (name + '_frames') / '%06d.png'),
                            '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                            str(output / (name + '.mp4'))], check=True)
    print(f'Demo output: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    exp = commands.add_parser('export', help='Run probability-GS once and save scene.pt')
    exp.add_argument('--images', nargs='+', help='Explicit traversal order; no automatic selection')
    exp.add_argument('--text')
    exp.add_argument('--scene', help='Ref-LERF scene directory containing images/')
    exp.add_argument('--frame-ids', nargs='+', type=int, help='Ref-LERF image indices in traversal order')
    exp.add_argument('--query-id', help='Expression ID from list-queries; alternative to --text')
    exp.add_argument('--test-ids', nargs='+', type=int, help='Override annotation frame IDs for nonstandard scenes')
    exp.add_argument('--gs-checkpoint', required=True)
    weights = exp.add_mutually_exclusive_group(required=True)
    weights.add_argument('--checkpoint', help='Complete trained probability-GS checkpoint')
    weights.add_argument('--referring-checkpoint', help='Trained 2D branch.* checkpoint; strict backbone parity check')
    exp.add_argument('--text-model', required=True)
    exp.add_argument('--width', type=int, default=512)
    exp.add_argument('--height', type=int, default=336)
    exp.add_argument('--preprocessing', choices=['letterbox', 'resize', 'reflerf'], default='letterbox',
                     help='reflerf matches datasets/reflerf_finetune.py adaptation evaluation')
    exp.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    exp.add_argument('--export-whiten-dark-threshold', type=float, default=0.,
                     help='Preview only: recolor dark Gaussian DC appearance to white; save original as scene_original.pt. 0 disables.')
    exp.add_argument('--overwrite', action='store_true',
                     help='Overwrite scene.pt, inputs.jpg and manifest.json in an existing export directory')
    exp.add_argument('--gaussian-hidden-dim', type=int, default=256)
    exp.add_argument('--sh-degree', type=int, default=4)
    exp.add_argument('--voxel-size', type=float, default=.002)
    exp.add_argument('--branch-start', choices=['initial_tokens', 'pretrained_input'], default='initial_tokens')
    exp.add_argument('--branch-inter-frame-mode', choices=['native', 'global'], default='native')
    exp.add_argument('--pwam-token-scope', choices=['all', 'patch'], default='all')
    exp.add_argument('--semantic-fusion', choices=['voxel', 'geometry'], default='voxel')
    exp.add_argument('--geometry-relative-tolerance', type=float, default=.05)
    exp.add_argument('--geometry-absolute-tolerance', type=float, default=.01)
    exp.add_argument('--geometry-min-views', type=int, default=2)
    ren = commands.add_parser('render', help='Render fixed scene along interpolated input cameras')
    ren.add_argument('--scene', required=True)
    ren.add_argument('--seconds', type=float, default=10)
    ren.add_argument('--fps', type=int, default=30)
    ren.add_argument('--path-start', type=float, default=0.,
                     help='Start fraction of the input-camera interpolation path, in [0,1]')
    ren.add_argument('--path-end', type=float, default=1.,
                     help='End fraction of the path; must exceed path-start. Trims cameras, not image pixels.')
    ren.add_argument('--overlay-alpha', type=float, default=.65)
    ren.add_argument('--background', choices=['black', 'white'], default='white',
                     help='RGB background only; semantic mask rendering always uses black')
    ren.add_argument('--whiten-dark-threshold', type=float, default=0.,
                     help='Presentation only: whiten RGB pixels whose every channel is below this [0,1] threshold. Also affects real dark objects; 0 disables it.')
    ren.add_argument('--encode', action='store_true', help='Also encode three MP4 files with ffmpeg')
    ren.add_argument('--overwrite', action='store_true',
                     help='Replace existing generated frames/videos while preserving unrelated files')
    listing = commands.add_parser('list-queries', help='List Ref-LERF expression IDs without loading model weights')
    listing.add_argument('--scene', required=True)
    listing.add_argument('--test-ids', nargs='+', type=int)
    for sub in (exp, ren):
        sub.add_argument('--output', required=True, help='Fresh output directory (must not exist)')
        sub.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.command == 'list-queries':
        _, records = reflerf_records(args.scene, args.test_ids)
        for record in records:
            print(f'{record["id"]}\tframe={record["frame_id"]}\t{record["text"]}')
        return
    (export if args.command == 'export' else render)(args)


if __name__ == '__main__':
    main()

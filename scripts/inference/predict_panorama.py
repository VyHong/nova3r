#!/usr/bin/env python3
"""Predict a scene mesh from an ERP panorama using the epoch 9 panorama model."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LOCAL_DEPS = ROOT / '.deps/panorama-inference'
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path, nargs='?', default=ROOT / 'archive/overview.png')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'exp_output/hunyuandit_panorama/checkpoints/epoch=09-val_loss=1.4962.ckpt')
    p.add_argument('--config', type=Path, default=ROOT / 'checkpoints/hunyuan_dit/config_hunyuandit_panorama_visible_latent.yaml')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'demo/outputs/panorama_epoch09_meshudf768_padding15')
    p.add_argument('--dino-model', default='facebook/dinov2-large')
    p.add_argument('--pager-checkpoint', default='pager')
    p.add_argument('--pager-repo', type=Path, default=ROOT / 'third_party/PaGeR')
    p.add_argument('--pager-scene-mode', choices=['indoor', 'outdoor'], default='indoor')
    p.add_argument('--pager-max-depth', type=float, default=75.0)
    p.add_argument('--pager-sky-threshold', type=float, default=0.5)
    p.add_argument('--normal-source', choices=['pager', 'depth'], default='pager',
                   help='PaGeR predicted normals (default) or depth finite differences')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--guidance-scale', type=float, default=5.0)
    p.add_argument('--mesh-resolution', type=int, default=768)
    p.add_argument('--bounds-padding', type=float, default=0.10, help='Padding on each side as a fraction of each axis extent')
    p.add_argument('--geometry-filter', choices=['genrecon', 'far', 'none'], default='none',
                   help='Optional point removal; default keeps valid points and uses percentile bounds only')
    p.add_argument('--bounds-filter-stage', choices=['bounds-only', 'before-sampling'], default='bounds-only',
                   help='Use percentile filtering only for bounds, or also exclude its tails before latent sampling')
    p.add_argument('--geometry-stat-neighbors', type=int, default=20)
    p.add_argument('--geometry-stat-std-ratio', type=float, default=2.0)
    p.add_argument('--geometry-radius-points', type=int, default=10)
    p.add_argument('--geometry-radius', type=float, default=0.1,
                   help='Radius in native PaGeR units before normalization; not guaranteed metric')
    p.add_argument('--geometry-far-distance-ratio', type=float, default=5.0,
                   help='Reject points farther than this multiple of median camera distance; 0 disables (default: 5)')
    p.add_argument('--mesh-method', choices=['latent2mesh', 'mesh_udf'], default='mesh_udf')
    p.add_argument('--bounds-head-ckpt', type=Path, default=None,
                   help='Optional trained SceneBoundsHead checkpoint to predict meshing bounds from decoded latents')
    p.add_argument('--debug', action='store_true',
                   help='Export full PaGeR points, bounds-fitting points, and a bounds visualization')
    args = p.parse_args()
    for key in ('image', 'checkpoint', 'config'):
        path = getattr(args, key).resolve()
        if not path.is_file():
            p.error(f'{key} does not exist: {path}')
        setattr(args, key, path)
    if args.bounds_head_ckpt is not None:
        args.bounds_head_ckpt = args.bounds_head_ckpt.resolve()
        if not args.bounds_head_ckpt.is_file():
            p.error(f'bounds_head_ckpt does not exist: {args.bounds_head_ckpt}')
    if args.steps < 1 or args.mesh_resolution < 2:
        p.error('steps must be positive and mesh resolution >= 2')
    if args.bounds_padding < 0:
        p.error('bounds padding must be nonnegative')
    import math
    if not math.isfinite(args.geometry_far_distance_ratio) or args.geometry_far_distance_ratio < 0:
        p.error('geometry far-distance ratio must be finite and nonnegative')
    if (args.geometry_stat_neighbors < 2 or args.geometry_radius_points < 1
            or not math.isfinite(args.geometry_stat_std_ratio) or args.geometry_stat_std_ratio <= 0
            or not math.isfinite(args.geometry_radius) or args.geometry_radius <= 0):
        p.error('Statistical and radius filter parameters must be finite and positive; at least 2 statistical neighbours')
    return args


def filter_geometry_distance(points, distance_ratio=5.0, *, return_mask=False):
    """Reject only points exceptionally far from the camera, independent of density."""
    import numpy as np
    if not np.isfinite(distance_ratio) or distance_ratio < 0:
        raise ValueError('Distance ratio must be finite and nonnegative')
    points = np.asarray(points)
    mask = np.isfinite(points).all(axis=1)
    distances = np.linalg.norm(points, axis=1)
    mask &= distances > 0
    before = int(mask.sum())
    if not before:
        raise ValueError('No finite nonzero geometry points')
    median_distance = float(np.median(distances[mask]))
    cutoff = median_distance * distance_ratio if distance_ratio else None
    if cutoff is not None:
        mask &= distances <= cutoff
    filtered = points[mask]
    if len(filtered) < 3 or np.any(np.ptp(filtered, axis=0) <= 0):
        raise RuntimeError('Insufficient nondegenerate geometry after far-distance filtering')
    result = filtered, dict(method='camera_distance_relative_to_median',
        valid_points=before, retained_points=len(filtered), removed_points=before-len(filtered),
        distance_ratio=distance_ratio, median_camera_distance=median_distance,
        cutoff_camera_distance=cutoff, coordinate_space='unnormalized camera coordinates')
    return (*result, mask) if return_mask else result


def filter_geometry_genrecon(points, neighbors=20, std_ratio=2., radius_points=10, radius=.1):
    """GenReCon's sequential Open3D filters, retaining source-pixel indices."""
    import numpy as np
    import open3d as o3d
    points = np.asarray(points)
    mask = np.isfinite(points).all(1) & (np.linalg.norm(points, axis=1) > 0)
    indices = np.flatnonzero(mask)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[indices]))
    pcd, stat_indices = pcd.remove_statistical_outlier(nb_neighbors=neighbors, std_ratio=std_ratio)
    statistical_count = len(stat_indices)
    indices = indices[np.asarray(stat_indices, dtype=int)]
    _, radius_indices = pcd.remove_radius_outlier(nb_points=radius_points, radius=radius)
    indices = indices[np.asarray(radius_indices, dtype=int)]
    mask[:] = False
    mask[indices] = True
    filtered = points[mask]
    if len(filtered) < 3 or np.any(np.ptp(filtered, axis=0) <= 0):
        raise RuntimeError('GenReCon-style filtering left insufficient geometry; adjust radius for native PaGeR scale')
    return filtered, dict(method='genrecon_statistical_then_radius',
        valid_points=int(np.isfinite(points).all(1).sum()),
        after_statistical=statistical_count, retained_points=len(filtered),
        stat_neighbors=neighbors, stat_std_ratio=std_ratio,
        radius_points=radius_points, radius=radius,
        radius_units='native PaGeR coordinates before normalization'), mask


def robust_geometry_bounds(points, coordinate_frame='hunyuan', padding=.10):
    """GenReCon percentiles adapted from Z-up to the decoder's Y-up/down axes."""
    import numpy as np
    # GenReCon: horizontal X/Y .5..99.5; vertical Z .2..99.97.
    # Here Y is vertical; reverse asymmetric tails for OpenCV's downward Y.
    low = [.5, .2 if coordinate_frame == 'hunyuan' else .03, .5]
    high = [99.5, 99.97 if coordinate_frame == 'hunyuan' else 99.8, 99.5]
    lower = np.array([np.percentile(points[:,i], low[i]) for i in range(3)])
    upper = np.array([np.percentile(points[:,i], high[i]) for i in range(3)])
    extent = upper-lower
    if not np.isfinite(extent).all() or np.any(extent <= 0):
        raise ValueError('Degenerate percentile bounds')
    return np.r_[lower-padding*extent, upper+padding*extent], dict(
        method='per_axis_percentiles', lower_percentiles=low, upper_percentiles=high,
        lower=lower.tolist(), upper=upper.tolist(), padding_per_side=padding,
        coordinate_frame=coordinate_frame)


def normalize_predicted_geometry(points, mode, preserve_camera_origin=True):
    """Match training's cube scaling, which keeps the panorama camera at zero."""
    from nova3r.utils.depth_surface import _normalize
    if preserve_camera_origin and mode in ('cube', 'unit_box'):
        padding = 1.0 if mode == 'cube' else 1.01
        extent = (points.amax(0)-points.amin(0)).amax().clamp_min(1e-8)
        return points * (2.0 / (extent * padding))
    return _normalize(points, mode)


def export_bounds_debug(out, points, filtered, bounds, estimator=None):
    """Export complete fitting geometry; subsample only the diagnostic figure."""
    import itertools
    import numpy as np
    import trimesh
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    debug = out / 'debug'
    debug.mkdir(exist_ok=True)
    trimesh.points.PointCloud(points).export(debug / 'bounds_points_normalized.ply')
    trimesh.points.PointCloud(filtered).export(debug / 'bounds_inliers_normalized.ply')
    lower, upper = np.asarray(bounds[:3]), np.asarray(bounds[3:])
    box = trimesh.creation.box(extents=upper-lower)
    box.apply_translation((lower+upper)/2)
    box.export(debug / 'bounds_box_normalized.ply')
    corners = np.array(list(itertools.product(*zip(lower, upper))))
    edges = [(a, b) for a in range(8) for b in range(a+1, 8)
             if np.count_nonzero(corners[a] != corners[b]) == 1]
    rng = np.random.default_rng(0)
    shown = points[rng.choice(len(points), min(len(points), 30000), replace=False)]
    kept = filtered[rng.choice(len(filtered), min(len(filtered), 30000), replace=False)]
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(221, projection='3d')
    ax.scatter(*shown.T, s=.3, c='0.65', alpha=.25)
    ax.scatter(*kept.T, s=.3, c='#1976b9', alpha=.4)
    for a,b in edges:
        ax.plot(*corners[[a,b]].T, color='#e34a33', lw=1.5)
    ax.set(xlabel='X', ylabel='Y', zlabel='Z', title='Normalized PaGeR samples and padded bounds')
    ax.set_box_aspect(upper-lower)
    for panel, (i,j) in enumerate([(0,1),(0,2),(1,2)], 2):
        ax = fig.add_subplot(2,2,panel)
        ax.scatter(shown[:,i], shown[:,j], s=.4, c='0.65', alpha=.3, label='Before bounds filter')
        ax.scatter(kept[:,i], kept[:,j], s=.4, c='#1976b9', alpha=.4, label='Bounds inliers')
        lo, hi = filtered.min(0), filtered.max(0)
        if estimator is not None:
            lo, hi = np.array(estimator['lower']), np.array(estimator['upper'])
        for low,high,color,style,label in [(lo,hi,'#169b62','--','Percentile box' if estimator else 'Inlier box'),
                (lower,upper,'#e34a33','-','Padded meshing box')]:
            ax.add_patch(plt.Rectangle((low[i],low[j]),high[i]-low[i],high[j]-low[j],
                                      fill=False,color=color,linestyle=style,label=label))
        ax.set(xlabel='XYZ'[i],ylabel='XYZ'[j],aspect='equal')
        if panel == 2:
            ax.legend(markerscale=5,fontsize=8)
    fig.suptitle('Bounds inference: filtered geometry, robust percentile bounds and padding\n'
                 'Full fitting clouds exported as PLY; figure displays deterministic subsamples')
    fig.tight_layout()
    fig.savefig(debug / 'bounds_inference.png', dpi=160)
    plt.close(fig)
    (debug / 'bounds.json').write_text(json.dumps(dict(
        coordinate_space='normalized sampled PaGeR conditioning coordinates',
        inlier_min=filtered.min(0).tolist(), inlier_max=filtered.max(0).tolist(),
        meshing_bounds=np.asarray(bounds).tolist(), points=len(points), inliers=len(filtered),
        figure_sample_cap=30000, figure_seed=0),indent=2)+'\n')


def load_rgb_image(path):
    """Use OpenCV when Pillow recognizes an image but lacks its decoder."""
    from PIL import Image
    try:
        with Image.open(path) as opened:
            return opened.convert('RGB')
    except (OSError, RuntimeError) as exc:
        import cv2
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None:
            raise RuntimeError(f'Neither Pillow nor OpenCV could decode {path}') from exc
        print(f'Using OpenCV image decoder for {path}: {exc}', flush=True)
        return Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))


def export_conditioning_normals(out, surface, coordinate_frame):
    """Write the exact sampled XYZ and normals, without a diagnostic point cap."""
    import numpy as np
    points = surface.detach().float().cpu().numpy().reshape(-1, surface.shape[-1])
    if points.shape[1] < 6:
        return
    header = ('ply\nformat ascii 1.0\n'
              f'comment coordinate_frame {coordinate_frame}\n'
              f'element vertex {len(points)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property float nx\nproperty float ny\nproperty float nz\nend_header')
    np.savetxt(out / 'debug' / 'conditioning_points_normals.ply', points[:, :6],
               header=header, comments='', fmt='%.7g')


def main():
    args = parse_args()
    import os
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    # Config component paths are relative to the repository, even when invoked elsewhere.
    os.chdir(ROOT)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run this script in the nova3r environment on a GPU node.')
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    torch.manual_seed(args.seed)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def release():
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    from scripts.preprocessing.features.panorama_to_dinov3_features import load_model as load_dino, extract_features
    print('Extracting panorama DINOv2 features...', flush=True)
    dino, processor = load_dino(SimpleNamespace(model=args.dino_model, backbone='dinov2'), device)
    with load_rgb_image(args.image) as image:
        # Preserve source pixels and use a 2:1 canvas whose width is divisible
        # by four, as required by PaGeR's cubemap-to-ERP conversion.
        source_size = image.size
        canvas_width = ((image.width + 3) // 4) * 4
        canvas_height = canvas_width // 2
        if image.height > canvas_height:
            raise ValueError('Input is taller than a 2:1 panorama; bottom padding cannot restore it')
        right_padding = canvas_width - image.width
        bottom_padding = canvas_height - image.height
        image = ImageOps.expand(image, border=(0, 0, right_padding, bottom_padding), fill=0)
        print(f'Padded {source_size} to {image.size}: bottom={bottom_padding}, right={right_padding}; no source pixels resized.', flush=True)
        image.save(out / 'panorama.png')
        pixels = processor(images=image, return_tensors='pt', do_resize=True,
                           size={'height': 518, 'width': 1036}, do_center_crop=False)['pixel_values']
    patches, cls = extract_features(dino, pixels, device, 1, 'bfloat16' if device.type == 'cuda' else 'float32')
    tokens = torch.cat((cls[:, None], patches), dim=1).to(device=device, dtype=dtype)
    del dino, processor, pixels
    release()

    # Load scene-model dependencies before PaGeR swaps the DA3 module tree.
    # Diffusers registers Torch custom ops using inspect, which cannot traverse
    # the restored DA3 namespace modules after the swap.
    from scripts.inference.demo_nova3r import load_model
    from eval.baselines.adapters.pager import PaGeRAdapter, PAGER_TO_OPENCV
    # PaGeR loads its own DA3 fork under the same top-level package name.
    # Restore our imports after its inference so the scene model uses this repo.
    original_depth_modules = {name: module for name, module in sys.modules.items()
                              if name == 'depth_anything_3' or name.startswith('depth_anything_3.')}
    print('Predicting panorama geometry with PaGeR...', flush=True)
    pager = PaGeRAdapter(args.pager_repo, args.pager_checkpoint, str(device), out,
                        args.pager_scene_mode, args.pager_max_depth, args.pager_sky_threshold)
    if args.normal_source == 'pager':
        pointmap, valid, predicted_normals = pager.predict_pointmap(out / 'panorama.png', with_normals=True)
    else:
        pointmap, valid = pager.predict_pointmap(out / 'panorama.png')
        predicted_normals = None
    # Match the panorama OpenCV frame used by the existing cubemap preprocessing.
    pointmap = pointmap @ PAGER_TO_OPENCV.T
    if predicted_normals is not None:
        # PaGeR normals are panorama-world vectors, not face-camera vectors.
        # Apply the XYZ rotation only: no translation or position scaling.
        predicted_normals = predicted_normals @ PAGER_TO_OPENCV.T
        predicted_normals /= np.maximum(np.linalg.norm(predicted_normals, axis=-1, keepdims=True), 1e-8)
    height, width = valid.shape
    # Exclude black canvas padding from geometry, even after PaGeR resizing.
    valid[int(np.floor(source_size[1] * height / image.height)):, :] = False
    valid[:, int(np.floor(source_size[0] * width / image.width)):] = False
    pointmap[~valid] = np.nan
    extras = {'normals': predicted_normals} if predicted_normals is not None else {}
    np.savez_compressed(out / 'pager_geometry.npz', points=pointmap, valid=valid, **extras)
    if args.debug:
        import trimesh
        debug = out / 'debug'
        debug.mkdir(exist_ok=True)
        trimesh.points.PointCloud(pointmap[valid]).export(debug / 'pager_points_opencv.ply')
    if args.geometry_filter == 'genrecon':
        _, geometry_filter, inlier_mask = filter_geometry_genrecon(
            pointmap.reshape(-1,3), args.geometry_stat_neighbors, args.geometry_stat_std_ratio,
            args.geometry_radius_points, args.geometry_radius)
    else:
        _, geometry_filter, inlier_mask = filter_geometry_distance(
            pointmap.reshape(-1,3), args.geometry_far_distance_ratio if args.geometry_filter == 'far' else 0,
            return_mask=True)
        if args.geometry_filter == 'none':
            geometry_filter['method'] = 'none_valid_points_only'
    valid &= inlier_mask.reshape(valid.shape)
    pointmap[~valid] = np.nan
    if predicted_normals is not None:
        predicted_normals[~valid] = np.nan
    print(f'Full PaGeR geometry filtering before sampling: {geometry_filter}', flush=True)
    if args.debug:
        trimesh.points.PointCloud(pointmap[valid]).export(debug / 'pager_inliers_opencv.ply')
    pointmap = torch.from_numpy(pointmap).reshape(1, -1, 3).to(device)
    del pager
    for name in tuple(sys.modules):
        if name == 'depth_anything_3' or name.startswith('depth_anything_3.'):
            del sys.modules[name]
    sys.modules.update(original_depth_modules)
    release()
    from omegaconf import OmegaConf
    config = OmegaConf.load(args.config)
    vae_path = Path(config.experiment.vae_ckpt)
    print(f'Encoding visible geometry with {vae_path}...', flush=True)
    from nova3r.heads.hunyuan_model.autoencoders.model import ShapeVAE
    from training.mesh2sdf.shape_vae import checkpoint_state, select_vae_state
    vae = ShapeVAE(**OmegaConf.to_container(config.experiment.vae.params, resolve=True))
    vae.load_state_dict(select_vae_state(checkpoint_state(vae_path), vae), strict=True)
    vae = vae.to(device=device, dtype=dtype).eval()
    normalization = str(config.experiment.get('surface_geo_normalize_mode', 'none'))
    coordinate_frame = str(config.data.get('geometry_coordinate_frame', 'hunyuan'))
    if coordinate_frame not in ('opencv', 'hunyuan'):
        raise ValueError(f'Unsupported geometry coordinate frame: {coordinate_frame}')
    signs = pointmap.new_tensor([1., -1., -1.] if coordinate_frame == 'hunyuan' else [1., 1., 1.])
    pointmap = pointmap * signs
    normal_tensor = None
    if predicted_normals is not None:
        normal_tensor = torch.from_numpy(predicted_normals).reshape(1, -1, 3).to(device) * signs
    # Normalize the full filtered geometry once, before sampling. Bounds and
    # conditioning then share the exact same coordinate transform.
    preserve_camera_origin = bool(config.experiment.get('surface_geo_use_camera_translation', True))
    finite = torch.isfinite(pointmap).all(-1)
    full_geometry = normalize_predicted_geometry(pointmap[finite], normalization, preserve_camera_origin)
    pointmap[finite] = full_geometry
    full_bounds_points = full_geometry.detach().float().cpu().numpy()
    # Fix normalization and the percentile box from the same full cloud in
    # either mode. Only the population eligible for VAE sampling changes.
    percentile_bounds, _ = robust_geometry_bounds(full_bounds_points, coordinate_frame, 0)
    percentile_lower = pointmap.new_tensor(percentile_bounds[:3])
    percentile_upper = pointmap.new_tensor(percentile_bounds[3:])
    percentile_keep = finite & (pointmap >= percentile_lower).all(-1) & (pointmap <= percentile_upper).all(-1)
    latent_filter = dict(stage=args.bounds_filter_stage, input_points=int(finite.sum().item()),
                        inside_percentile_box=int(percentile_keep.sum().item()),
                        bounds=percentile_bounds.tolist(),
                        normalization_source='full valid geometry before percentile exclusion')
    if args.bounds_filter_stage == 'before-sampling':
        pointmap[~percentile_keep] = float('nan')
        if normal_tensor is not None:
            normal_tensor[~percentile_keep] = float('nan')
    print(f'Percentile conditioning filter: {latent_filter}', flush=True)
    if args.debug:
        import trimesh
        trimesh.points.PointCloud(full_bounds_points).export(out / 'debug' / 'full_geometry_hunyuan_normalized.ply')
        trimesh.points.PointCloud(pointmap[percentile_keep].detach().float().cpu().numpy()).export(
            out / 'debug' / 'percentile_inliers_hunyuan_normalized.ply')
    from nova3r.utils.depth_surface import sample_depth_pointmap_for_vae
    with torch.no_grad():
        surface = sample_depth_pointmap_for_vae(
            pointmaps=pointmap, confidence=None, num_views=1, height=height, width=width,
            random_count=vae.encoder.pc_size, sharp_count=vae.encoder.pc_sharpedge_size,
            point_feats=vae.encoder.point_feats, sharp_threshold=0.985,
            normalization='none', seed=args.seed, normals=normal_tensor).to(device=device, dtype=dtype)
        devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed)
            visible = vae.encode(surface, sample_posterior=True)
    del vae, pointmap, normal_tensor
    release()

    from scripts.inference.demo_nova3r import load_model
    from nova3r.models.hy3dshape.models.denoisers.hunyuandit import HunYuanDiTVelocityWrapper
    from nova3r.flow_matching.solver import ODESolver
    print(f'Loading panorama checkpoint: {args.checkpoint}', flush=True)
    model, cfg = load_model(ckpt_path=str(args.checkpoint), config_path=str(args.config),
                            device=device, dtype=dtype, stage='test', low_cpu_mem_usage=True)
    model.eval()
    contexts = {'main': tokens, 'backbone': 2, 'grid_size': (37, 74), 'includes_cls_token': True}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn((1, model.input_size, model.in_channels), device=device, dtype=dtype, generator=generator)
    print(f'Generating scene latents ({args.steps} steps, CFG {args.guidance_scale})...', flush=True)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == 'cuda'):
        latents = ODESolver(velocity_model=HunYuanDiTVelocityWrapper(model)).sample(
            x_init=noise, time_grid=torch.tensor([0., 1.], device=device), method='euler',
            step_size=1.0 / args.steps, return_intermediates=False, contexts=contexts,
            visible_geometry_latents=visible, guidance_scale=args.guidance_scale)
        latents = latents / model.latent_scale_factor
    torch.save({'latents': latents.cpu(), 'visible_geometry_latents': visible.cpu(),
                'surface': surface.cpu()}, out / 'latents.pt')
    if args.debug:
        export_conditioning_normals(out, surface, coordinate_frame)
    del tokens, visible, contexts, noise
    release()
    from training.mesh2sdf.lightning_module import Mesh2SDFLightningModule
    cfg.mesh_method = args.mesh_method
    cfg.mesh_octree_resolution = args.mesh_resolution
    cfg.mesh_mc = args.mesh_resolution
    cfg.mesh_udf_streamed_grid = True
    cfg.mesh_udf_fast_cleanup = True
    module = Mesh2SDFLightningModule(cfg, model).to(device=device, dtype=dtype).eval()
    decoder = module._latent_decoder().to(dtype=dtype)
    if args.bounds_head_ckpt is not None:
        decoder.load_bounds_head(args.bounds_head_ckpt, map_location=device)
        decoder.bounds_head.eval()
    print(f'Extracting scene mesh ({dtype})...', flush=True)
    # Match BF16 evaluation on CUDA, including field and normal queries. Grid
    # coordinates and bounds retain FP32 precision inside the meshing helpers.
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == 'cuda'):
        decoded = module._decode_latents_for_geometry(latents.to(dtype=dtype), decoder)
        # PaGeR points share the normalized coordinates used for visible conditioning.
        filtered, bounds_filter = full_bounds_points, geometry_filter
        if args.bounds_head_ckpt is not None:
            raw_bounds = decoder.decode_bounds(decoded, padding=0.0)[0].detach().float().cpu().numpy()
            bounds = decoder.decode_bounds(decoded, padding=args.bounds_padding)[0].detach().float().cpu().numpy()
            bounds_source = f'SceneBoundsHead ({args.bounds_head_ckpt})'
            bounds_estimator = dict(
                method='scene_bounds_head',
                checkpoint=str(args.bounds_head_ckpt),
                lower=raw_bounds[:3].tolist(),
                upper=raw_bounds[3:].tolist(),
                padding_per_side=args.bounds_padding,
                coordinate_frame=coordinate_frame,
            )
            print(f'Predicted SceneBoundsHead bounds with {args.bounds_padding:.0%} padding per side: {bounds.tolist()}', flush=True)
        else:
            bounds, bounds_estimator = robust_geometry_bounds(filtered, coordinate_frame, args.bounds_padding)
            bounds_source = 'full filtered normalized PaGeR geometry before sampling'
            print(f'Predicted geometry bounds with {args.bounds_padding:.0%} padding per side: {bounds.tolist()}', flush=True)
        if args.debug:
            export_bounds_debug(out, full_bounds_points, filtered, bounds, bounds_estimator)
        mesh = module.mesh_from_latents(decoded, 0, bounds, decoder, artifact_dir=out)
    if mesh is None or not len(mesh.vertices) or not len(mesh.faces):
        raise RuntimeError('Mesh extraction produced no triangles; generated latents are saved for inspection.')
    mesh.export(out / 'prediction.ply')
    (out / 'run.json').write_text(json.dumps({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'source_size': list(source_size), 'padded_size': list(image.size),
        'bottom_padding': bottom_padding, 'right_padding': right_padding,
        'normalization': normalization, 'coordinate_space': 'normalized decoder coordinates; scale is not metric',
        'normalization_origin': 'camera' if preserve_camera_origin else 'bbox',
        'geometry_coordinate_frame': coordinate_frame, 'normal_source': args.normal_source,
        'geometry_filter_order': 'full_pointmap_before_normalization_and_sampling',
        'percentile_conditioning_filter': latent_filter,
        'meshing_precision': str(dtype),
        'meshing_bounds': bounds.tolist(), 'bounds_source': bounds_source,
        'geometry_filter': bounds_filter, 'bounds_estimator': bounds_estimator,
        'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}, indent=2) + '\n')
    print(f'Saved {out / "prediction.ply"}', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Extract DINOv2-L ViT features from 6-face cubemaps efficiently on GPU."""
from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.v2 import functional as tvF

from nova3r.utils.three_d_front import parse_panorama_sample

NUM_FACES = 6
INFERENCE_DTYPE = "bfloat16"
SAVE_DTYPE = "float16"


class CubemapPreprocessDataset(Dataset):
    """Load and optionally mask (ScanNet++) all 6 cubemap faces on CPU workers."""

    def __init__(self, jobs, scannetpp: bool = False):
        self.jobs = jobs
        self.scannetpp = scannetpp

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, index):
        cube_dir, mask_dir, _ = self.jobs[index]
        faces = None
        masked_pixels = [0] * NUM_FACES
        orig_h = orig_w = 0

        for face_idx in range(NUM_FACES):
            face_path = cube_dir / f"{face_idx:04d}.jpg"
            with Image.open(face_path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                h, w = rgb.shape[:2]
                if faces is None:
                    orig_h, orig_w = h, w
                    faces = np.empty((NUM_FACES, h, w, 3), dtype=np.uint8)
                if self.scannetpp:
                    mask_path = mask_dir / f"{face_idx:04d}.png"
                    if not mask_path.is_file():
                        raise FileNotFoundError(f"Missing ScanNet++ face mask: {mask_path}")
                    with Image.open(mask_path) as mask_image:
                        mask = np.asarray(mask_image.convert("L"))
                    if mask.shape != (h, w):
                        raise ValueError(f"Mask {mask_path} shape {mask.shape} != {(h, w)}")
                    invalid = mask == 0
                    count = int(invalid.sum())
                    masked_pixels[face_idx] = count
                    if count:
                        rgb = rgb.copy()
                        rgb[invalid] = 0
                faces[face_idx] = rgb

        # Return uint8 CHW [6, 3, H, W]; exact torchvision bicubic resize + normalize run on GPU.
        tensor = torch.from_numpy(faces).permute(0, 3, 1, 2).contiguous()
        return (
            index,
            tensor,
            torch.tensor([orig_h, orig_w], dtype=torch.int64),
            torch.tensor(masked_pixels, dtype=torch.int64),
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cubemap_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--dataset-layout",
        choices=("scannetpp", "sage10k", "3dfront"),
        required=True,
        help="Cubemap input/output directory layout.",
    )
    parser.add_argument(
        "--split-list",
        type=Path,
        help="Optional JSON sample list to filter cubemaps.",
    )
    parser.add_argument("--fov", type=float, default=90.0, help="Cubemap FOV suffix (default: 90).")
    parser.add_argument(
        "--resolution",
        type=int,
        default=294,
        help="Per-face input resolution (must be divisible by 14; default: 294).",
    )
    parser.add_argument(
        "--model",
        default="facebook/dinov2-large",
        help="Hugging Face model ID or local pretrained directory.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "hf_baselines" / "hub",
        help="Hugging Face hub cache directory.",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load model strictly from local cache (default: enabled).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Panoramas per forward pass (each has 6 faces; default: 64 -> 384 faces).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=24,
        help="DataLoader CPU decode/resize workers (default: 24).",
    )
    parser.add_argument(
        "--save-workers",
        type=int,
        default=16,
        help="Async disk writer threads for .pt files (default: 16).",
    )
    parser.add_argument(
        "--include-cls-token",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prepend CLS token to each face's patch_features (default: True).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on the DINOv2 model.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    if args.resolution % 14 != 0 or args.resolution < 14:
        parser.error("--resolution must be a positive multiple of 14 for DINOv2")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if args.save_workers < 1:
        parser.error("--save-workers must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("require 0 <= --shard-index < --num-shards")
    args.scannetpp = args.dataset_layout == "scannetpp"
    return args


def load_model(args, device):
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        for module_name in tuple(sys.modules):
            if module_name == "pyarrow" or module_name.startswith("pyarrow."):
                sys.modules.pop(module_name, None)
        sys.modules["pyarrow"] = None
    from transformers import AutoImageProcessor, AutoModel

    options = dict(local_files_only=args.local_files_only)
    if args.cache_dir is not None and args.cache_dir.is_dir():
        options["cache_dir"] = str(args.cache_dir)
    processor = AutoImageProcessor.from_pretrained(args.model, **options)
    model = AutoModel.from_pretrained(args.model, **options)
    if model.config.model_type != "dinov2":
        raise ValueError(f"Expected a dinov2 model, got {model.config.model_type!r}")
    if model.config.patch_size != 14:
        raise ValueError(f"Expected patch_size=14, got {model.config.patch_size}")
    if model.config.hidden_size != 1024:
        raise ValueError(f"Expected hidden_size=1024, got {model.config.hidden_size}")
    model = model.to(device=device, dtype=torch.float32).eval()
    if args.compile:
        model = torch.compile(model)
    return model, processor


def _has_six_faces(cube_dir: Path) -> bool:
    return all((cube_dir / f"{i:04d}.jpg").is_file() for i in range(NUM_FACES))


def build_jobs(args):
    if not args.cubemap_root.is_dir():
        raise FileNotFoundError(args.cubemap_root)
    suffix = f"_cube_{int(args.fov)}"
    jobs = []

    if args.dataset_layout == "scannetpp":
        if args.split_list is not None:
            entries = json.loads(args.split_list.read_text())
            for entry in entries:
                scene, frame_text = entry.split()
                frame_int = int(frame_text)
                cube_dir = (
                    args.cubemap_root
                    / scene
                    / "panocam"
                    / "images"
                    / f"{frame_int}{suffix}"
                )
                mask_dir = (
                    args.cubemap_root
                    / scene
                    / "panocam"
                    / "anon_mask"
                    / f"{frame_int}{suffix}"
                )
                if not _has_six_faces(cube_dir):
                    raise FileNotFoundError(f"Incomplete ScanNet++ cubemap: {cube_dir}")
                out_path = args.output_root / scene / f"{frame_int:05d}.pt"
                jobs.append((cube_dir, mask_dir, out_path))
        else:
            for cube_dir in sorted(args.cubemap_root.glob(f"*/panocam/images/*{suffix}")):
                if not cube_dir.is_dir() or not _has_six_faces(cube_dir):
                    continue
                stem = cube_dir.name[: -len(suffix)]
                if not stem.isdigit():
                    continue
                scene = cube_dir.parents[2].name
                frame_int = int(stem)
                mask_dir = cube_dir.parents[1] / "anon_mask" / cube_dir.name
                out_path = args.output_root / scene / f"{frame_int:05d}.pt"
                jobs.append((cube_dir, mask_dir, out_path))

    elif args.dataset_layout == "sage10k":
        if args.split_list is not None:
            entries = json.loads(args.split_list.read_text())
            for entry in entries:
                scene, frame_text = entry.split()
                frame_int = int(frame_text)
                stem = f"{scene}_panorama_{frame_int:03d}"
                cube_dir = args.cubemap_root / scene / f"{stem}{suffix}"
                if not _has_six_faces(cube_dir):
                    raise FileNotFoundError(f"Incomplete SAGE-10K cubemap: {cube_dir}")
                out_path = args.output_root / scene / f"{stem}.pt"
                jobs.append((cube_dir, None, out_path))
        else:
            for cube_dir in sorted(args.cubemap_root.glob(f"*/*_panorama_*{suffix}")):
                if not cube_dir.is_dir() or not _has_six_faces(cube_dir):
                    continue
                stem = cube_dir.name[: -len(suffix)]
                scene = cube_dir.parent.name
                out_path = args.output_root / scene / f"{stem}.pt"
                jobs.append((cube_dir, None, out_path))

    elif args.dataset_layout == "3dfront":
        if args.split_list is not None:
            entries = json.loads(args.split_list.read_text())
            for entry in entries:
                sample = parse_panorama_sample(entry)
                room = Path(sample.room)
                stem = f"{room.name}_panorama_{sample.frame:03d}"
                cube_dir = args.cubemap_root / room / f"{stem}{suffix}"
                if not _has_six_faces(cube_dir):
                    raise FileNotFoundError(f"Incomplete 3D-FRONT cubemap: {cube_dir}")
                out_path = args.output_root / room / f"{sample.frame:05d}.pt"
                jobs.append((cube_dir, None, out_path))
        else:
            for cube_dir in sorted(args.cubemap_root.glob(f"*/*/*_panorama_*{suffix}")):
                if not cube_dir.is_dir() or not _has_six_faces(cube_dir):
                    continue
                stem = cube_dir.name[: -len(suffix)]
                marker = "_panorama_"
                if marker not in stem:
                    continue
                frame_text = stem.rsplit(marker, 1)[-1]
                if not frame_text.isdigit():
                    continue
                frame_int = int(frame_text)
                rel_room = cube_dir.parent.relative_to(args.cubemap_root)
                out_path = args.output_root / rel_room / f"{frame_int:05d}.pt"
                jobs.append((cube_dir, None, out_path))

    if args.limit is not None:
        jobs = jobs[: args.limit]
    return jobs[args.shard_index :: args.num_shards]


def _save_atomic(output_path: Path, payload: dict):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main():
    args = parse_args()
    jobs = build_jobs(args)
    pending = [job for job in jobs if args.overwrite or not job[2].is_file()]
    print(
        f"[{args.dataset_layout}] {len(jobs)} cubemaps selected; {len(pending)} to extract "
        f"(res={args.resolution}, batch_size={args.batch_size} panos = {args.batch_size * NUM_FACES} faces, "
        f"workers={args.num_workers}, save_workers={args.save_workers})",
        flush=True,
    )
    if not pending:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, processor = load_model(args, device)
    model_cfg = getattr(model, "_orig_mod", model).config
    patch_size = int(model_cfg.patch_size)
    grid_side = args.resolution // patch_size
    grid = [grid_side, grid_side]
    patch_start = 1 + getattr(model_cfg, "num_register_tokens", 0)
    expected_tokens = grid_side * grid_side + (1 if args.include_cls_token else 0)
    model_commit = getattr(model_cfg, "_commit_hash", None)

    resample = getattr(processor, "resample", Image.Resampling.BICUBIC)
    image_mean = list(processor.image_mean)
    image_std = list(processor.image_std)
    mean_t = torch.tensor(image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    if args.num_workers > 0:
        loader_kwargs.update(prefetch_factor=4, persistent_workers=True)

    loader = DataLoader(
        CubemapPreprocessDataset(
            pending,
            scannetpp=args.scannetpp,
        ),
        **loader_kwargs,
    )

    total = len(pending)
    completed = 0
    start_time = time.monotonic()
    last_report = start_time
    max_pending_saves = max(args.batch_size * 4, 256)
    save_futures: deque[concurrent.futures.Future] = deque()

    preprocessing_desc = (
        "apply_anon_mask_then_resize_per_face" if args.scannetpp else "resize_per_face"
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.save_workers) as save_pool:
        with torch.inference_mode():
            for indices, faces_u8, original_sizes, masked_pixel_counts in loader:
                bsz = faces_u8.shape[0]
                src_h, src_w = faces_u8.shape[-2], faces_u8.shape[-1]
                flat = faces_u8.view(bsz * NUM_FACES, 3, src_h, src_w).to(device, non_blocking=True)
                if src_h != args.resolution or src_w != args.resolution:
                    flat = tvF.resize(
                        flat,
                        [args.resolution, args.resolution],
                        interpolation=tvF.InterpolationMode.BICUBIC,
                        antialias=True,
                    )
                pixels = flat.to(torch.float32)
                pixels.mul_(1.0 / 255.0).sub_(mean_t).div_(std_t)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden = model(pixel_values=pixels, return_dict=True).last_hidden_state
                cls_tokens = hidden[:, 0].view(bsz, NUM_FACES, -1)
                patch_tokens = hidden[:, patch_start:].view(bsz, NUM_FACES, grid_side * grid_side, -1)
                if args.include_cls_token:
                    out_tokens = torch.cat((cls_tokens.unsqueeze(2), patch_tokens), dim=2)
                else:
                    out_tokens = patch_tokens

                if out_tokens.shape[2] != expected_tokens:
                    raise RuntimeError(
                        f"Unexpected token count {out_tokens.shape[2]} != {expected_tokens}"
                    )

                out_tokens_cpu = out_tokens.to(torch.float16).cpu()
                cls_tokens_cpu = cls_tokens.to(torch.float16).cpu()

                for b_idx, (job_idx, orig_sz, masked_cnts) in enumerate(
                    zip(
                        indices.tolist(),
                        original_sizes.tolist(),
                        masked_pixel_counts.tolist(),
                    )
                ):
                    cube_dir, mask_dir, out_path = pending[job_idx]
                    payload = {
                        "patch_features": out_tokens_cpu[b_idx].clone(),
                        "cls_features": cls_tokens_cpu[b_idx].clone(),
                        "num_faces": NUM_FACES,
                        "face_indices": list(range(NUM_FACES)),
                        "grid_size": grid,
                        "patch_size": patch_size,
                        "includes_cls_token": args.include_cls_token,
                        "projection": "cubemap",
                        "fov": float(args.fov),
                        "dataset_layout": args.dataset_layout,
                        "original_size": orig_sz,
                        "input_size": [args.resolution, args.resolution],
                        "anonymization_mask": str(mask_dir) if args.scannetpp else None,
                        "masked_pixels": masked_cnts,
                        "masked_color_rgb": [0, 0, 0] if args.scannetpp else None,
                        "preprocessing": preprocessing_desc,
                        "normalization_mean": image_mean,
                        "normalization_std": image_std,
                        "source": str(cube_dir),
                        "model": args.model,
                        "revision": "main",
                        "model_commit": model_commit,
                        "inference_dtype": INFERENCE_DTYPE,
                    }
                    if args.include_cls_token:
                        payload["cls_token_index"] = 0

                    save_futures.append(save_pool.submit(_save_atomic, out_path, payload))
                    while len(save_futures) >= max_pending_saves:
                        save_futures.popleft().result()
                        completed += 1

                now = time.monotonic()
                if now - last_report >= 10.0:
                    while save_futures and save_futures[0].done():
                        save_futures.popleft().result()
                        completed += 1
                    elapsed = max(now - start_time, 1e-6)
                    rate = completed / elapsed
                    eta = (total - completed) / rate if rate > 0 else 0.0
                    print(
                        f"[{args.dataset_layout}] [{completed}/{total}] "
                        f"rate={rate:.1f} panos/s ({rate * NUM_FACES:.0f} faces/s) "
                        f"in_flight_saves={len(save_futures)} eta={eta:.0f}s",
                        flush=True,
                    )
                    last_report = now

        while save_futures:
            save_futures.popleft().result()
            completed += 1

    elapsed = max(time.monotonic() - start_time, 1e-6)
    print(
        f"[{args.dataset_layout}] Done: {completed}/{total} cubemaps in {elapsed:.1f}s "
        f"({completed / elapsed:.1f} panos/s, {completed * NUM_FACES / elapsed:.0f} faces/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

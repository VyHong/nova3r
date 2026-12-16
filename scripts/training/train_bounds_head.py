#!/usr/bin/env python3
"""Train SceneBoundsHead online with PyTorch Lightning using 1-step DiT clean-latent predictions."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nova3r.flow_matching.solver import ODESolver
from nova3r.heads.hunyuan_model.autoencoders.bounds_head import (
    SceneBoundsHead,
    bounds_iou_and_giou_3d,
    bounds_loss,
    pad_bounds,
    unpad_stored_bounds,
)
from nova3r.heads.hunyuan_model.autoencoders.model import ShapeVAEDecoder
from nova3r.heads.pts3d_decoder.latent_flowm_decoder import (
    predict_clean_linear_path_latents,
    resolve_precomputed_gt_latents,
)
from nova3r.models.hy3dshape.models.denoisers.hunyuandit import HunYuanDiTVelocityWrapper
from nova3r.utils.three_d_front import parse_panorama_sample
from scripts.inference.demo_nova3r import load_model
from training.mesh2sdf.data.sdf_dataset_mixin import SDFDatasetMixin
from training.mesh2sdf.shape_vae import checkpoint_state, select_vae_state


def load_frozen_decoder(config_path: str, vae_ckpt: str, device: torch.device) -> ShapeVAEDecoder:
    """Load frozen ShapeVAEDecoder in bfloat16 (also imported by eval scripts)."""
    root_cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(root_cfg)
    vae_params = OmegaConf.to_container(root_cfg.experiment.vae.params, resolve=True)
    decoder = ShapeVAEDecoder(**vae_params)
    state = select_vae_state(checkpoint_state(Path(vae_ckpt)), decoder)
    decoder.load_state_dict(state, strict=True)
    decoder.to(device=device, dtype=torch.bfloat16).eval()
    for param in decoder.parameters():
        param.requires_grad_(False)
    return decoder


def select_scene_balanced(entries: List[str], count: int, dataset: str) -> List[str]:
    """Select up to ``count`` entries with round-robin diversity across scenes/rooms.

    When ``count <= 0``, returns all entries unchanged.
    """
    if count <= 0 or count >= len(entries):
        return list(entries)
    groups: Dict[str, List[str]] = {}
    for entry in entries:
        key = parse_panorama_sample(entry).room if dataset == "3dfront" else entry.split()[0]
        groups.setdefault(key, []).append(entry)
    ordered: List[str] = []
    max_len = max(len(items) for items in groups.values())
    for idx in range(max_len):
        for items in groups.values():
            if idx < len(items):
                ordered.append(items[idx])
                if len(ordered) >= count:
                    return ordered
    return ordered


def resolve_sample_paths(dataset: str, entry: str, params: dict) -> Tuple[str, Path, Path, Path]:
    """Return ``(sample_id, image_feat_path, vis_latent_path, gt_latent_path)``."""
    img_root = Path(params["image_feature_root"])
    vis_root = Path(params["visible_geometry_latent_root"])
    gt_root = Path(params["gt_latent_root"])
    if dataset == "3dfront":
        parsed = parse_panorama_sample(entry)
        rel_dir = Path(parsed.room)
        frame_str = f"{parsed.frame:05d}"
        sample_id = f"3dfront:{parsed.room}:{frame_str}"
        img_path = img_root / rel_dir / f"{frame_str}.pt"
    elif dataset == "sage10k":
        scene, frame = entry.split()
        frame_int = int(frame)
        rel_dir = Path(scene)
        frame_str = f"{frame_int:05d}"
        sample_id = f"{dataset}:{scene}:{frame_str}"
        img_path = img_root / rel_dir / f"{scene}_panorama_{frame_int:03d}.pt"
    else:
        scene, frame = entry.split()
        rel_dir = Path(scene)
        frame_str = f"{int(frame):05d}"
        sample_id = f"{dataset}:{scene}:{frame_str}"
        img_path = img_root / rel_dir / f"{frame_str}.pt"

    vis_path = vis_root / rel_dir / f"{frame_str}.pt"
    gt_path = gt_root / rel_dir / f"{frame_str}_before_sampling.pt"
    return sample_id, img_path, vis_path, gt_path


def build_records(
    cfg,
    split_specs: Dict[str, Tuple[str, int]],
    *,
    verify_files: bool = False,
) -> List[dict]:
    """Build lightweight sample records from the experiment config without caching latents."""
    records: List[dict] = []
    for ds_key, (split_group, count) in split_specs.items():
        if count == -1:
            continue
        params = OmegaConf.to_container(cfg.data[split_group][ds_key].params, resolve=True)
        entries = json.loads(Path(params["list_path"]).read_text())
        chosen = select_scene_balanced(entries, count, ds_key)
        kept = 0
        for entry in chosen:
            sample_id, img_path, vis_path, gt_path = resolve_sample_paths(ds_key, entry, params)
            if verify_files and not (img_path.is_file() and vis_path.is_file() and gt_path.is_file()):
                continue
            records.append(
                {
                    "sample_id": sample_id,
                    "dataset": ds_key,
                    "img_path": str(img_path),
                    "vis_path": str(vis_path),
                    "gt_path": str(gt_path),
                }
            )
            kept += 1
        print(f"Prepared {kept}/{len(chosen)} samples for {split_group}.{ds_key}", flush=True)
    return records


class OnlineDiTConditioningDataset(Dataset):
    """Loads DINOv2 tokens, visible latents, GT posterior, and exact unpadded GT bounds on the fly."""

    def __init__(self, records: List[dict], *, load_gt_posterior: bool = True, max_retries: int = 8):
        self.records = records
        self.load_gt_posterior = bool(load_gt_posterior)
        self.max_retries = max(1, int(max_retries))

    def __len__(self) -> int:
        return len(self.records)

    def _load_one(self, idx: int) -> dict:
        rec = self.records[idx]
        img_ckpt = torch.load(rec["img_path"], map_location="cpu", weights_only=True)
        feat_dict = SDFDatasetMixin._load_panorama_image_features(img_ckpt, Path(rec["img_path"]))
        tokens = feat_dict["image_features"]
        grid_size = feat_dict["image_feature_grid_size"]
        backbone = feat_dict["image_feature_backbone"].to(torch.long)
        includes_cls = feat_dict["image_features_include_cls"]

        vis_ckpt = torch.load(rec["vis_path"], map_location="cpu", weights_only=True)
        vis_latent = vis_ckpt.get("latent") if isinstance(vis_ckpt, dict) else vis_ckpt
        vis_latent = SDFDatasetMixin._validate_single_latent(
            vis_latent, Path(rec["vis_path"]), "visible geometry latent"
        )

        gt_path = Path(rec["gt_path"])
        gt_ckpt = torch.load(gt_path, map_location="cpu", weights_only=True)
        raw_bounds = torch.as_tensor(gt_ckpt["bounds"], dtype=torch.float32).reshape(6)
        unpadded_bounds = unpad_stored_bounds(raw_bounds, stored_padding=0.1)

        sample = {
            "index": idx,
            "sample_id": rec["sample_id"],
            "dataset": rec["dataset"],
            "tokens": tokens.to(torch.bfloat16),
            "vis_latent": vis_latent.to(torch.bfloat16),
            "gt_bounds": unpadded_bounds,
            "grid_size": grid_size,
            "backbone": backbone,
            "includes_cls": includes_cls,
        }
        if self.load_gt_posterior:
            sample["gt_latent_posterior_mean"] = SDFDatasetMixin._validate_single_latent(
                gt_ckpt.get("posterior_mean"), gt_path, "posterior_mean"
            ).to(torch.bfloat16)
            sample["gt_latent_posterior_logvar"] = SDFDatasetMixin._validate_single_latent(
                gt_ckpt.get("posterior_logvar"), gt_path, "posterior_logvar"
            ).to(torch.bfloat16)
        return sample

    def __getitem__(self, idx: int) -> dict:
        n = len(self.records)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            cur = (idx + attempt * 997) % n
            try:
                return self._load_one(cur)
            except (FileNotFoundError, OSError, KeyError, RuntimeError, ValueError) as exc:
                last_err = exc
        raise RuntimeError(f"Failed to load sample after {self.max_retries} attempts (idx={idx})") from last_err


class OnlineBoundsDataModule(pl.LightningDataModule):
    """Lightning DataModule serving full balanced train splits and scene-balanced val splits."""

    def __init__(
        self,
        *,
        config_path: str,
        batch_size: int = 160,
        val_batch_size: int = 160,
        num_workers: int = 16,
        max_train_per_dataset: int = 0,
        val_sage10k: int = 80,
        val_scannetpp: int = 80,
        balanced_datasets: bool = True,
    ):
        super().__init__()
        self.config_path = config_path
        self.batch_size = int(batch_size)
        self.val_batch_size = int(val_batch_size)
        self.num_workers = int(num_workers)
        self.max_train_per_dataset = int(max_train_per_dataset)
        self.val_sage10k = int(val_sage10k)
        self.val_scannetpp = int(val_scannetpp)
        self.balanced_datasets = bool(balanced_datasets)
        self.train_records: List[dict] = []
        self.val_records: List[dict] = []

    def setup(self, stage: Optional[str] = None) -> None:
        if self.train_records and self.val_records:
            return
        root_cfg = OmegaConf.load(self.config_path)
        OmegaConf.resolve(root_cfg)

        if stage in (None, "fit"):
            self.train_records = build_records(
                root_cfg,
                {
                    "3dfront": ("train_datasets", self.max_train_per_dataset),
                    "sage10k": ("train_datasets", self.max_train_per_dataset),
                },
                verify_files=False,
            )
            self.train_dataset = OnlineDiTConditioningDataset(self.train_records, load_gt_posterior=True)

        if stage in (None, "fit", "validate"):
            self.val_records = build_records(
                root_cfg,
                {
                    "sage10k": ("val_datasets", self.val_sage10k),
                    "scannetpp": ("val_datasets", self.val_scannetpp),
                },
                verify_files=True,
            )
            self.val_dataset = OnlineDiTConditioningDataset(self.val_records, load_gt_posterior=False)

    def train_dataloader(self) -> DataLoader:
        sampler = None
        shuffle = True
        if self.balanced_datasets and self.train_records:
            counts: Dict[str, int] = {}
            for rec in self.train_records:
                counts[rec["dataset"]] = counts.get(rec["dataset"], 0) + 1
            if len(counts) > 1:
                weights = torch.tensor(
                    [1.0 / counts[rec["dataset"]] for rec in self.train_records],
                    dtype=torch.double,
                )
                sampler = WeightedRandomSampler(weights, num_samples=len(self.train_records), replacement=True)
                shuffle = False

        loader_kwargs = {}
        if self.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            **loader_kwargs,
        )

    def val_dataloader(self) -> DataLoader:
        loader_kwargs = {}
        if self.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            **loader_kwargs,
        )


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    paddings: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20),
) -> Dict[str, float]:
    """Compute AABB accuracy, 3D IoU/GIoU, and padded-box coverage metrics."""
    pred_f = pred.float()
    target_f = target.float()
    iou, giou = bounds_iou_and_giou_3d(pred_f, target_f)
    pred_center = 0.5 * (pred_f[:, :3] + pred_f[:, 3:])
    tgt_center = 0.5 * (target_f[:, :3] + target_f[:, 3:])
    pred_half = 0.5 * (pred_f[:, 3:] - pred_f[:, :3])
    tgt_half = 0.5 * (target_f[:, 3:] - target_f[:, :3])

    metrics: Dict[str, float] = {
        "count": int(pred_f.shape[0]),
        "l1": float((pred_f - target_f).abs().mean().item()),
        "l1_median": float((pred_f - target_f).abs().mean(dim=-1).median().item()),
        "max_face_err_mean": float((pred_f - target_f).abs().amax(dim=-1).mean().item()),
        "center_l1": float((pred_center - tgt_center).abs().mean().item()),
        "half_extent_l1": float((pred_half - tgt_half).abs().mean().item()),
        "iou_3d": float(iou.mean().item()),
        "iou_3d_median": float(iou.median().item()),
        "giou_3d": float(giou.mean().item()),
    }
    tgt_sides = (target_f[:, 3:] - target_f[:, :3]).clamp_min(1e-6)
    tgt_vol = tgt_sides[:, 0] * tgt_sides[:, 1] * tgt_sides[:, 2]

    for pad in paddings:
        padded = pad_bounds(pred_f, padding=pad)
        inter_lo = torch.maximum(padded[:, :3], target_f[:, :3])
        inter_hi = torch.minimum(padded[:, 3:], target_f[:, 3:])
        inter_sides = (inter_hi - inter_lo).clamp_min(0.0)
        inter_vol = inter_sides[:, 0] * inter_sides[:, 1] * inter_sides[:, 2]
        gt_vol_covered = inter_vol / tgt_vol
        fully_covered = ((padded[:, :3] <= target_f[:, :3]) & (padded[:, 3:] >= target_f[:, 3:])).all(dim=-1)
        pad_sides = (padded[:, 3:] - padded[:, :3]).clamp_min(1e-6)
        pad_vol = pad_sides[:, 0] * pad_sides[:, 1] * pad_sides[:, 2]
        tag = f"pad{int(round(pad * 100)):02d}"
        metrics[f"{tag}_gt_vol_outside"] = float((1.0 - gt_vol_covered).mean().item())
        metrics[f"{tag}_full_box_cov"] = float(fully_covered.float().mean().item())
        metrics[f"{tag}_vol_ratio"] = float((pad_vol / tgt_vol).mean().item())
    return metrics


class BoundsHeadLightningModule(pl.LightningModule):
    """Online PyTorch Lightning module for SceneBoundsHead.

    Training uses a single frozen HunYuanDiT velocity pass per batch:
        x_t = t * x_1 + (1 - t) * x_0,   x_1_hat = (x_t + (1 - t) * v_pred) / latent_scale_factor
    decoded online through frozen ShapeVAEDecoder.
    Validation uses true multi-step CFG Euler ODE sampling (cached in host RAM after epoch 0).
    """

    def __init__(
        self,
        *,
        dit_model: torch.nn.Module,
        vae_decoder: ShapeVAEDecoder,
        bounds_head: SceneBoundsHead,
        output_dir: Path,
        t_min: float = 0.5,
        t_max: float = 1.0,
        sample_posterior: bool = True,
        val_steps: int = 50,
        val_guidance_scale: float = 5.0,
        decode_batch_size: int = 64,
        lr: float = 5e-4,
        min_lr: float = 1e-5,
        weight_decay: float = 1e-2,
        warmup_steps: int = 50,
        total_steps: int = 2650,
        giou_weight: float = 0.5,
        smooth_l1_beta: float = 0.05,
        under_coverage_weight: float = 0.0,
        token_dropout: float = 0.05,
        cache_val_in_ram: bool = True,
        val_seed: int = 100042,
        log_print_every_n_steps: int = 20,
        train_args: Optional[dict] = None,
    ):
        super().__init__()
        if not (0.0 <= t_min <= t_max <= 1.0):
            raise ValueError(f"Expected 0 <= t_min <= t_max <= 1, got [{t_min}, {t_max}]")
        self.strict_loading = False

        self.dit_model = dit_model
        self.vae_decoder = vae_decoder
        self.bounds_head = bounds_head
        self._freeze_generators()

        self._velocity_wrapper = HunYuanDiTVelocityWrapper(self.dit_model)
        self._ode_solver = ODESolver(velocity_model=self._velocity_wrapper)

        self.output_dir = Path(output_dir)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.sample_posterior = bool(sample_posterior)
        self.val_steps = int(val_steps)
        self.val_guidance_scale = float(val_guidance_scale)
        self.decode_batch_size = int(decode_batch_size)
        self.lr = float(lr)
        self.min_lr = float(min_lr)
        self.weight_decay = float(weight_decay)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = max(1, int(total_steps))
        self.giou_weight = float(giou_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.under_coverage_weight = float(under_coverage_weight)
        self.token_dropout = float(token_dropout)
        self.cache_val_in_ram = bool(cache_val_in_ram)
        self.val_seed = int(val_seed)
        self.log_print_every_n_steps = max(1, int(log_print_every_n_steps))
        self.train_args = dict(train_args or {})

        self._val_ram_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, List[str]]] = {}
        self._val_outputs: List[Tuple[torch.Tensor, torch.Tensor, List[str]]] = []
        self.best_val_iou = -float("inf")
        self.best_val_report: Optional[dict] = None

    def _freeze_generators(self) -> None:
        self.dit_model.eval()
        for param in self.dit_model.parameters():
            param.requires_grad_(False)
        self.vae_decoder.eval()
        for param in self.vae_decoder.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.dit_model.eval()
        self.vae_decoder.eval()
        return self

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        # Keep Lightning checkpoints lightweight (~8 MB) by stripping frozen DiT + VAE weights.
        state_dict = checkpoint.get("state_dict")
        if isinstance(state_dict, dict):
            checkpoint["state_dict"] = {
                k: v for k, v in state_dict.items() if k.startswith("bounds_head.")
            }
        checkpoint["bounds_head_config"] = self.bounds_head.config
        checkpoint["best_val_iou"] = self.best_val_iou

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.best_val_iou = float(checkpoint.get("best_val_iou", -float("inf")))

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.bounds_head.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        def lr_lambda(step_idx: int) -> float:
            if self.warmup_steps > 0 and step_idx < self.warmup_steps:
                return float(step_idx + 1) / float(self.warmup_steps)
            progress = min(
                1.0,
                float(step_idx - self.warmup_steps)
                / float(max(self.total_steps - self.warmup_steps, 1)),
            )
            min_ratio = self.min_lr / max(self.lr, 1e-12)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    @torch.no_grad()
    def _decode_chunked(self, raw_latents: torch.Tensor) -> torch.Tensor:
        """Pass ``[B, N, C]`` raw latents through frozen ``ShapeVAEDecoder.decode()`` in chunks."""
        chunks = []
        bs = raw_latents.shape[0]
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            for start in range(0, bs, self.decode_batch_size):
                chunk = raw_latents[start : start + self.decode_batch_size]
                chunks.append(self.vae_decoder.decode(chunk).to(dtype=torch.bfloat16))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _one_step_clean_decoded_latents(self, batch: dict) -> Tuple[torch.Tensor, float]:
        """Single frozen DiT velocity pass -> clean latent estimate -> frozen ShapeVAE decode."""
        device = self.device
        tokens = batch["tokens"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        vis = batch["vis_latent"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        bs = tokens.shape[0]
        grid_size = tuple(int(v) for v in batch["grid_size"][0].tolist())
        backbone = int(batch["backbone"][0].item())
        includes_cls = bool(batch["includes_cls"][0].item())

        gt_latents = resolve_precomputed_gt_latents(
            batch,
            expected_shape=(self.dit_model.input_size, self.dit_model.in_channels),
            device=device,
            dtype=torch.bfloat16,
            sample_posterior=self.sample_posterior,
        )
        if gt_latents is None:
            raise ValueError("Training batch is missing gt_latent_posterior_mean/logvar")
        gt_latents = gt_latents * self.dit_model.latent_scale_factor

        x_0 = torch.randn_like(gt_latents)
        t = self.t_min + (self.t_max - self.t_min) * torch.rand((bs,), device=device, dtype=torch.float32)
        t_view = t.reshape(bs, 1, 1).to(dtype=gt_latents.dtype)
        x_t = t_view * gt_latents + (1.0 - t_view) * x_0

        contexts = {
            "main": tokens,
            "backbone": backbone,
            "grid_size": grid_size,
            "includes_cls_token": includes_cls,
        }
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            v_pred = self.dit_model(
                x_t,
                t.to(dtype=x_t.dtype),
                contexts,
                visible_geometry_latents=vis,
            )
            pred_clean = predict_clean_linear_path_latents(x_t, v_pred, t.to(dtype=x_t.dtype))
            raw_latents = (pred_clean / self.dit_model.latent_scale_factor).to(dtype=torch.bfloat16)

        decoded = self._decode_chunked(raw_latents)
        return decoded, float(t.mean().item())

    @torch.no_grad()
    def _ode_decoded_latents(self, batch: dict, *, steps: int, deterministic_seed: int) -> torch.Tensor:
        """Full multi-step CFG Euler ODE sampling + frozen ShapeVAE decode for true test-time val."""
        device = self.device
        tokens = batch["tokens"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        vis = batch["vis_latent"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        grid_size = tuple(int(v) for v in batch["grid_size"][0].tolist())
        backbone = int(batch["backbone"][0].item())
        includes_cls = bool(batch["includes_cls"][0].item())

        noises = []
        for global_idx in batch["index"].tolist():
            gen = torch.Generator(device=device).manual_seed(deterministic_seed + int(global_idx))
            noises.append(
                torch.randn(
                    (1, self.dit_model.input_size, self.dit_model.in_channels),
                    device=device,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
            )
        noise = torch.cat(noises, dim=0)
        contexts = {
            "main": tokens,
            "backbone": backbone,
            "grid_size": grid_size,
            "includes_cls_token": includes_cls,
        }
        time_grid = torch.tensor([0.0, 1.0], device=device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            raw_latents = self._ode_solver.sample(
                x_init=noise,
                time_grid=time_grid,
                method="euler",
                step_size=1.0 / float(steps),
                return_intermediates=False,
                contexts=contexts,
                visible_geometry_latents=vis,
                guidance_scale=self.val_guidance_scale,
            )
            raw_latents = (raw_latents / self.dit_model.latent_scale_factor).to(dtype=torch.bfloat16)

        return self._decode_chunked(raw_latents)

    def _apply_token_dropout(self, latents: torch.Tensor) -> torch.Tensor:
        if self.token_dropout <= 0.0:
            return latents
        keep_n = max(1, int(round(latents.shape[1] * (1.0 - self.token_dropout))))
        perm = torch.randperm(latents.shape[1], device=latents.device)[:keep_n]
        return latents[:, perm, :]

    def training_step(self, batch: dict, batch_idx: int):
        t0 = time.perf_counter()
        decoded, mean_t = self._one_step_clean_decoded_latents(batch)
        gen_seconds = time.perf_counter() - t0
        gt_bounds = batch["gt_bounds"].to(device=self.device, dtype=torch.float32, non_blocking=True)
        bs = decoded.shape[0]

        decoded_in = self._apply_token_dropout(decoded)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            pred = self.bounds_head(decoded_in)
        loss, details = bounds_loss(
            pred,
            gt_bounds,
            giou_weight=self.giou_weight,
            smooth_l1_beta=self.smooth_l1_beta,
            under_coverage_weight=self.under_coverage_weight,
        )

        self.log_dict(
            {
                "train/loss": details["loss"],
                "train/coord_loss": details["coord_loss"],
                "train/giou_loss": details["giou_loss"],
                "train/under_loss": details["under_loss"],
                "train/l1": details["l1"],
                "train/center_l1": details["center_l1"],
                "train/half_extent_l1": details["half_extent_l1"],
                "train/iou_3d": details["iou_3d"],
                "train/giou_3d": details["giou_3d"],
                "train/mean_t": mean_t,
                "train/step_gen_seconds": float(gen_seconds),
            },
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            batch_size=bs,
        )

        if batch_idx == 0 or (batch_idx + 1) % self.log_print_every_n_steps == 0:
            print(
                f"[epoch {self.current_epoch:02d} | batch {batch_idx+1:04d} | step {self.global_step:05d}] "
                f"gen={gen_seconds:.1f}s ({bs/max(gen_seconds,1e-6):.1f} scenes/s) | "
                f"loss={details['loss']:.4f} IoU={details['iou_3d']*100:.2f}% L1={details['l1']:.4f}",
                flush=True,
            )
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_outputs.clear()

    def validation_step(self, batch: dict, batch_idx: int):
        if self.cache_val_in_ram and batch_idx in self._val_ram_cache:
            decoded_cpu, gt_cpu, datasets = self._val_ram_cache[batch_idx]
            decoded = decoded_cpu.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            gt_bounds = gt_cpu
        else:
            t0 = time.perf_counter()
            decoded = self._ode_decoded_latents(
                batch,
                steps=self.val_steps,
                deterministic_seed=self.val_seed,
            )
            gt_bounds = batch["gt_bounds"].detach().cpu().float()
            datasets = list(batch["dataset"])
            print(
                f"[VAL batch {batch_idx}] generated {decoded.shape[0]} ODE latents "
                f"({self.val_steps} steps, CFG {self.val_guidance_scale}) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if self.cache_val_in_ram:
                self._val_ram_cache[batch_idx] = (decoded.detach().cpu(), gt_bounds, datasets)

        preds = []
        for start in range(0, decoded.shape[0], self.decode_batch_size):
            chunk = decoded[start : start + self.decode_batch_size]
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                preds.append(self.bounds_head(chunk).float().cpu())
        self._val_outputs.append((torch.cat(preds, dim=0), gt_bounds, datasets))

    def on_validation_epoch_end(self) -> None:
        if not self._val_outputs:
            return
        all_preds = torch.cat([x[0] for x in self._val_outputs], dim=0)
        all_gt = torch.cat([x[1] for x in self._val_outputs], dim=0)
        all_ds: List[str] = []
        for _, _, ds_list in self._val_outputs:
            all_ds.extend(ds_list)

        val_loss_t, _ = bounds_loss(
            all_preds,
            all_gt,
            giou_weight=self.giou_weight,
            smooth_l1_beta=self.smooth_l1_beta,
            under_coverage_weight=self.under_coverage_weight,
        )
        report: Dict[str, dict] = {"overall": compute_metrics(all_preds, all_gt)}
        for ds in sorted(set(all_ds)):
            mask = torch.tensor([d == ds for d in all_ds], dtype=torch.bool)
            report[ds] = compute_metrics(all_preds[mask], all_gt[mask])

        ov = report["overall"]
        metrics_to_log: Dict[str, float] = {
            "val/loss": float(val_loss_t.item()),
            "val/iou_3d": ov["iou_3d"],
            "val/iou_3d_median": ov["iou_3d_median"],
            "val/giou_3d": ov["giou_3d"],
            "val/l1": ov["l1"],
            "val/l1_median": ov["l1_median"],
            "val/center_l1": ov["center_l1"],
            "val/half_extent_l1": ov["half_extent_l1"],
            "val/pad10_gt_vol_outside": ov["pad10_gt_vol_outside"],
            "val/pad10_full_box_cov": ov["pad10_full_box_cov"],
            "val/pad10_vol_ratio": ov["pad10_vol_ratio"],
        }
        for ds, ds_m in report.items():
            if ds == "overall":
                continue
            metrics_to_log[f"val_{ds}/iou_3d"] = ds_m["iou_3d"]
            metrics_to_log[f"val_{ds}/giou_3d"] = ds_m["giou_3d"]
            metrics_to_log[f"val_{ds}/l1"] = ds_m["l1"]
            metrics_to_log[f"val_{ds}/pad10_gt_vol_outside"] = ds_m["pad10_gt_vol_outside"]
        self.log_dict(metrics_to_log, on_step=False, on_epoch=True, prog_bar=False)

        ds_str = " | ".join(
            f"{k}: IoU={report[k]['iou_3d']*100:.2f}% L1={report[k]['l1']:.4f}"
            for k in sorted(report)
            if k != "overall"
        )
        print(
            f"[VAL epoch {self.current_epoch:02d} | step {self.global_step:05d}] "
            f"overall IoU={ov['iou_3d']*100:.2f}% L1={ov['l1']:.4f} "
            f"pad10_out={ov['pad10_gt_vol_outside']*100:.2f}% | {ds_str}",
            flush=True,
        )

        if not self.trainer.sanity_checking and ov["iou_3d"] > self.best_val_iou:
            self.best_val_iou = ov["iou_3d"]
            self.best_val_report = report
            self.output_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt_path = self.output_dir / "best_bounds_head.ckpt"
            payload = {
                "config": self.bounds_head.config,
                "state_dict": {k: v.detach().cpu() for k, v in self.bounds_head.state_dict().items()},
                "epoch": int(self.current_epoch),
                "global_step": int(self.global_step),
                "train_args": self.train_args,
                "val_report": report,
            }
            tmp_ckpt = best_ckpt_path.with_suffix(".tmp")
            torch.save(payload, tmp_ckpt)
            tmp_ckpt.replace(best_ckpt_path)

            summary = {
                "best_epoch": int(self.current_epoch),
                "best_global_step": int(self.global_step),
                "best_val_iou_3d": float(self.best_val_iou),
                "num_params": sum(p.numel() for p in self.bounds_head.parameters()),
                "best_val_report": report,
                "checkpoint": str(best_ckpt_path.resolve()),
            }
            (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(
                f"Saved new best SceneBoundsHead -> {best_ckpt_path} "
                f"(val 3D IoU={self.best_val_iou*100:.2f}%)",
                flush=True,
            )


def parse_args(argv: Optional[Sequence[str]] = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="checkpoints/hunyuan_dit/config_hunyuandit_panorama_visible_latent.yaml")
    p.add_argument("--dit-ckpt", default="exp_output/hunyuandit_panorama/checkpoints/epoch=09-val_loss=1.4962.ckpt")
    p.add_argument("--vae-ckpt", default="exp_output/hunyuan_vae/checkpoints/last.ckpt")
    p.add_argument("--output-dir", type=Path, default=Path("exp_output/hunyuan_bounds_head/run_onestep_v1"))
    p.add_argument("--resume-ckpt", type=Path, default=None, help="Optional Lightning checkpoint to resume from")

    # Online 1-step training & ODE validation controls
    p.add_argument("--batch-size", type=int, default=160, help="Training batch size (H200 sweet spot: 160)")
    p.add_argument("--val-batch-size", type=int, default=160, help="Validation batch size")
    p.add_argument("--decode-batch-size", type=int, default=64, help="Chunk size for ShapeVAEDecoder.decode()")
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--t-min", type=float, default=0.5, help="Minimum flow timestep t for 1-step clean-latent prediction")
    p.add_argument("--t-max", type=float, default=1.0, help="Maximum flow timestep t for 1-step clean-latent prediction")
    p.add_argument("--sample-posterior", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--val-steps", type=int, default=50, help="Euler ODE steps for held-out validation")
    p.add_argument("--val-guidance-scale", type=float, default=5.0, help="CFG scale for held-out validation")
    p.add_argument("--max-train-per-dataset", type=int, default=0, help="0 uses all train scenes (~84.7k total)")
    p.add_argument("--val-sage10k", type=int, default=80)
    p.add_argument("--val-scannetpp", type=int, default=80)
    p.add_argument("--balanced-datasets", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache-val-in-ram", action=argparse.BooleanOptionalAction, default=True,
                   help="Cache deterministic frozen-DiT val latents in host RAM (zero disk) after epoch 0")

    # SceneBoundsHead architecture
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-queries", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)

    # Optimization
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--giou-weight", type=float, default=0.5)
    p.add_argument("--smooth-l1-beta", type=float, default=0.05)
    p.add_argument("--under-coverage-weight", type=float, default=0.0)
    p.add_argument("--token-dropout", type=float, default=0.05)
    p.add_argument("--log-print-every-n-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for online SceneBoundsHead training")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    print(f"Loading frozen HunYuanDiT from {args.dit_ckpt}...", flush=True)
    dit_model, _ = load_model(
        ckpt_path=args.dit_ckpt,
        config_path=args.config,
        device=device,
        dtype=torch.bfloat16,
        stage="test",
        low_cpu_mem_usage=True,
    )
    print(f"Loading frozen ShapeVAEDecoder from {args.vae_ckpt}...", flush=True)
    vae_decoder = load_frozen_decoder(args.config, args.vae_ckpt, device)

    root_cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(root_cfg)
    latent_dim = int(root_cfg.experiment.vae.params.width)
    bounds_head = SceneBoundsHead(
        latent_dim=latent_dim,
        hidden_dim=args.hidden_dim,
        num_queries=args.num_queries,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    )
    num_params = sum(p.numel() for p in bounds_head.parameters())

    datamodule = OnlineBoundsDataModule(
        config_path=args.config,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        max_train_per_dataset=args.max_train_per_dataset,
        val_sage10k=args.val_sage10k,
        val_scannetpp=args.val_scannetpp,
        balanced_datasets=args.balanced_datasets,
    )
    datamodule.setup("fit")
    steps_per_epoch = math.ceil(len(datamodule.train_records) / max(args.batch_size, 1))
    total_steps = max(1, steps_per_epoch * args.epochs)
    print(
        f"SceneBoundsHead parameters: {num_params:,} ({num_params/1e6:.2f}M) | "
        f"1-step clean latent t~U[{args.t_min}, {args.t_max}] | "
        f"batch_size={args.batch_size} ({steps_per_epoch} steps/epoch x {args.epochs} epochs = {total_steps} steps)",
        flush=True,
    )

    module = BoundsHeadLightningModule(
        dit_model=dit_model,
        vae_decoder=vae_decoder,
        bounds_head=bounds_head,
        output_dir=args.output_dir,
        t_min=args.t_min,
        t_max=args.t_max,
        sample_posterior=args.sample_posterior,
        val_steps=args.val_steps,
        val_guidance_scale=args.val_guidance_scale,
        decode_batch_size=args.decode_batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        total_steps=total_steps,
        giou_weight=args.giou_weight,
        smooth_l1_beta=args.smooth_l1_beta,
        under_coverage_weight=args.under_coverage_weight,
        token_dropout=args.token_dropout,
        cache_val_in_ram=args.cache_val_in_ram,
        val_seed=args.seed + 100000,
        log_print_every_n_steps=args.log_print_every_n_steps,
        train_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )

    logger = TensorBoardLogger(save_dir=str(args.output_dir), name="bounds_head_training")
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(args.output_dir / "checkpoints"),
        filename="epoch{epoch:02d}-val_iou{val/iou_3d:.4f}",
        auto_insert_metric_name=False,
        save_top_k=3,
        save_last=True,
        save_weights_only=True,
        monitor="val/iou_3d",
        mode="max",
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        gradient_clip_val=args.grad_clip_norm,
        gradient_clip_algorithm="norm",
        logger=logger,
        callbacks=[checkpoint_cb, lr_monitor],
        check_val_every_n_epoch=1,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        enable_progress_bar=False,
    )

    trainer.fit(
        module,
        datamodule=datamodule,
        ckpt_path=str(args.resume_ckpt) if args.resume_ckpt is not None else None,
    )


if __name__ == "__main__":
    main()

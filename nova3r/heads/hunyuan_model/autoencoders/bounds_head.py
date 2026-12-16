"""Scene axis-aligned bounding-box prediction head parallel to ShapeVAE's geo_decoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_blocks import ResidualCrossAttentionBlock


def unpad_stored_bounds(bounds: torch.Tensor, stored_padding: float = 0.1) -> torch.Tensor:
    """Invert symmetric per-axis padding applied when storing GT latent bounds.

    ``surface_to_vae_latent.py`` saves ``[lower - p * extent, upper + p * extent]``
    with ``p = 0.1``, so ``padded_extent = (1 + 2 * p) * extent`` and the midpoint
    is unchanged.
    """
    if stored_padding < 0:
        raise ValueError(f"stored_padding must be non-negative, got {stored_padding!r}")
    lower = bounds[..., :3]
    upper = bounds[..., 3:]
    center = 0.5 * (lower + upper)
    half_extent = (upper - lower) / (2.0 * (1.0 + 2.0 * float(stored_padding)))
    return torch.cat([center - half_extent, center + half_extent], dim=-1)


def pad_bounds(bounds: torch.Tensor, padding: float = 0.0) -> torch.Tensor:
    """Expand an AABB ``[min_xyz, max_xyz]`` by ``padding`` of each axis extent per side."""
    if not math.isfinite(padding) or padding < 0:
        raise ValueError(f"padding must be finite and non-negative, got {padding!r}")
    if padding == 0.0:
        return bounds
    lower = bounds[..., :3]
    upper = bounds[..., 3:]
    margin = (upper - lower) * float(padding)
    return torch.cat([lower - margin, upper + margin], dim=-1)


def bounds_iou_and_giou_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample 3D IoU and Generalized IoU between AABBs ``[..., 6]``."""
    pred_lo, pred_hi = pred[..., :3].float(), pred[..., 3:].float()
    tgt_lo, tgt_hi = target[..., :3].float(), target[..., 3:].float()

    inter_lo = torch.maximum(pred_lo, tgt_lo)
    inter_hi = torch.minimum(pred_hi, tgt_hi)
    inter_sides = (inter_hi - inter_lo).clamp_min(0.0)
    inter_vol = inter_sides[..., 0] * inter_sides[..., 1] * inter_sides[..., 2]

    pred_sides = (pred_hi - pred_lo).clamp_min(0.0)
    tgt_sides = (tgt_hi - tgt_lo).clamp_min(0.0)
    pred_vol = pred_sides[..., 0] * pred_sides[..., 1] * pred_sides[..., 2]
    tgt_vol = tgt_sides[..., 0] * tgt_sides[..., 1] * tgt_sides[..., 2]
    union_vol = (pred_vol + tgt_vol - inter_vol).clamp_min(eps)
    iou = inter_vol / union_vol

    enclose_lo = torch.minimum(pred_lo, tgt_lo)
    enclose_hi = torch.maximum(pred_hi, tgt_hi)
    enclose_sides = (enclose_hi - enclose_lo).clamp_min(0.0)
    enclose_vol = (enclose_sides[..., 0] * enclose_sides[..., 1] * enclose_sides[..., 2]).clamp_min(eps)
    giou = iou - (enclose_vol - union_vol) / enclose_vol
    return iou, giou


def bounds_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    giou_weight: float = 0.5,
    smooth_l1_beta: float = 0.05,
    under_coverage_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Smooth-L1 + 3D GIoU loss (with optional under-coverage penalty)."""
    pred_f = pred.float()
    target_f = target.float()

    coord_loss = F.smooth_l1_loss(pred_f, target_f, beta=smooth_l1_beta)
    iou, giou = bounds_iou_and_giou_3d(pred_f, target_f)
    giou_loss = (1.0 - giou).mean()
    total = coord_loss + float(giou_weight) * giou_loss

    under_lower = F.relu(pred_f[..., :3] - target_f[..., :3])
    under_upper = F.relu(target_f[..., 3:] - pred_f[..., 3:])
    under_loss = 0.5 * (under_lower.mean() + under_upper.mean())
    if under_coverage_weight > 0.0:
        total = total + float(under_coverage_weight) * under_loss

    with torch.no_grad():
        l1_error = (pred_f - target_f).abs().mean()
        pred_center = 0.5 * (pred_f[..., :3] + pred_f[..., 3:])
        tgt_center = 0.5 * (target_f[..., :3] + target_f[..., 3:])
        pred_half = 0.5 * (pred_f[..., 3:] - pred_f[..., :3])
        tgt_half = 0.5 * (target_f[..., 3:] - target_f[..., :3])
        details = {
            "loss": float(total.item()),
            "coord_loss": float(coord_loss.item()),
            "giou_loss": float(giou_loss.item()),
            "under_loss": float(under_loss.item()),
            "l1": float(l1_error.item()),
            "center_l1": float((pred_center - tgt_center).abs().mean().item()),
            "half_extent_l1": float((pred_half - tgt_half).abs().mean().item()),
            "iou_3d": float(iou.mean().item()),
            "giou_3d": float(giou.mean().item()),
        }
    return total, details


class SceneBoundsHead(nn.Module):
    """Predict normalized scene AABB ``[min_x, min_y, min_z, max_x, max_y, max_z]``.

    Sits parallel to ``ShapeVAE.geo_decoder`` and attends over the decoded ShapeVAE
    latent sequence ``[B, N, latent_dim]`` with a small set of learned queries.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1024,
        hidden_dim: int = 256,
        num_queries: int = 8,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_expand_ratio: int = 4,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        dropout: float = 0.0,
        min_half_extent: float = 1e-3,
    ):
        super().__init__()
        if min(latent_dim, hidden_dim, num_queries, num_layers, num_heads) < 1:
            raise ValueError("SceneBoundsHead dimensions must all be positive")
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        if min_half_extent <= 0:
            raise ValueError(f"min_half_extent must be positive, got {min_half_extent!r}")

        self.config = {
            "latent_dim": int(latent_dim),
            "hidden_dim": int(hidden_dim),
            "num_queries": int(num_queries),
            "num_layers": int(num_layers),
            "num_heads": int(num_heads),
            "mlp_expand_ratio": int(mlp_expand_ratio),
            "qkv_bias": bool(qkv_bias),
            "qk_norm": bool(qk_norm),
            "dropout": float(dropout),
            "min_half_extent": float(min_half_extent),
        }
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.min_half_extent = float(min_half_extent)

        self.queries = nn.Parameter(torch.empty(1, self.num_queries, self.hidden_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.blocks = nn.ModuleList(
            [
                ResidualCrossAttentionBlock(
                    width=self.hidden_dim,
                    data_width=self.latent_dim,
                    heads=int(num_heads),
                    mlp_expand_ratio=int(mlp_expand_ratio),
                    qkv_bias=bool(qkv_bias),
                    qk_norm=bool(qk_norm),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.ln_post = nn.LayerNorm(self.hidden_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(self.num_queries * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity(),
            nn.Linear(self.hidden_dim, 6),
        )
        # Initialize near a neutral [-0.8, 0.8]^3 box: center ~ 0, softplus(0.2) ~ 0.80.
        nn.init.zeros_(self.output_mlp[-1].weight)
        with torch.no_grad():
            self.output_mlp[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.2, 0.2, 0.2]))

    def forward(self, latents: torch.Tensor, padding: float = 0.0) -> torch.Tensor:
        """Predict ``[B, 6]`` AABB ``[min_x, min_y, min_z, max_x, max_y, max_z]``."""
        if latents.ndim != 3:
            raise ValueError(f"Expected decoded latents of shape [B, N, D], got {tuple(latents.shape)}")
        if latents.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent feature width {self.latent_dim}, got {latents.shape[-1]}"
            )
        param_dtype = self.queries.dtype
        data = latents.to(dtype=param_dtype)
        x = self.queries.expand(data.shape[0], -1, -1)
        for block in self.blocks:
            x = block(x, data)
        x = self.ln_post(x).reshape(data.shape[0], -1)
        raw = self.output_mlp(x).float()
        center = raw[:, :3]
        half_extents = F.softplus(raw[:, 3:]) + self.min_half_extent
        bounds = torch.cat([center - half_extents, center + half_extents], dim=-1)
        return pad_bounds(bounds, padding=padding)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        *,
        map_location: Union[str, torch.device] = "cpu",
    ) -> "SceneBoundsHead":
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(
                f"Invalid SceneBoundsHead checkpoint {ckpt_path}; expected dict with 'config' and 'state_dict'"
            )
        config = payload.get("config") or payload.get("bounds_head_config")
        if config is None:
            raise ValueError(
                f"Invalid SceneBoundsHead checkpoint {ckpt_path}; expected 'config' or 'bounds_head_config'"
            )
        state_dict = payload["state_dict"]
        if state_dict and all(k.startswith("bounds_head.") for k in state_dict):
            state_dict = {k[len("bounds_head.") :]: v for k, v in state_dict.items()}
        head = cls(**config)
        head.load_state_dict(state_dict, strict=True)
        return head

# Open Source Model Licensed under the Apache License Version 2.0
# and Other Licenses of the Third-Party Components therein:
# The below Model in this distribution may have been modified by THL A29 Limited
# ("Tencent Modifications"). All Tencent Modifications are Copyright (C) 2024 THL A29 Limited.

# Copyright (C) 2024 THL A29 Limited, a Tencent company.  All rights reserved.
# The below software and/or models in this distribution may have been
# modified by THL A29 Limited ("Tencent Modifications").
# All Tencent Modifications are Copyright (C) THL A29 Limited.

# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

from functools import lru_cache
import os
import yaml
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .moe_layers import MoEBlock
from ...utils import logger, synchronize_timer, smart_load_model

from nova3r.heads.pts3d_decoder.latent_flowm_decoder import (
    flow_matching_losses,
    resolve_precomputed_gt_latents,
    sample_linear_flow_path,
)
from nova3r.flow_matching.solver import ODESolver


class HunYuanDiTVelocityWrapper(nn.Module):
    """Adapt the official denoiser API to ``ODESolver.forward(x, t)``."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        x,
        t,
        contexts,
        visible_geometry_latents=None,
        guidance_scale=1.0,
        **kwargs,
    ):
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        elif t.ndim == 1 and t.shape[0] == 1 and x.shape[0] != 1:
            t = t.expand(x.shape[0])
        return self.model.forward_with_cfg(
            x,
            t,
            contexts,
            visible_geometry_latents=visible_geometry_latents,
            guidance_scale=guidance_scale,
            **kwargs,
        )


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


PLUCKER_COORDINATE_FRAMES = ("opencv", "hunyuan")
PLUCKER_PATCH_POOLING_MODES = ("none", "cubemap", "all")
CUBEMAP_CLS_PLUCKER_MODES = ("mean", "zero")

# Exact world-to-face rotation matrices matching scripts/data/cubemap/generate.py
# (OpenCV panorama frame: +X right, +Y down, +Z forward; faces 0..5 = +X, -X, +Y, -Y, +Z, -Z).
CUBEMAP_FACE_ROTATIONS = (
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
)


def _normalize_plucker_coordinate_frame(coordinate_frame: str) -> str:
    frame = str(coordinate_frame).lower()
    if frame not in PLUCKER_COORDINATE_FRAMES:
        raise ValueError(
            f"plucker_coordinate_frame must be 'opencv' or 'hunyuan', got {coordinate_frame!r}"
        )
    return frame


def _normalize_plucker_patch_pooling(patch_pooling) -> str:
    if isinstance(patch_pooling, bool):
        return "all" if patch_pooling else "none"
    mode = str(patch_pooling).lower()
    if mode not in PLUCKER_PATCH_POOLING_MODES:
        raise ValueError(
            "plucker_patch_pooling must be 'none', 'cubemap', 'all', or a bool, "
            f"got {patch_pooling!r}"
        )
    return mode


def _normalize_cubemap_cls_plucker_mode(cls_mode: str) -> str:
    mode = str(cls_mode).lower()
    if mode not in CUBEMAP_CLS_PLUCKER_MODES:
        raise ValueError(
            f"cubemap_cls_plucker_mode must be 'mean' or 'zero', got {cls_mode!r}"
        )
    return mode


def _apply_plucker_coordinate_frame(plucker_rays: torch.Tensor, coordinate_frame: str = "opencv") -> torch.Tensor:
    frame = _normalize_plucker_coordinate_frame(coordinate_frame)
    if frame == "hunyuan":
        # Rotate OpenCV (x, y, z) -> Hunyuan (x, -y, -z) (+Y up, -Z forward).
        # Applies identically to both moment (o x d) and direction (d) since diag(1, -1, -1) is in SO(3).
        conversion = plucker_rays.new_tensor([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
        return plucker_rays * conversion
    return plucker_rays


@lru_cache(maxsize=32)
def _make_equirectangular_plucker_grid_cached(
    image_height: int,
    image_width: int,
    patch_size: int,
    frame: str,
) -> torch.Tensor:
    u = (torch.arange(image_width, dtype=torch.float32) + 0.5) / image_width
    v = (torch.arange(image_height, dtype=torch.float32) + 0.5) / image_height
    latitude, longitude = torch.meshgrid(
        (v - 0.5) * torch.pi,
        (u - 0.5) * (2.0 * torch.pi),
        indexing="ij",
    )
    cos_latitude = torch.cos(latitude)
    directions = torch.stack(
        (
            torch.sin(longitude) * cos_latitude,
            torch.sin(latitude),
            torch.cos(longitude) * cos_latitude,
        ),
        dim=0,
    )
    # All panorama rays share the camera-local origin o=(0,0,0), hence o x d=0.
    pixel_plucker = torch.cat((torch.zeros_like(directions), directions), dim=0)
    if patch_size > 1:
        pooled = F.avg_pool2d(
            pixel_plucker.unsqueeze(0),
            kernel_size=patch_size,
            stride=patch_size,
        )
        rays = pooled.squeeze(0).permute(1, 2, 0).reshape(-1, 6).contiguous()
    else:
        rays = pixel_plucker.permute(1, 2, 0).reshape(-1, 6).contiguous()
    return _apply_plucker_coordinate_frame(rays, frame)


def make_equirectangular_plucker_grid(image_size, patch_size, coordinate_frame: str = "opencv"):
    """Create average-pooled camera-local ``(o x d, d)`` panorama rays."""
    frame = _normalize_plucker_coordinate_frame(coordinate_frame)
    image_height, image_width = (int(value) for value in image_size)
    patch_size = int(patch_size)
    if min(image_height, image_width, patch_size) < 1:
        raise ValueError("Panorama image and patch dimensions must be positive")
    if image_height % patch_size or image_width % patch_size:
        raise ValueError(f"Panorama size {(image_height, image_width)} is not divisible by " f"patch size {patch_size}")
    return _make_equirectangular_plucker_grid_cached(image_height, image_width, patch_size, frame).clone()


@lru_cache(maxsize=32)
def _make_cubemap_plucker_grid_cached(
    face_height: int,
    face_width: int,
    patch_size: int,
    faces: tuple[int, ...],
    fov: float,
    includes_cls: bool,
    frame: str,
    cls_mode: str,
) -> torch.Tensor:
    half_tan = math.tan(math.radians(fov) * 0.5)
    u = (torch.arange(face_width, dtype=torch.float32) + 0.5) / face_width
    v = (torch.arange(face_height, dtype=torch.float32) + 0.5) / face_height
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    rays_cam = torch.stack(
        ((2.0 * uu - 1.0) * half_tan, (2.0 * vv - 1.0) * half_tan, torch.ones_like(uu)),
        dim=-1,
    )

    per_face_rays = []
    zero_cls = torch.zeros(1, 6, dtype=torch.float32)
    for face_idx in faces:
        rot = torch.tensor(CUBEMAP_FACE_ROTATIONS[face_idx], dtype=torch.float32)
        # Extrinsic R maps panorama -> face camera; R^T maps face camera -> panorama.
        directions = torch.matmul(rays_cam, rot)
        directions = directions / torch.linalg.norm(directions, dim=-1, keepdim=True)
        pixel_plucker = torch.cat((torch.zeros_like(directions), directions), dim=-1)
        if patch_size > 1:
            pooled = F.avg_pool2d(
                pixel_plucker.permute(2, 0, 1).unsqueeze(0),
                kernel_size=patch_size,
                stride=patch_size,
            )
            face_rays = pooled.squeeze(0).permute(1, 2, 0).reshape(-1, 6)
        else:
            face_rays = pixel_plucker.reshape(-1, 6)
        face_rays = _apply_plucker_coordinate_frame(face_rays, frame)
        if includes_cls:
            if cls_mode == "mean":
                # Average all rays on this face so each face's CLS token carries its
                # face-specific directional Plucker ray (distinct across faces and
                # distinct in magnitude from unit patch rays).
                cls_ray = face_rays.mean(dim=0, keepdim=True)
            else:
                cls_ray = zero_cls
            face_rays = torch.cat((cls_ray, face_rays), dim=0)
        per_face_rays.append(face_rays)

    return torch.cat(per_face_rays, dim=0).contiguous()


def make_cubemap_plucker_grid(
    face_image_size,
    patch_size: int = 1,
    face_indices=(0, 1, 2, 3, 4, 5),
    fov: float = 90.0,
    includes_cls: bool = False,
    coordinate_frame: str = "opencv",
    cls_mode: str = "mean",
):
    """Create average-pooled camera-local ``(o x d, d)`` Plucker rays for cubemap faces.

    Faces match ``scripts/data/cubemap/generate.py``:
    ``0:+X (right), 1:-X (left), 2:+Y (down), 3:-Y (up), 4:+Z (front), 5:-Z (back)``
    in the OpenCV panorama frame. Setting ``coordinate_frame='hunyuan'`` rotates rays
    to ``(x, -y, -z)`` (+Y up, -Z forward), matching ``geometry_coordinate_frame='hunyuan'``.
    When ``includes_cls=True`` and ``cls_mode='mean'`` (default), each face's CLS token
    receives the mean Plucker ray over that face so every face CLS token is distinct;
    ``cls_mode='zero'`` prepends a neutral zero ray.
    """
    frame = _normalize_plucker_coordinate_frame(coordinate_frame)
    cls_mode = _normalize_cubemap_cls_plucker_mode(cls_mode)
    face_height, face_width = (int(value) for value in face_image_size)
    patch_size = int(patch_size)
    fov = float(fov)
    if min(face_height, face_width, patch_size) < 1:
        raise ValueError("Cubemap face and patch dimensions must be positive")
    if face_height % patch_size or face_width % patch_size:
        raise ValueError(
            f"Cubemap face size {(face_height, face_width)} is not divisible by patch size {patch_size}"
        )
    if not math.isfinite(fov) or not (0.0 < fov < 180.0):
        raise ValueError(f"Cubemap FOV must lie in (0, 180), got {fov!r}")
    faces = tuple(int(face) for face in face_indices)
    if not faces or any(face < 0 or face >= len(CUBEMAP_FACE_ROTATIONS) for face in faces):
        raise ValueError(f"Invalid cubemap face_indices: {face_indices!r}")

    return _make_cubemap_plucker_grid_cached(
        face_height,
        face_width,
        patch_size,
        faces,
        fov,
        bool(includes_cls),
        frame,
        cls_mode,
    ).clone()


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    return np.concatenate([emb_sin, emb_cos], axis=1)


class Timesteps(nn.Module):
    def __init__(self, num_channels: int, downscale_freq_shift: float = 0.0, scale: int = 1, max_period: int = 10000):
        super().__init__()
        self.num_channels = num_channels
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale
        self.max_period = max_period

    def forward(self, timesteps):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
        embedding_dim = self.num_channels
        half_dim = embedding_dim // 2
        exponent = -math.log(self.max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = self.scale * emb
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256, cond_proj_dim=None, out_size=None):
        super().__init__()
        if out_size is None:
            out_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, frequency_embedding_size, bias=True),
            nn.GELU(),
            nn.Linear(frequency_embedding_size, out_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

        if cond_proj_dim is not None:
            self.cond_proj = nn.Linear(cond_proj_dim, frequency_embedding_size, bias=False)

        self.time_embed = Timesteps(hidden_size)

    def forward(self, t, condition):

        t_freq = self.time_embed(t).type(self.mlp[0].weight.dtype)

        # t_freq = timestep_embedding(t, self.frequency_embedding_size).type(self.mlp[0].weight.dtype)
        if condition is not None:
            t_freq = t_freq + self.cond_proj(condition)

        t = self.mlp(t_freq)
        t = t.unsqueeze(dim=1)
        return t


class MLP(nn.Module):
    def __init__(self, *, width: int):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


class CrossAttention(nn.Module):
    def __init__(
        self,
        qdim,
        kdim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
        with_decoupled_ca=False,
        decoupled_ca_dim=16,
        decoupled_ca_weight=1.0,
        **kwargs,
    ):
        super().__init__()
        self.qdim = qdim
        self.kdim = kdim
        self.num_heads = num_heads
        assert self.qdim % num_heads == 0, "self.qdim must be divisible by num_heads"
        self.head_dim = self.qdim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"
        self.scale = self.head_dim**-0.5

        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)

        # TODO: eps should be 1 / 65530 if using fp16
        self.q_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

        self.with_dca = with_decoupled_ca
        if self.with_dca:
            self.kv_proj_dca = nn.Linear(kdim, 2 * qdim, bias=qkv_bias)
            self.k_norm_dca = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
            self.dca_dim = decoupled_ca_dim
            self.dca_weight = decoupled_ca_weight

    def forward(self, x, y):
        """
        Parameters
        ----------
        x: torch.Tensor
            (batch, seqlen1, hidden_dim) (where hidden_dim = num heads * head dim)
        y: torch.Tensor
            (batch, seqlen2, hidden_dim2)
        freqs_cis_img: torch.Tensor
            (batch, hidden_dim // 2), RoPE for image
        """
        b, s1, c = x.shape  # [b, s1, D]

        if self.with_dca:
            token_len = y.shape[1]
            context_dca = y[:, -self.dca_dim :, :]
            kv_dca = self.kv_proj_dca(context_dca).view(b, self.dca_dim, 2, self.num_heads, self.head_dim)
            k_dca, v_dca = kv_dca.unbind(dim=2)  # [b, s, h, d]
            k_dca = self.k_norm_dca(k_dca)
            y = y[:, : (token_len - self.dca_dim), :]

        _, s2, c = y.shape  # [b, s2, 1024]
        q = self.to_q(x)
        k = self.to_k(y)
        v = self.to_v(y)

        kv = torch.cat((k, v), dim=-1)
        split_size = kv.shape[-1] // self.num_heads // 2
        kv = kv.view(1, -1, self.num_heads, split_size * 2)
        k, v = torch.split(kv, split_size, dim=-1)

        q = q.view(b, s1, self.num_heads, self.head_dim)  # [b, s1, h, d]
        k = k.view(b, s2, self.num_heads, self.head_dim)  # [b, s2, h, d]
        v = v.view(b, s2, self.num_heads, self.head_dim)  # [b, s2, h, d]

        q = self.q_norm(q)
        k = self.k_norm(k)

        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            q, k, v = map(lambda t: rearrange(t, "b n h d -> b h n d", h=self.num_heads), (q, k, v))
            context = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s1, -1)

        if self.with_dca:
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
                k_dca, v_dca = map(lambda t: rearrange(t, "b n h d -> b h n d", h=self.num_heads), (k_dca, v_dca))
                context_dca = F.scaled_dot_product_attention(q, k_dca, v_dca).transpose(1, 2).reshape(b, s1, -1)

            context = context + self.dca_weight * context_dca

        out = self.out_proj(context)  # context.reshape - B, L1, -1

        return out


class Attention(nn.Module):
    """
    We rename some layer names to align with flash attention
    """

    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        assert self.dim % num_heads == 0, "dim should be divisible by num_heads"
        self.head_dim = self.dim // num_heads
        # This assertion is aligned with flash attention
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"
        self.scale = self.head_dim**-0.5

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        # TODO: eps should be 1 / 65530 if using fp16
        self.q_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        qkv = torch.cat((q, k, v), dim=-1)
        split_size = qkv.shape[-1] // self.num_heads // 3
        qkv = qkv.view(1, -1, self.num_heads, split_size * 3)
        q, k, v = torch.split(qkv, split_size, dim=-1)

        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [b, h, s, d]
        k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [b, h, s, d]
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)  # [b, h, s, d]
        k = self.k_norm(k)  # [b, h, s, d]

        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            x = F.scaled_dot_product_attention(q, k, v)
            x = x.transpose(1, 2).reshape(B, N, -1)

        x = self.out_proj(x)
        return x


class HunYuanDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        c_emb_size,
        num_heads,
        text_states_dim=1024,
        use_flash_attn=False,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
        qk_norm_layer=nn.RMSNorm,
        with_decoupled_ca=False,
        decoupled_ca_dim=16,
        decoupled_ca_weight=1.0,
        init_scale=1.0,
        qkv_bias=True,
        skip_connection=True,
        timested_modulate=False,
        use_moe: bool = False,
        num_experts: int = 8,
        moe_top_k: int = 2,
        **kwargs,
    ):
        super().__init__()
        self.use_flash_attn = use_flash_attn
        use_ele_affine = True

        # ========================= Self-Attention =========================
        self.norm1 = norm_layer(hidden_size, elementwise_affine=use_ele_affine, eps=1e-6)
        self.attn1 = Attention(hidden_size, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, norm_layer=qk_norm_layer)

        # ========================= FFN =========================
        self.norm2 = norm_layer(hidden_size, elementwise_affine=use_ele_affine, eps=1e-6)

        # ========================= Add =========================
        # Simply use add like SDXL.
        self.timested_modulate = timested_modulate
        if self.timested_modulate:
            self.default_modulation = nn.Sequential(nn.SiLU(), nn.Linear(c_emb_size, hidden_size, bias=True))

        # ========================= Cross-Attention =========================
        self.attn2 = CrossAttention(
            hidden_size,
            text_states_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            norm_layer=qk_norm_layer,
            with_decoupled_ca=with_decoupled_ca,
            decoupled_ca_dim=decoupled_ca_dim,
            decoupled_ca_weight=decoupled_ca_weight,
            init_scale=init_scale,
        )
        self.norm3 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)

        if skip_connection:
            self.skip_norm = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
            self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        else:
            self.skip_linear = None

        self.use_moe = use_moe
        if self.use_moe:
            print("using moe")
            self.moe = MoEBlock(
                hidden_size,
                num_experts=num_experts,
                moe_top_k=moe_top_k,
                dropout=0.0,
                activation_fn="gelu",
                final_dropout=False,
                ff_inner_dim=int(hidden_size * 4.0),
                ff_bias=True,
            )
        else:
            self.mlp = MLP(width=hidden_size)

    def forward(self, x, c=None, text_states=None, skip_value=None):

        if self.skip_linear is not None:
            cat = torch.cat([skip_value, x], dim=-1)
            x = self.skip_linear(cat)
            x = self.skip_norm(x)

        # Self-Attention
        if self.timested_modulate:
            shift_msa = self.default_modulation(c).unsqueeze(dim=1)
            x = x + shift_msa

        attn_out = self.attn1(self.norm1(x))

        x = x + attn_out

        # Cross-Attention
        x = x + self.attn2(self.norm2(x), text_states)

        # FFN Layer
        mlp_inputs = self.norm3(x)

        if self.use_moe:
            x = x + self.moe(mlp_inputs)
        else:
            x = x + self.mlp(mlp_inputs)

        return x


class AttentionPool(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim + 1, embed_dim) / embed_dim**0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x, attention_mask=None):
        x = x.permute(1, 0, 2)  # NLC -> LNC
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(-1).permute(1, 0, 2)
            global_emb = (x * attention_mask).sum(dim=0) / attention_mask.sum(dim=0)
            x = torch.cat([global_emb[None,], x], dim=0)

        else:
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (L+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (L+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1],
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False,
        )
        return x.squeeze(0)


class FinalLayer(nn.Module):
    """
    The final layer of HunYuanDiT.
    """

    def __init__(self, final_hidden_size, out_channels):
        super().__init__()
        self.final_hidden_size = final_hidden_size
        self.norm_final = nn.LayerNorm(final_hidden_size, elementwise_affine=True, eps=1e-6)
        self.linear = nn.Linear(final_hidden_size, out_channels, bias=True)

    def forward(self, x):
        x = self.norm_final(x)
        x = x[:, 1:]
        x = self.linear(x)
        return x


class HunYuanDiTPlain(nn.Module):

    @classmethod
    @synchronize_timer("HunYuanDiTPlain Model Loading")
    def from_single_file(
        cls,
        ckpt_path,
        config_path,
        device="cuda",
        dtype=torch.float16,
        use_safetensors=None,
        **kwargs,
    ):
        # load config
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # load ckpt
        if use_safetensors:
            ckpt_path = ckpt_path.replace(".ckpt", ".safetensors")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Model file {ckpt_path} not found")

        logger.info(f"Loading model from {ckpt_path}")
        if use_safetensors:
            import safetensors.torch

            ckpt = safetensors.torch.load_file(ckpt_path, device="cpu")
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if "model" in ckpt:
            ckpt = ckpt["model"]
        if "model" in config:
            config = config["model"]

        model_kwargs = config["params"]
        model_kwargs.update(kwargs)

        model = cls(**model_kwargs)
        model.load_state_dict(ckpt)
        model.to(device=device, dtype=dtype)
        return model

    @classmethod
    def from_pretrained(
        cls,
        model_path,
        device="cuda",
        dtype=torch.float16,
        use_safetensors=False,
        variant="fp16",
        subfolder="hunyuan3d-dit-v2-1",
        **kwargs,
    ):
        config_path, ckpt_path = smart_load_model(model_path, subfolder=subfolder, use_safetensors=use_safetensors, variant=variant)

        return cls.from_single_file(ckpt_path, config_path, device=device, dtype=dtype, use_safetensors=use_safetensors, **kwargs)

    def __init__(
        self,
        input_size=1024,
        in_channels=4,
        hidden_size=1024,
        context_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        norm_type="layer",
        qk_norm_type="rms",
        qk_norm=False,
        text_len=257,
        with_decoupled_ca=False,
        additional_cond_hidden_state=768,
        decoupled_ca_dim=16,
        decoupled_ca_weight=1.0,
        use_pos_emb=False,
        use_attention_pooling=True,
        guidance_cond_proj_dim=None,
        qkv_bias=True,
        num_moe_layers: int = 6,
        num_experts: int = 8,
        moe_top_k: int = 2,
        visible_geometry_dim: int = 64,
        plucker_ray_dim: int = 6,
        use_panorama_plucker: bool = True,
        plucker_coordinate_frame: str = "opencv",
        plucker_patch_pooling: str = "cubemap",
        cubemap_cls_plucker_mode: str = "mean",
        panorama_input_size=(512, 1024),
        panorama_patch_size: int = 16,
        latent_scale_factor: float = 1.0240224054295846,
        latent_reconstruction_loss_weight: float = 0.1,
        sample_posterior=True,
        timestep_sampling: str = "uniform",
        timestep_mu: float = -0.8,
        timestep_sigma: float = 0.8,
        timestep_p_zero: float = 0.1,
        conditioning_drop_prob: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size
        self.depth = depth
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.num_heads = num_heads

        self.hidden_size = hidden_size
        self.norm = nn.LayerNorm if norm_type == "layer" else nn.RMSNorm
        self.qk_norm = nn.RMSNorm if qk_norm_type == "rms" else nn.LayerNorm
        self.context_dim = context_dim
        self.latent_scale_factor = float(latent_scale_factor)
        self.latent_reconstruction_loss_weight = float(latent_reconstruction_loss_weight)
        self.sample_posterior = sample_posterior
        self.conditioning_drop_prob = float(conditioning_drop_prob)
        self.timestep_sampling = str(timestep_sampling).lower()
        self.timestep_mu = float(timestep_mu)
        self.timestep_sigma = float(timestep_sigma)
        self.timestep_p_zero = float(timestep_p_zero)

        self.with_decoupled_ca = with_decoupled_ca
        self.decoupled_ca_dim = decoupled_ca_dim
        self.decoupled_ca_weight = decoupled_ca_weight
        self.use_pos_emb = use_pos_emb
        self.use_attention_pooling = use_attention_pooling
        self.guidance_cond_proj_dim = guidance_cond_proj_dim

        self.text_len = text_len

        self.x_embedder = nn.Linear(in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size, hidden_size * 4, cond_proj_dim=guidance_cond_proj_dim)

        self.context_adapter = nn.Linear(context_dim, context_dim, bias=True)
        nn.init.eye_(self.context_adapter.weight)
        nn.init.zeros_(self.context_adapter.bias)

        self.visible_geometry_embedder = nn.Linear(visible_geometry_dim, hidden_size)
        nn.init.zeros_(self.visible_geometry_embedder.weight)
        nn.init.zeros_(self.visible_geometry_embedder.bias)

        self.use_panorama_plucker = bool(use_panorama_plucker)
        self.plucker_coordinate_frame = _normalize_plucker_coordinate_frame(plucker_coordinate_frame)
        self.plucker_patch_pooling = _normalize_plucker_patch_pooling(plucker_patch_pooling)
        self.cubemap_cls_plucker_mode = _normalize_cubemap_cls_plucker_mode(cubemap_cls_plucker_mode)
        self.plucker_embedder = nn.Linear(plucker_ray_dim, context_dim)
        self.plucker_embedder.requires_grad_(self.use_panorama_plucker)
        nn.init.zeros_(self.plucker_embedder.weight)
        nn.init.zeros_(self.plucker_embedder.bias)

        self.panorama_input_size = tuple(int(value) for value in panorama_input_size)
        self.panorama_patch_size = int(panorama_patch_size)
        panorama_plucker_rays = make_equirectangular_plucker_grid(
            self.panorama_input_size,
            self.panorama_patch_size,
            coordinate_frame=self.plucker_coordinate_frame,
        )
        self.panorama_grid_size = tuple(dimension // self.panorama_patch_size for dimension in self.panorama_input_size)
        self.register_buffer(
            "panorama_plucker_rays",
            panorama_plucker_rays.unsqueeze(0),
            persistent=False,
        )
        # Will use fixed sin-cos embedding:
        if self.use_pos_emb:
            self.register_buffer("pos_embed", torch.zeros(1, input_size, hidden_size))
            pos = np.arange(self.input_size, dtype=np.float32)
            pos_embed = get_1d_sincos_pos_embed_from_grid(self.pos_embed.shape[-1], pos)
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        self.use_attention_pooling = use_attention_pooling
        if use_attention_pooling:
            self.pooler = AttentionPool(self.text_len, context_dim, num_heads=8, output_dim=1024)
            self.extra_embedder = nn.Sequential(
                nn.Linear(1024, hidden_size * 4),
                nn.SiLU(),
                nn.Linear(hidden_size * 4, hidden_size, bias=True),
            )

        if with_decoupled_ca:
            self.additional_cond_hidden_state = additional_cond_hidden_state
            self.additional_cond_proj = nn.Sequential(
                nn.Linear(additional_cond_hidden_state, hidden_size * 4),
                nn.SiLU(),
                nn.Linear(hidden_size * 4, 1024, bias=True),
            )

        # HUnYuanDiT Blocks
        self.blocks = nn.ModuleList(
            [
                HunYuanDiTBlock(
                    hidden_size=hidden_size,
                    c_emb_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    text_states_dim=context_dim,
                    qk_norm=qk_norm,
                    norm_layer=self.norm,
                    qk_norm_layer=self.qk_norm,
                    skip_connection=layer > depth // 2,
                    with_decoupled_ca=with_decoupled_ca,
                    decoupled_ca_dim=decoupled_ca_dim,
                    decoupled_ca_weight=decoupled_ca_weight,
                    qkv_bias=qkv_bias,
                    use_moe=True if depth - layer <= num_moe_layers else False,
                    num_experts=num_experts,
                    moe_top_k=moe_top_k,
                )
                for layer in range(depth)
            ]
        )
        self.depth = depth

        self.final_layer = FinalLayer(hidden_size, self.out_channels)

    def load_state_dict(self, state_dict, strict=True, assign=False, **kwargs):
        """Accept a public checkpoint that predates visible-geometry conditioning."""
        # ``demo_nova3r.load_model`` forwards component-loading options to model
        # classes that need them. They do not apply to this standalone denoiser.
        for key in ("aggregator_ckpt", "vae_ckpt", "dit_ckpt", "stage"):
            kwargs.pop(key, None)
        if kwargs:
            raise TypeError("Unexpected load_state_dict options: " f"{', '.join(sorted(kwargs))}")
        extension_keys = {
            "context_adapter.weight",
            "context_adapter.bias",
            "visible_geometry_embedder.weight",
            "visible_geometry_embedder.bias",
            "plucker_embedder.weight",
            "plucker_embedder.bias",
        }
        has_extension_weights = extension_keys.issubset(state_dict)
        if has_extension_weights:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        unexpected = set(result.unexpected_keys)
        missing = set(result.missing_keys)
        disallowed_missing = missing - extension_keys
        if strict and (disallowed_missing or unexpected):
            raise RuntimeError("Checkpoint mismatch: missing keys " f"{sorted(disallowed_missing)}, unexpected keys {sorted(unexpected)}")
        return result

    def forward(
        self,
        x,
        t,
        contexts,
        visible_geometry_latents=None,
        conditioning_drop_mask=None,
        **kwargs,
    ):
        """Predict flow velocity for ShapeVAE latent tokens.

        This deliberately retains Tencent's public ``(x, t, contexts)`` API so
        released checkpoints and pipelines remain usable. ``x`` is
        ``[B, input_size, in_channels]``, ``t`` is ``[B]``, and
        ``contexts['main']`` is ``[B, N_context, context_dim]``.
        """
        if isinstance(contexts, torch.Tensor):
            contexts = {"main": contexts}

        # A shared per-example mask removes every conditioning modality. Apply
        # it after projections so their biases and spatial rays cannot leak
        # conditioning into unconditional examples. An explicit mask also lets
        # inference request the same null condition used during CFG training.
        if conditioning_drop_mask is None:
            conditioning_drop_mask = (
                torch.rand(x.shape[0], device=x.device) < self.conditioning_drop_prob
                if self.training and self.conditioning_drop_prob > 0
                else torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
            )
        conditioning_drop_mask = torch.as_tensor(
            conditioning_drop_mask, device=x.device, dtype=torch.bool
        )
        if conditioning_drop_mask.shape != (x.shape[0],):
            raise ValueError("conditioning_drop_mask must have shape [B]")
        drop_mask = conditioning_drop_mask[:, None, None]

        cond = contexts["main"]
        backbone = self._uniform_context_value(
            contexts.get("backbone"), "DINO backbone", default=2
        )
        if backbone == 3:
            cond = self.context_adapter(cond)
        elif backbone != 2:
            raise ValueError(f"Unsupported DINO backbone version: {backbone}")

        proj = contexts.get("projection")
        projection = (
            {"equirectangular": 0, "cubemap": 1}.get(proj.lower(), -1)
            if isinstance(proj, str)
            else self._uniform_context_value(proj, "image feature projection", default=0)
        )
        if projection not in (0, 1):
            raise ValueError(f"Unsupported image feature projection: {proj!r}")

        is_cubemap = projection == 1
        face_indices = self._uniform_face_indices(contexts.get("face_indices")) if is_cubemap else None
        num_faces = len(face_indices) if is_cubemap else 1
        grid_size = (
            self._uniform_grid_size(contexts.get("grid_size"), cond.shape[1], num_faces=num_faces)
            if is_cubemap
            else self._uniform_grid_size(contexts.get("grid_size"), cond.shape[1])
        )
        grid_tokens = grid_size[0] * grid_size[1]
        includes_cls = bool(
            self._uniform_context_value(
                contexts.get("includes_cls_token"),
                "CLS-token flag",
                default=cond.shape[1] == num_faces * (grid_tokens + 1),
            )
        )
        if cond.shape[1] != num_faces * (grid_tokens + int(includes_cls)):
            raise ValueError(
                f"Condition token count {cond.shape[1]} does not match "
                f"num_faces={num_faces}, grid_size={grid_size}, includes_cls_token={includes_cls}"
            )

        if self.use_panorama_plucker:
            plucker_frame = getattr(self, "plucker_coordinate_frame", "opencv")
            pooling = getattr(self, "plucker_patch_pooling", "cubemap")
            use_pooling = pooling == "all" or (is_cubemap and pooling == "cubemap")
            patch_size = (
                self._uniform_context_value(
                    contexts.get("patch_size"),
                    "image feature patch size",
                    default=14 if backbone == 2 else 16,
                )
                if use_pooling
                else 1
            )
            if patch_size < 1:
                raise ValueError(f"Invalid image feature patch_size: {patch_size}")
            image_size = (grid_size[0] * patch_size, grid_size[1] * patch_size)

            if is_cubemap:
                fov = self._uniform_float_context_value(contexts.get("fov"), "cubemap FOV", default=90.0)
                plucker_rays = make_cubemap_plucker_grid(
                    image_size,
                    patch_size,
                    face_indices=face_indices,
                    fov=fov,
                    includes_cls=includes_cls,
                    coordinate_frame=plucker_frame,
                    cls_mode=getattr(self, "cubemap_cls_plucker_mode", "mean"),
                )
            else:
                plucker_rays = make_equirectangular_plucker_grid(
                    image_size, patch_size, coordinate_frame=plucker_frame
                )
                if includes_cls:
                    # CLS has no spatial ray; prepend a neutral zero ray to keep patch tokens aligned.
                    plucker_rays = torch.cat((plucker_rays.new_zeros(1, plucker_rays.shape[-1]), plucker_rays))
            cond = cond + self.plucker_embedder(
                plucker_rays.unsqueeze(0).to(device=cond.device, dtype=cond.dtype)
            )
        cond = cond.masked_fill(drop_mask, 0)

        t = self.t_embedder(t, condition=kwargs.get("guidance_cond"))
        x = self.x_embedder(x)

        if visible_geometry_latents is not None:
            visible_geometry_latents = visible_geometry_latents.to(device=x.device, dtype=x.dtype)
            visible_condition = self.visible_geometry_embedder(visible_geometry_latents)
            x = x + visible_condition.masked_fill(drop_mask, 0)

        if self.use_pos_emb:
            pos_embed = self.pos_embed.to(x.dtype)
            x = x + pos_embed

        if self.use_attention_pooling:
            extra_vec = self.pooler(cond, None)
            c = t + self.extra_embedder(extra_vec).unsqueeze(1)
        else:
            c = t

        if self.with_decoupled_ca:
            additional_cond = self.additional_cond_proj(contexts["additional"])
            additional_cond = additional_cond.masked_fill(drop_mask, 0)
            cond = torch.cat([cond, additional_cond], dim=1)

        x = torch.cat([c, x], dim=1)

        skip_value_list = []
        for layer, block in enumerate(self.blocks):
            skip_value = None if layer <= self.depth // 2 else skip_value_list.pop()
            x = block(x, c, cond, skip_value=skip_value)
            if layer < self.depth // 2:
                skip_value_list.append(x)

        x = self.final_layer(x)
        return x

    def forward_with_cfg(
        self,
        x,
        t,
        contexts,
        visible_geometry_latents=None,
        guidance_scale=1.0,
        **kwargs,
    ):
        """Predict ``uncond + scale * (cond - uncond)`` flow velocity.

        Scale 1 uses only the conditional prediction; scale 0 uses only the
        unconditional prediction. The null branch drops image features,
        spatial rays, and visible geometry using the training dropout mask.
        Call in eval mode for inference. Branches run sequentially to limit
        peak memory, and both return the original batch shape.
        """
        guidance_scale = float(guidance_scale)
        if not math.isfinite(guidance_scale):
            raise ValueError("guidance_scale must be finite")
        if "conditioning_drop_mask" in kwargs:
            raise ValueError("forward_with_cfg controls conditioning_drop_mask")
        drop_mask = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
        if guidance_scale != 0.0:
            conditional = self(
                x, t, contexts,
                visible_geometry_latents=visible_geometry_latents,
                conditioning_drop_mask=drop_mask,
                **kwargs,
            )
            if guidance_scale == 1.0:
                return conditional
        unconditional = self(
            x, t, contexts,
            visible_geometry_latents=visible_geometry_latents,
            conditioning_drop_mask=~drop_mask,
            **kwargs,
        )
        if guidance_scale == 0.0:
            return unconditional
        return unconditional + guidance_scale * (conditional - unconditional)

    @staticmethod
    def _uniform_context_value(value, description, default):
        if value is None:
            return default
        values = torch.as_tensor(value).detach().cpu().reshape(-1).unique()
        if values.numel() != 1:
            raise ValueError(f"A batch cannot mix different {description} values")
        return int(values.item())

    @staticmethod
    def _uniform_float_context_value(value, description, default):
        if value is None:
            return float(default)
        values = torch.as_tensor(value, dtype=torch.float32).detach().cpu().reshape(-1)
        if values.numel() == 0:
            return float(default)
        first = float(values[0].item())
        if not torch.allclose(values, values.new_full(values.shape, first), atol=1e-4, rtol=0.0):
            raise ValueError(f"A batch cannot mix different {description} values")
        return first

    @staticmethod
    def _uniform_face_indices(value, default=(0, 1, 2, 3, 4, 5)):
        if value is None:
            return tuple(default)
        tensor = torch.as_tensor(value, dtype=torch.long).detach().cpu()
        if tensor.ndim == 1:
            faces = tuple(int(item) for item in tensor.tolist())
        elif tensor.ndim == 2:
            unique_rows = tensor.unique(dim=0)
            if unique_rows.shape[0] != 1:
                raise ValueError("A batch cannot mix different cubemap face_indices orderings")
            faces = tuple(int(item) for item in unique_rows[0].tolist())
        else:
            raise ValueError(f"Expected 1D or 2D cubemap face_indices, got shape {tuple(tensor.shape)}")
        if not faces or any(face < 0 or face >= len(CUBEMAP_FACE_ROTATIONS) for face in faces):
            raise ValueError(f"Invalid cubemap face_indices: {faces!r}")
        return faces

    def _uniform_grid_size(self, value, token_count, *, num_faces=None):
        if value is not None:
            grids = torch.as_tensor(value).detach().cpu().reshape(-1, 2).unique(dim=0)
            if grids.shape[0] != 1:
                raise ValueError("A batch cannot mix panorama feature grid sizes")
            grid_size = tuple(int(item) for item in grids[0].tolist())
            if min(grid_size) < 1:
                raise ValueError(f"Invalid panorama feature grid size: {grid_size}")
            return grid_size
        if num_faces is not None:
            if token_count % num_faces != 0:
                raise ValueError(
                    f"Cubemap token count {token_count} is not divisible by num_faces={num_faces}"
                )
            per_face = token_count // num_faces
            for candidate in (per_face - 1, per_face):
                side = math.isqrt(max(candidate, 0))
                if side > 0 and side * side == candidate:
                    return side, side
            raise ValueError(
                f"Cannot infer square cubemap face grid_size from token_count={token_count}, "
                f"num_faces={num_faces}"
            )
        if token_count in {
            self.panorama_grid_size[0] * self.panorama_grid_size[1],
            self.panorama_grid_size[0] * self.panorama_grid_size[1] + 1,
        }:
            return self.panorama_grid_size
        patch_tokens = token_count - 1
        height = math.isqrt(max(patch_tokens // 2, 0))
        if height > 0 and height * height * 2 == patch_tokens:
            return height, height * 2
        raise ValueError(
            "Missing image_feature_grid_size metadata for condition tokens that "
            "do not match the configured panorama grid"
        )

    def _prepare_lightning_batch(self, batch, deterministic_seed):
        latent_parameter = self.x_embedder.weight

        # load or compute gt_latents
        gt_latents = resolve_precomputed_gt_latents(
            batch,
            expected_shape=(self.input_size, self.in_channels),
            device=latent_parameter.device,
            dtype=latent_parameter.dtype,
            sample_posterior=self.sample_posterior,
            deterministic_seed=deterministic_seed,
        )
        if gt_latents is None:
            raise ValueError("HunYuanDiTPlain training requires precomputed gt_latents or " "gt_latent_posterior_mean/logvar")

        tokens = batch["image_features"]
        if tokens.ndim != 3 or tokens.shape[-1] != self.context_dim:
            raise ValueError(f"Expected image_features [B, N, {self.context_dim}], got " f"{tuple(tokens.shape)}")
        tokens = tokens.to(
            device=latent_parameter.device,
            dtype=latent_parameter.dtype,
            non_blocking=True,
        ).contiguous()

        visible_geometry_latents = batch.get("visible_geometry_latents")
        if visible_geometry_latents is not None:
            visible_geometry_latents = visible_geometry_latents.to(
                device=latent_parameter.device,
                dtype=latent_parameter.dtype,
                non_blocking=True,
            ).contiguous()

        gt_latents = gt_latents.to(
            device=latent_parameter.device,
            dtype=latent_parameter.dtype,
            non_blocking=True,
        ).contiguous()
        gt_latents = gt_latents * self.latent_scale_factor
        contexts = {
            "main": tokens,
            "backbone": batch.get("image_feature_backbone"),
            "grid_size": batch.get("image_feature_grid_size"),
            "patch_size": batch.get("image_feature_patch_size"),
            "includes_cls_token": batch.get("image_features_include_cls"),
            "projection": batch.get("image_feature_projection"),
            "face_indices": batch.get("image_feature_face_indices"),
            "fov": batch.get("image_feature_fov"),
        }
        return contexts, gt_latents, visible_geometry_latents

    def _reconstruct_lightning_latents(
        self,
        contexts,
        gt_latents,
        visible_geometry_latents,
        guidance_scale=1.0,
    ):
        steps = getattr(self, "flow_matching_steps", 100)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("flow_matching_steps must be a positive integer")
        with torch.no_grad():
            wrapped_vf = HunYuanDiTVelocityWrapper(self)
            wrapped_vf.eval()

            noise_generator = torch.Generator(device=gt_latents.device)
            noise_generator.manual_seed(42)
            x_init = torch.randn_like(gt_latents, generator=noise_generator)
            sol = ODESolver(velocity_model=wrapped_vf).sample(
                time_grid=torch.linspace(0, 1, steps + 1, device=gt_latents.device),
                x_init=x_init,
                method="euler",
                step_size=1.0 / steps,
                return_intermediates=False,
                contexts=contexts,
                visible_geometry_latents=visible_geometry_latents,
                guidance_scale=guidance_scale,
            )

        return sol / self.latent_scale_factor

    def lightning_forward(
        self,
        batch: dict,
        criterion,
        kl_weight=0.0,
        recon_latents=False,
        deterministic_seed=None,
        guidance_scale=1.0,
    ):
        (
            contexts,
            gt_latents,
            visible_geometry_latents,
        ) = self._prepare_lightning_batch(batch, deterministic_seed)

        x_t, dx_t, t = sample_linear_flow_path(
            gt_latents,
            deterministic_seed,
            timestep_sampling=self.timestep_sampling,
            timestep_mu=self.timestep_mu,
            timestep_sigma=self.timestep_sigma,
            timestep_p_zero=self.timestep_p_zero,
        )
        v_pred = self(
            x_t,
            t,
            contexts,
            visible_geometry_latents=visible_geometry_latents,
        )
        loss, velocity_loss, reconstruction_loss, pred_latents = flow_matching_losses(
            v_pred,
            dx_t,
            x_t,
            t,
            gt_latents,
            self.latent_reconstruction_loss_weight,
        )

        # Preserve per-sample errors so the Lightning module can aggregate
        # validation metrics by timestep bucket. Keep these detached: they are
        # diagnostics and must not retain the training graph.
        reduce_dims = tuple(range(1, v_pred.ndim))
        velocity_mse_per_sample = (v_pred - dx_t).square().mean(dim=reduce_dims)
        reconstruction_mse_per_sample = (pred_latents - gt_latents).square().mean(dim=reduce_dims)
        details = {
            "velocity_loss": float(velocity_loss.detach()),
            "latent_reconstruction_loss": float(reconstruction_loss.detach()),
            "timestep_bucket_samples": {
                "t": t.detach(),
                "velocity_mse": velocity_mse_per_sample.detach(),
                "reconstruction_mse": reconstruction_mse_per_sample.detach(),
            },
        }

        latents = None
        if recon_latents:
            latents = self._reconstruct_lightning_latents(
                contexts,
                gt_latents,
                visible_geometry_latents,
                guidance_scale=guidance_scale,
            )

        return loss, details, latents

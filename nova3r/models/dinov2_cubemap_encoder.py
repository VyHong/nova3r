"""Frozen on-the-fly DINOv2-Large encoder for 6-face cubemap conditioning.

Loads Hugging Face ``facebook/dinov2-large`` weights directly from a local
``model.safetensors`` snapshot without requiring ``transformers`` at runtime.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as tvF

DEFAULT_MODEL_ID = "facebook/dinov2-large"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "checkpoints" / "hf_baselines" / "hub"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_local_dinov2_snapshot(
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local Hugging Face snapshot directory containing model.safetensors."""
    candidate = Path(model_id)
    if candidate.is_dir() and (candidate / "model.safetensors").is_file():
        return candidate

    hub_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(
            f"Local DINOv2 cache not found for {model_id!r} under {hub_dir}"
        )

    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = snapshots_dir / rev
        if (snap / "model.safetensors").is_file():
            return snap

    for snap in sorted(snapshots_dir.iterdir()):
        if (snap / "model.safetensors").is_file():
            return snap

    raise FileNotFoundError(
        f"No model.safetensors found under {snapshots_dir} for {model_id!r}"
    )


class _Dinov2Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.key = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.value = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.dense = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.query(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.dense(out)


class _Dinov2Layer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: int,
        layer_norm_eps: float,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.attention = _Dinov2Attention(hidden_size, num_heads, qkv_bias=qkv_bias)
        self.layer_scale1 = nn.Parameter(torch.ones(hidden_size))
        self.norm2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio, bias=True)
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size, bias=True)
        self.layer_scale2 = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1 * self.attention(self.norm1(x))
        x = x + self.layer_scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class Dinov2CubemapEncoder(nn.Module):
    """Exact frozen DINOv2-Large ViT encoder for cubemap face batches.

    Expects ``cubemap_images`` of shape ``[B, F, 3, H, W]`` in uint8 ``[0, 255]``
    (RGB) and returns flattened cubemap conditioning tokens of shape
    ``[B, F * (grid*grid + include_cls_token), 1024]``.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        cache_dir: str | Path | None = None,
        resolution: int = 518,
        include_cls_token: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        snapshot_dir = resolve_local_dinov2_snapshot(model_id=model_id, cache_dir=cache_dir)
        cfg = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != "dinov2":
            raise ValueError(f"Expected dinov2 config, got {cfg.get('model_type')!r}")
        if cfg.get("use_swiglu_ffn", False):
            raise ValueError("SwiGLU DINOv2 variants are not supported by Dinov2CubemapEncoder")

        self.patch_size = int(cfg["patch_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.mlp_ratio = int(cfg["mlp_ratio"])
        self.layer_norm_eps = float(cfg.get("layer_norm_eps", 1e-6))
        self.qkv_bias = bool(cfg.get("qkv_bias", True))
        self.num_register_tokens = int(cfg.get("num_register_tokens", 0))
        self.native_image_size = int(cfg["image_size"])

        if resolution < self.patch_size or resolution % self.patch_size != 0:
            raise ValueError(
                f"resolution={resolution} must be a positive multiple of patch_size={self.patch_size}"
            )
        self.resolution = int(resolution)
        self.grid_side = self.resolution // self.patch_size
        self.include_cls_token = bool(include_cls_token)
        self.compute_dtype = dtype

        native_patches = (self.native_image_size // self.patch_size) ** 2
        self.patch_projection = nn.Conv2d(
            3, self.hidden_size, kernel_size=self.patch_size, stride=self.patch_size, bias=True
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.position_embeddings = nn.Parameter(torch.zeros(1, native_patches + 1, self.hidden_size))
        self.layers = nn.ModuleList(
            [
                _Dinov2Layer(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    layer_norm_eps=self.layer_norm_eps,
                    qkv_bias=self.qkv_bias,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.layernorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

        self.register_buffer(
            "image_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self._load_hf_safetensors(snapshot_dir / "model.safetensors")
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def _load_hf_safetensors(self, weights_path: Path) -> None:
        raw = load_file(str(weights_path), device="cpu")
        mapped = {
            "cls_token": raw["embeddings.cls_token"],
            "position_embeddings": raw["embeddings.position_embeddings"],
            "patch_projection.weight": raw["embeddings.patch_embeddings.projection.weight"],
            "patch_projection.bias": raw["embeddings.patch_embeddings.projection.bias"],
            "layernorm.weight": raw["layernorm.weight"],
            "layernorm.bias": raw["layernorm.bias"],
        }
        for idx in range(self.num_layers):
            src = f"encoder.layer.{idx}"
            dst = f"layers.{idx}"
            mapped[f"{dst}.norm1.weight"] = raw[f"{src}.norm1.weight"]
            mapped[f"{dst}.norm1.bias"] = raw[f"{src}.norm1.bias"]
            mapped[f"{dst}.attention.query.weight"] = raw[f"{src}.attention.attention.query.weight"]
            mapped[f"{dst}.attention.query.bias"] = raw[f"{src}.attention.attention.query.bias"]
            mapped[f"{dst}.attention.key.weight"] = raw[f"{src}.attention.attention.key.weight"]
            mapped[f"{dst}.attention.key.bias"] = raw[f"{src}.attention.attention.key.bias"]
            mapped[f"{dst}.attention.value.weight"] = raw[f"{src}.attention.attention.value.weight"]
            mapped[f"{dst}.attention.value.bias"] = raw[f"{src}.attention.attention.value.bias"]
            mapped[f"{dst}.attention.dense.weight"] = raw[f"{src}.attention.output.dense.weight"]
            mapped[f"{dst}.attention.dense.bias"] = raw[f"{src}.attention.output.dense.bias"]
            mapped[f"{dst}.layer_scale1"] = raw[f"{src}.layer_scale1.lambda1"]
            mapped[f"{dst}.norm2.weight"] = raw[f"{src}.norm2.weight"]
            mapped[f"{dst}.norm2.bias"] = raw[f"{src}.norm2.bias"]
            mapped[f"{dst}.fc1.weight"] = raw[f"{src}.mlp.fc1.weight"]
            mapped[f"{dst}.fc1.bias"] = raw[f"{src}.mlp.fc1.bias"]
            mapped[f"{dst}.fc2.weight"] = raw[f"{src}.mlp.fc2.weight"]
            mapped[f"{dst}.fc2.bias"] = raw[f"{src}.mlp.fc2.bias"]
            mapped[f"{dst}.layer_scale2"] = raw[f"{src}.layer_scale2.lambda1"]

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Failed loading DINOv2 weights from {weights_path}: "
                f"missing={missing}, unexpected={unexpected}"
            )

    def _interpolate_pos_encoding(self, height: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        target_h = height // self.patch_size
        target_w = width // self.patch_size
        num_patches = target_h * target_w
        native_patches = self.position_embeddings.shape[1] - 1
        if num_patches == native_patches and height == width:
            return self.position_embeddings.to(dtype=dtype)

        class_pos = self.position_embeddings[:, :1]
        patch_pos = self.position_embeddings[:, 1:]
        src_side = int(math.isqrt(native_patches))
        patch_pos = patch_pos.reshape(1, src_side, src_side, self.hidden_size).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos.float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, num_patches, self.hidden_size)
        return torch.cat((class_pos.float(), patch_pos), dim=1).to(dtype=dtype)

    def to_device(self, device: torch.device | str) -> "Dinov2CubemapEncoder":
        """Move weights and normalization buffers to ``device`` (weights in fp32 for autocast)."""
        self.to(device=device)
        return self

    @torch.no_grad()
    def encode_cubemap(
        self,
        cubemap_images: torch.Tensor,
        *,
        max_faces_per_chunk: int = 36,
    ) -> torch.Tensor:
        """Encode ``[B, F, 3, H, W]`` uint8 cubemap faces into ``[B, F*N, 1024]`` tokens."""
        if cubemap_images.ndim != 5 or cubemap_images.shape[2] != 3:
            raise ValueError(
                f"Expected cubemap_images [B, F, 3, H, W], got {tuple(cubemap_images.shape)}"
            )
        bsz, num_faces, _, src_h, src_w = cubemap_images.shape
        device = self.cls_token.device
        flat = cubemap_images.reshape(bsz * num_faces, 3, src_h, src_w).to(
            device=device, non_blocking=True
        )

        patch_start = 1 + self.num_register_tokens
        use_autocast = device.type == "cuda" and self.compute_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        chunks = []
        for start in range(0, flat.shape[0], max_faces_per_chunk):
            sub = flat[start : start + max_faces_per_chunk]
            if src_h != self.resolution or src_w != self.resolution:
                sub = tvF.resize(
                    sub,
                    [self.resolution, self.resolution],
                    interpolation=tvF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
            pixels = sub.to(torch.float32)
            pixels.mul_(1.0 / 255.0).sub_(self.image_mean).div_(self.image_std)

            with torch.autocast(
                device_type=device.type,
                dtype=self.compute_dtype,
                enabled=use_autocast,
            ):
                x = self.patch_projection(pixels).flatten(2).transpose(1, 2)
                cls_tokens = self.cls_token.to(dtype=x.dtype).expand(x.shape[0], -1, -1)
                x = torch.cat((cls_tokens, x), dim=1)
                x = x + self._interpolate_pos_encoding(self.resolution, self.resolution, x.dtype)
                for layer in self.layers:
                    x = layer(x)
                hidden = self.layernorm(x)

            if self.include_cls_token:
                if patch_start == 1:
                    tokens = hidden
                else:
                    tokens = torch.cat((hidden[:, :1], hidden[:, patch_start:]), dim=1)
            else:
                tokens = hidden[:, patch_start:]
            chunks.append(tokens.to(dtype=self.compute_dtype))

        all_tokens = torch.cat(chunks, dim=0)
        tokens_per_face = self.grid_side * self.grid_side + int(self.include_cls_token)
        return all_tokens.reshape(bsz, num_faces * tokens_per_face, self.hidden_size)

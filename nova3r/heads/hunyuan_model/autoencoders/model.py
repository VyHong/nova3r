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


import os
from typing import Union, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .attention_blocks import FourierEmbedder, Transformer, CrossAttentionDecoder, PointCrossAttentionEncoder
from .bounds_head import SceneBoundsHead
from .surface_extractors import MCSurfaceExtractor, SurfaceExtractors
from .volume_decoders import VanillaVolumeDecoder, FlashVDMVolumeDecoding, HierarchicalVolumeDecoding
from ..utils import logger, synchronize_timer, smart_load_model
from ...pts3d_decoder import LatentJointFMDecoder, PointJointFMDecoderV2


class DiagonalGaussianDistribution(object):
    def __init__(self, parameters: Union[torch.Tensor, List[torch.Tensor]], deterministic=False, feat_dim=1):
        self.feat_dim = feat_dim
        self.parameters = parameters

        if isinstance(parameters, list):
            self.mean = parameters[0]
            self.logvar = parameters[1]
        else:
            self.mean, self.logvar = torch.chunk(parameters, 2, dim=feat_dim)

        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean)

    def sample(self, generator=None):
        noise = torch.randn(
            self.mean.shape,
            device=self.mean.device,
            dtype=self.mean.dtype,
            generator=generator,
        )
        x = self.mean + self.std * noise
        return x

    def kl(self, other=None, dims=(1, 2, 3)):
        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.mean(torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar, dim=dims)
            else:
                return 0.5 * torch.mean(
                    torch.pow(self.mean - other.mean, 2) / other.var + self.var / other.var - 1.0 - self.logvar + other.logvar, dim=dims
                )

    def nll(self, sample, dims=(1, 2, 3)):
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var, dim=dims)

    def mode(self):
        return self.mean


class VectsetVAE(nn.Module):

    @classmethod
    @synchronize_timer("VectsetVAE Model Loading")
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

        model_kwargs = config["params"]
        model_kwargs.update(kwargs)

        model = cls(**model_kwargs)
        model.load_state_dict(ckpt, strict=False)
        model.to(device=device, dtype=dtype)
        return model

    @classmethod
    def from_pretrained(
        cls,
        model_path,
        device="cuda",
        dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        subfolder="hunyuan3d-vae-v2-0",
        **kwargs,
    ):
        config_path, ckpt_path = smart_load_model(model_path, subfolder=subfolder, use_safetensors=use_safetensors, variant=variant)

        return cls.from_single_file(ckpt_path, config_path, device=device, dtype=dtype, use_safetensors=use_safetensors, **kwargs)

    def init_from_ckpt(self, path, ignore_keys=()):
        state_dict = torch.load(path, map_location="cpu")
        state_dict = state_dict.get("state_dict", state_dict)
        keys = list(state_dict.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del state_dict[k]
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def __init__(self, volume_decoder=None, surface_extractor=None):
        super().__init__()
        if volume_decoder is None:
            volume_decoder = VanillaVolumeDecoder()
        if surface_extractor is None:
            surface_extractor = MCSurfaceExtractor()
        self.volume_decoder = volume_decoder
        self.surface_extractor = surface_extractor

    def latents2mesh(
        self,
        latents: torch.FloatTensor,
        apply_softplus: bool = True,
        **kwargs,
    ):
        with synchronize_timer("Volume decoding"):
            grid_logits = self.volume_decoder(latents, self.geo_decoder, **kwargs)

        if apply_softplus:
            grid_logits = F.softplus(grid_logits)

        with synchronize_timer("Surface extraction"):
            outputs = self.surface_extractor(grid_logits, **kwargs)
        return outputs

    def enable_flashvdm_decoder(
        self,
        enabled: bool = True,
        adaptive_kv_selection=True,
        topk_mode="mean",
        mc_algo="dmc",
    ):
        if enabled:
            if adaptive_kv_selection:
                self.volume_decoder = FlashVDMVolumeDecoding(topk_mode)
            else:
                self.volume_decoder = HierarchicalVolumeDecoding()
            if mc_algo not in SurfaceExtractors.keys():
                raise ValueError(f"Unsupported mc_algo {mc_algo}, available: {list(SurfaceExtractors.keys())}")
            self.surface_extractor = SurfaceExtractors[mc_algo]()
        else:
            self.volume_decoder = VanillaVolumeDecoder()
            self.surface_extractor = MCSurfaceExtractor()


class ShapeVAE(VectsetVAE):
    def __init__(
        self,
        *,
        num_latents: int,
        embed_dim: int,
        width: int,
        heads: int,
        num_decoder_layers: int,
        num_encoder_layers: int = 8,
        pc_size: int = 5120,
        pc_sharpedge_size: int = 5120,
        point_feats: int = 3,
        downsample_ratio: int = 20,
        geo_decoder_downsample_ratio: int = 1,
        geo_decoder_mlp_expand_ratio: int = 4,
        geo_decoder_ln_post: bool = True,
        num_freqs: int = 8,
        include_pi: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
        drop_path_rate: float = 0.0,
        scale_factor: float = 1.0,
        sdf_label_scale: float = 128.0,
        predict_rgb: bool = False,
        rgb_loss_weight: float = 1.0,
        predict_bounds: bool = False,
        bounds_head_cfg=None,
        use_ln_post: bool = True,
        ckpt_path=None,
        cfg=None,
    ):
        super().__init__()
        self.geo_decoder_ln_post = geo_decoder_ln_post
        self.downsample_ratio = downsample_ratio

        self.fourier_embedder = FourierEmbedder(num_freqs=num_freqs, include_pi=include_pi)

        self.encoder = PointCrossAttentionEncoder(
            fourier_embedder=self.fourier_embedder,
            num_latents=num_latents,
            downsample_ratio=self.downsample_ratio,
            pc_size=pc_size,
            pc_sharpedge_size=pc_sharpedge_size,
            point_feats=point_feats,
            width=width,
            heads=heads,
            layers=num_encoder_layers,
            qkv_bias=qkv_bias,
            use_ln_post=use_ln_post,
            qk_norm=qk_norm,
        )

        self.pre_kl = nn.Linear(width, embed_dim * 2)
        self.post_kl = nn.Linear(embed_dim, width)

        self.transformer = Transformer(
            n_ctx=num_latents, width=width, layers=num_decoder_layers, heads=heads, qkv_bias=qkv_bias, qk_norm=qk_norm, drop_path_rate=drop_path_rate
        )

        if cfg is not None and "pts3d_head" in cfg:
            self.pts3d_head = eval(cfg.pts3d_head.name)(**cfg.pts3d_head.params)
        else:
            self.geo_decoder = CrossAttentionDecoder(
                fourier_embedder=self.fourier_embedder,
                out_channels=1,
                num_latents=num_latents,
                mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
                downsample_ratio=geo_decoder_downsample_ratio,
                enable_ln_post=self.geo_decoder_ln_post,
                width=width // geo_decoder_downsample_ratio,
                heads=heads // geo_decoder_downsample_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                label_type=label_type,
            )

        self.predict_rgb = bool(predict_rgb)
        self.rgb_loss_weight = float(rgb_loss_weight)
        if self.rgb_loss_weight < 0:
            raise ValueError("rgb_loss_weight must be non-negative")
        self.rgb_decoder = None
        if self.predict_rgb:
            if cfg is not None and "pts3d_head" in cfg:
                raise ValueError("predict_rgb is only supported with the implicit geo_decoder")
            self.rgb_decoder = CrossAttentionDecoder(
                fourier_embedder=self.fourier_embedder,
                out_channels=3,
                num_latents=num_latents,
                mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
                downsample_ratio=geo_decoder_downsample_ratio,
                enable_ln_post=self.geo_decoder_ln_post,
                width=width // geo_decoder_downsample_ratio,
                heads=heads // geo_decoder_downsample_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                label_type=label_type,
            )

        self.predict_bounds = bool(predict_bounds)
        self.bounds_head = None
        if self.predict_bounds:
            bounds_kwargs = dict(bounds_head_cfg or {})
            bounds_kwargs.setdefault("latent_dim", width)
            self.bounds_head = SceneBoundsHead(**bounds_kwargs)

        self.scale_factor = scale_factor
        self.sdf_label_scale = sdf_label_scale
        self.latent_shape = (num_latents, embed_dim)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

    def prepare_hunyuan_weights(self, state_dict):

        for key in list(state_dict.keys()):
            if key.startswith("geo_decoder"):
                state_dict.pop(key)
        return state_dict

    def load_state_dict(self, state_dict, **kw):
        kw.pop("aggregator_ckpt", None)
        kw.pop("stage", None)
        kw.pop("vae_ckpt", None)

        input_weight_key = "encoder.input_proj.weight"
        checkpoint_weight = state_dict.get(input_weight_key)
        model_weight = self.state_dict().get(input_weight_key)
        if (
            checkpoint_weight is not None
            and model_weight is not None
            and checkpoint_weight.shape[0] == model_weight.shape[0]
            and checkpoint_weight.shape[1] < model_weight.shape[1]
        ):
            expanded_weight = checkpoint_weight.new_zeros(model_weight.shape)
            expanded_weight[:, : checkpoint_weight.shape[1]] = checkpoint_weight
            state_dict[input_weight_key] = expanded_weight
            print(
                "Expanded encoder input weights from "
                f"{tuple(checkpoint_weight.shape)} to {tuple(model_weight.shape)} "
                "with zero-initialized feature columns."
            )

        # when using pointcloud decoder
        # state_dict = self.prepare_hunyuan_weights(state_dict)

        missing_keys, unexpected_keys = super().load_state_dict(state_dict, **kw)

        print(f"Loaded Hunyuan weights with {len(missing_keys)} missing keys and {len(unexpected_keys)} unexpected keys.")
        return missing_keys, unexpected_keys

    def forward(self, latents):
        latents = self.post_kl(latents)
        latents = self.transformer(latents)
        return latents

    def encode(self, surface, sample_posterior=True, posterior_seed=None):
        pc, feats = surface[:, :, :3], surface[:, :, 3:]
        latents, _ = self.encoder(pc, feats)
        moments = self.pre_kl(latents)
        posterior = DiagonalGaussianDistribution(moments, feat_dim=-1)
        if sample_posterior:
            generator = None
            if posterior_seed is not None:
                generator = torch.Generator(device=posterior.mean.device)
                generator.manual_seed(int(posterior_seed))
            latents = posterior.sample(generator=generator)
        else:
            latents = posterior.mode()
        return latents

    def decode(self, latents):
        latents = self.post_kl(latents)
        latents = self.transformer(latents)
        return latents

    def decode_rgb(self, queries, latents):
        """Predict RGB in [0, 1] at query locations from decoded latents."""
        if self.rgb_decoder is None:
            raise RuntimeError("RGB prediction is disabled; set predict_rgb=true")
        return torch.sigmoid(self.rgb_decoder(queries=queries, latents=latents))

    def decode_bounds(self, latents, padding: float = 0.0):
        """Predict normalized scene AABB [min_xyz, max_xyz] from decoded latents."""
        if self.bounds_head is None:
            raise RuntimeError("Bounds prediction is disabled; set predict_bounds=true or call load_bounds_head()")
        return self.bounds_head(latents, padding=padding)

    def load_bounds_head(self, ckpt_path, map_location="cpu"):
        """Attach a standalone SceneBoundsHead checkpoint parallel to geo_decoder."""
        head = SceneBoundsHead.from_checkpoint(ckpt_path, map_location=map_location)
        device = next(self.parameters()).device
        self.bounds_head = head.to(device=device)
        self.predict_bounds = True
        return self.bounds_head

    def _encode(self, pointmaps, sample_posterior=True, **kwargs):
        latents = self.encode(pointmaps, sample_posterior=sample_posterior)
        return {"tokens": latents}

    def _decode(self, tokens, images, token_mask=None, query_points=None, timestep=None, **kwargs):
        latents = self.decode(tokens)

        B, S = images.shape[:2]
        predictions = {}

        num_views = torch.ones(B, device=images.device) * S

        if self.pts3d_head is not None:
            aggregated_tokens_3d_list = [latents]

            pts3d_xyz = self.pts3d_head(
                aggregated_tokens_3d_list,
                mask=token_mask,
                query_points=query_points,
                timestep=timestep,
                num_views=num_views,
            )

            predictions["pts3d_xyz"] = pts3d_xyz
            predictions["pts3d_xyz_rel"] = pts3d_xyz
            predictions["pts3d_rgb"] = pts3d_xyz
            predictions["pts3d_conf"] = torch.ones_like(pts3d_xyz[..., [0]])
            predictions["center_xyz"] = pts3d_xyz
            predictions["query_points"] = query_points
            predictions["timestep"] = timestep

        predictions["images"] = images
        predictions["S"] = S

        return predictions

    def lightning_forward(self, batch, criterion, kl_weight=0.0, recon_latents=None, **kwargs):
        surface = batch["surface"]
        # np.save("debug_points/surface_sample.npy", surface.cpu().numpy())
        # save_surface_to_ply(surface[0].cpu(), f"debug_points/surface_sample.ply")

        pc, feats = surface[:, :, :3], surface[:, :, 3:]
        latents, _ = self.encoder(pc, feats)
        moments = self.pre_kl(latents)
        posterior = DiagonalGaussianDistribution(moments, feat_dim=-1)
        latents = posterior.sample()

        latents = self.decode(latents)

        geo_points = batch["geo_points"]
        geo_points_coords = geo_points[:, :, :3]
        geo_points_label = geo_points[:, :, 3:4]

        geo_points_label = geo_points_label * self.sdf_label_scale
        geo_points_label = geo_points_label.clamp(0, 1.0)

        logits = self.geo_decoder(queries=geo_points_coords, latents=latents)
        logits = F.softplus(logits)

        kl_loss = posterior.kl(dims=(0, 1, 2))

        gt_list = {"sdf_target": geo_points_label}
        pred_list = {"sdf_pred": logits}

        loss, details = criterion(gt_list, pred_list)

        if self.rgb_decoder is not None:
            if geo_points.shape[-1] < 8:
                raise ValueError(
                    "predict_rgb=true requires geo_points columns "
                    "[XYZ, distance, RGB, RGB-valid]"
                )
            rgb_target = geo_points[:, :, 4:7].clamp(0.0, 1.0)
            rgb_valid = geo_points[:, :, 7:8] > 0.5
            rgb_pred = self.decode_rgb(geo_points_coords, latents)
            rgb_error = F.l1_loss(
                rgb_pred, rgb_target, reduction="none"
            )
            valid_values = rgb_valid.expand_as(rgb_error)
            if valid_values.any():
                rgb_loss = rgb_error[valid_values].mean()
            else:
                rgb_loss = rgb_error.new_zeros(())
            loss = loss + self.rgb_loss_weight * rgb_loss
            details["rgb_loss"] = rgb_loss.detach().item()

        loss += kl_loss * kl_weight
        details["kl_loss"] = kl_loss.item()
        return loss, details, latents


class ShapeVAEDecoder(VectsetVAE):
    """Decoder-only ShapeVAE with checkpoint keys matching the full model."""

    def __init__(
        self,
        *,
        num_latents: int,
        embed_dim: int,
        width: int,
        heads: int,
        num_decoder_layers: int,
        num_encoder_layers: int = 8,
        pc_size: int = 5120,
        pc_sharpedge_size: int = 5120,
        point_feats: int = 3,
        predict_rgb: bool = False,
        rgb_loss_weight: float = 1.0,
        predict_bounds: bool = False,
        bounds_head_cfg=None,
        downsample_ratio: int = 20,
        geo_decoder_downsample_ratio: int = 1,
        geo_decoder_mlp_expand_ratio: int = 4,
        geo_decoder_ln_post: bool = True,
        num_freqs: int = 8,
        include_pi: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
        drop_path_rate: float = 0.0,
        scale_factor: float = 1.0,
        use_ln_post: bool = True,
        ckpt_path=None,
        cfg=None,
    ):
        super().__init__()

        # Accepted for compatibility with the full ShapeVAE config.
        del (
            num_encoder_layers,
            pc_size,
            pc_sharpedge_size,
            point_feats,
            rgb_loss_weight,
            downsample_ratio,
            use_ln_post,
        )

        self.geo_decoder_ln_post = geo_decoder_ln_post
        self.fourier_embedder = FourierEmbedder(
            num_freqs=num_freqs,
            include_pi=include_pi,
        )
        self.post_kl = nn.Linear(embed_dim, width)
        self.transformer = Transformer(
            n_ctx=num_latents,
            width=width,
            layers=num_decoder_layers,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )

        self.geo_decoder = None
        self.pts3d_head = None
        if cfg is not None and "pts3d_head" in cfg:
            self.pts3d_head = eval(cfg.pts3d_head.name)(**cfg.pts3d_head.params)
        else:
            self.geo_decoder = CrossAttentionDecoder(
                fourier_embedder=self.fourier_embedder,
                out_channels=1,
                num_latents=num_latents,
                mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
                downsample_ratio=geo_decoder_downsample_ratio,
                enable_ln_post=self.geo_decoder_ln_post,
                width=width // geo_decoder_downsample_ratio,
                heads=heads // geo_decoder_downsample_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                label_type=label_type,
            )

        self.predict_rgb = bool(predict_rgb)
        self.rgb_decoder = None
        if self.predict_rgb:
            if cfg is not None and "pts3d_head" in cfg:
                raise ValueError("predict_rgb is only supported with the implicit geo_decoder")
            self.rgb_decoder = CrossAttentionDecoder(
                fourier_embedder=self.fourier_embedder,
                out_channels=3,
                num_latents=num_latents,
                mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
                downsample_ratio=geo_decoder_downsample_ratio,
                enable_ln_post=self.geo_decoder_ln_post,
                width=width // geo_decoder_downsample_ratio,
                heads=heads // geo_decoder_downsample_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                label_type=label_type,
            )

        self.predict_bounds = bool(predict_bounds)
        self.bounds_head = None
        if self.predict_bounds:
            bounds_kwargs = dict(bounds_head_cfg or {})
            bounds_kwargs.setdefault("latent_dim", width)
            self.bounds_head = SceneBoundsHead(**bounds_kwargs)

        self.scale_factor = scale_factor
        self.latent_shape = (num_latents, embed_dim)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

    def decode_rgb(self, queries, latents):
        """Predict RGB in [0, 1] at query locations from decoded latents."""
        if self.rgb_decoder is None:
            raise RuntimeError("RGB prediction is disabled; set predict_rgb=true")
        return torch.sigmoid(self.rgb_decoder(queries=queries, latents=latents))

    def decode_bounds(self, latents, padding: float = 0.0):
        """Predict normalized scene AABB [min_xyz, max_xyz] from decoded latents."""
        if self.bounds_head is None:
            raise RuntimeError("Bounds prediction is disabled; set predict_bounds=true or call load_bounds_head()")
        return self.bounds_head(latents, padding=padding)

    def load_bounds_head(self, ckpt_path, map_location="cpu"):
        """Attach a standalone SceneBoundsHead checkpoint parallel to geo_decoder."""
        head = SceneBoundsHead.from_checkpoint(ckpt_path, map_location=map_location)
        device = next(self.parameters()).device
        self.bounds_head = head.to(device=device)
        self.predict_bounds = True
        return self.bounds_head

    def remove_encoder_keys(self, state_dict):
        encoder_keys = [key for key in state_dict.keys() if key.startswith("encoder")]
        # remove pre_kl
        encoder_keys += [key for key in state_dict.keys() if key.startswith("pre_kl")]
        for key in encoder_keys:
            del state_dict[key]
        return state_dict

    def load_state_dict(self, state_dict, **kwargs):
        kwargs.pop("aggregator_ckpt", None)
        kwargs.pop("stage", None)
        state_dict = self.remove_encoder_keys(state_dict)

        decoder_keys = self.state_dict().keys()
        decoder_state_dict = {key: value for key, value in state_dict.items() if key in decoder_keys}
        return super().load_state_dict(decoder_state_dict, **kwargs)

    def forward(self, latents):
        return self.decode(latents)

    def decode(self, latents):
        latents = self.post_kl(latents)
        return self.transformer(latents)

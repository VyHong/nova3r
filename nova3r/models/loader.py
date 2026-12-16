"""Model construction and checkpoint loading from Hydra/OmegaConf configs."""

import importlib
import os

from omegaconf import OmegaConf
import torch

from training.utils.checkpoint_utils import extract_model_state_dict


_MODEL_REGISTRY = {
    "ShapeVAE": ("nova3r.heads.hunyuan_model.autoencoders.model", "ShapeVAE"),
    "HunYuanDiTPlain": ("nova3r.models.hy3dshape.models.denoisers.hunyuandit", "HunYuanDiTPlain"),
    "DiT": ("nova3r.heads.pts3d_decoder.latent_flowm_decoder", "DiT"),
    "Nova3rImgCond": ("nova3r.models.nova3r_img_cond", "Nova3rImgCond"),
    "Nova3rPtsCond": ("nova3r.models.nova3r_pts_cond", "Nova3rPtsCond"),
}


def resolve_model_class(name: str):
    if name not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        raise ValueError(f"Unknown model name {name!r}; expected one of: {available}")
    module_path, attr_name = _MODEL_REGISTRY[name]
    return getattr(importlib.import_module(module_path), attr_name)


def _drop_mismatched_pos_embeds(model, state_dict):
    """Leave fixed positional embeddings initialized when token counts differ."""
    model_state = model.state_dict()
    filtered_state = dict(state_dict)
    for key, checkpoint_value in state_dict.items():
        model_value = model_state.get(key)
        if (
            key.endswith("pos_embed")
            and model_value is not None
            and checkpoint_value.ndim >= 2
            and model_value.ndim >= 2
            and checkpoint_value.shape[1] != model_value.shape[1]
        ):
            print(
                f"Skipping {key}: checkpoint has "
                f"{checkpoint_value.shape[1]} positions, model expects "
                f"{model_value.shape[1]}."
            )
            del filtered_state[key]
    return filtered_state


def load_model(
    ckpt_path=None,
    device="cuda",
    config_path=None,
    dtype=torch.bfloat16,
    **kw,
):
    """Load a model from an explicit config and its configured checkpoint.

    When ``stage="test"``, ``experiment.resume_checkpoint`` is loaded as-is and
    component checkpoint substitutions are disabled by the model loader.
    ``ckpt_path`` remains an optional override. For backward compatibility, when
    ``config_path`` is omitted the config is discovered next to ``ckpt_path``.

    ``dtype`` defaults to BF16 for inference. Training entry points must request
    FP32 parameters so Lightning's mixed-precision plugin can retain FP32 master
    weights and optimizer state while autocasting supported operations.
    """
    if config_path is None:
        if ckpt_path is None:
            raise ValueError("Either config_path or ckpt_path must be provided")
        config_path = os.path.join(os.path.dirname(ckpt_path), ".hydra", "config.yaml")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Model config not found: {config_path}")

    root_cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(root_cfg)
    if "experiment" in root_cfg:
        cfg = root_cfg.experiment
    elif "cfg" in root_cfg:
        # Lightning's hparams.yaml stores the resolved experiment config under
        # ``cfg`` and is useful for reproducing a trained run directly.
        cfg = root_cfg.cfg
    else:
        raise ValueError(f"No experiment or cfg section in {config_path}")
    if "data" in root_cfg:
        cfg.data = root_cfg.data

    stage = kw.get("stage")
    default_load_weights = True if stage == "test" else cfg.get("load_weights", True)
    load_weights = bool(kw.pop("load_weights", default_load_weights))
    checkpoint_key = "resume_checkpoint" if stage == "test" else "checkpoint"
    ckpt_path = ckpt_path or cfg.get(checkpoint_key)
    if load_weights and not ckpt_path:
        raise ValueError(f"No experiment.{checkpoint_key} configured in {config_path}")
    if load_weights and not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    if stage == "test":
        # A trained checkpoint contains the complete model. Loading component
        # checkpoints as well would silently replace its fine-tuned weights.
        kw.pop("aggregator_ckpt", None)
        kw.pop("vae_ckpt", None)
        kw.pop("dit_ckpt", None)
        kw["strict"] = True
    else:
        for key in ("aggregator_ckpt", "vae_ckpt", "dit_ckpt"):
            if kw.get(key) is None and cfg.get(key):
                kw[key] = cfg.get(key)

    low_cpu_mem_usage = bool(kw.pop("low_cpu_mem_usage", False))
    model_config = cfg.model
    model_cls = resolve_model_class(model_config["name"])
    previous_dtype = torch.get_default_dtype()
    try:
        if low_cpu_mem_usage:
            torch.set_default_dtype(dtype)
        model = model_cls(**model_config["params"])
    finally:
        torch.set_default_dtype(previous_dtype)

    if not load_weights:
        model.to(device=device, dtype=dtype)
        return model, cfg

    # Avoid holding both the initialized model and checkpoint tensors on GPU.
    # Apply the state exactly once on CPU, then move the completed model.
    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
        mmap=low_cpu_mem_usage,
    )
    state_dict = extract_model_state_dict(ckpt)
    state_dict = _drop_mismatched_pos_embeds(model, state_dict)
    model.load_state_dict(state_dict, **kw)

    del ckpt
    model.to(device=device, dtype=dtype)
    return model, cfg

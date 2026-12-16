"""Shared PyTorch Lightning trainer, module, and callback setup."""

from datetime import timedelta
import importlib
import os

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
import torch

from training.utils.checkpoint_callbacks import LatestCheckpoint
from training.utils.distributed_env import validate
from training.utils.eval_freq import resolve_eval_freq


_LIGHTNING_MODULES = {
    "Mesh2SDFLightningModule": ("training.mesh2sdf.lightning_module", "Mesh2SDFLightningModule"),
    "Nova3RLightningModule": ("training.nova3r.lightning_module", "Nova3RLightningModule"),
}


def build_lightning_module(cfg, model):
    name = str(cfg.lightning_module)
    if name not in _LIGHTNING_MODULES:
        available = ", ".join(sorted(_LIGHTNING_MODULES))
        raise ValueError(f"Unknown lightning_module {name!r}; expected one of: {available}")
    module_path, attr_name = _LIGHTNING_MODULES[name]
    cls = getattr(importlib.import_module(module_path), attr_name)
    return cls(cfg, model)


def build_training_callbacks(cfg, extra_callbacks=()):
    ckpt_dir = os.path.join(cfg.output_dir, "checkpoints")
    callbacks = [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best.ckpt",
            save_top_k=1,
            save_weights_only=True,
            monitor="val_loss_epoch",
            mode="min",
        ),
        LatestCheckpoint(dirpath=ckpt_dir),
        LearningRateMonitor(logging_interval="step"),
    ]
    callbacks.extend(extra_callbacks)
    return callbacks


def build_training_trainer(
    cfg,
    *,
    device: str,
    devices=None,
    ddp_timeout_seconds: int = 1800,
    extra_callbacks=(),
    profiler=None,
):
    os.makedirs(cfg.output_dir, exist_ok=True)
    logger = TensorBoardLogger(save_dir=cfg.output_dir, name="nova3r_training")
    callbacks = build_training_callbacks(cfg, extra_callbacks=extra_callbacks)

    resolved_devices = devices if devices is not None else int(cfg.gpus)
    validate(torch, resolved_devices, device)
    check_val_every_n_epoch, val_check_interval = resolve_eval_freq(cfg.eval_freq)

    return pl.Trainer(
        max_epochs=cfg.epochs,
        accelerator=device,
        devices=resolved_devices,
        strategy=(
            DDPStrategy(
                timeout=timedelta(seconds=ddp_timeout_seconds),
                find_unused_parameters=True,
            )
            if resolved_devices > 1
            else "auto"
        ),
        logger=logger,
        callbacks=callbacks,
        precision=cfg.amp_dtype,
        gradient_clip_val=getattr(cfg, "grad_clip_norm", None),
        gradient_clip_algorithm="norm",
        accumulate_grad_batches=cfg.accum_iter,
        profiler=profiler,
        log_every_n_steps=1,
        check_val_every_n_epoch=check_val_every_n_epoch,
        val_check_interval=val_check_interval,
        enable_progress_bar=False,
    )

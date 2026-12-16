import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    sys.path.remove(PROJECT_ROOT)
except ValueError:
    pass
sys.path.insert(0, PROJECT_ROOT)

from training.utils.distributed_env import configure

configure()

import pytorch_lightning as pl
import torch

from lightning_data import Nova3RDataModule
from nova3r.models.loader import load_model
from training.utils.trainer_setup import build_lightning_module, build_training_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="NOVA3R: Resume training from checkpoint")
    parser.add_argument(
        "--config",
        default="checkpoints/hunyuan_dit/config_hunyuandit_cubemap_518_visible_latent.yaml",
        help="Model and training config",
    )
    parser.add_argument("--device", default="gpu", help="Device (default: gpu)")
    parser.add_argument("--ckpt", default=None, help="Full training checkpoint; overrides experiment.resume_checkpoint")
    parser.add_argument("--devices", type=int, default=None, help="Number of devices; defaults to experiment.gpus")
    parser.add_argument("--ddp-timeout-seconds", type=int, default=600)
    return parser.parse_args()


def main():
    torch.set_float32_matmul_precision("medium")
    pl.seed_everything(43, workers=True)
    args = parse_args()

    model, cfg = load_model(
        device="cpu",
        config_path=args.config,
        dtype=torch.float32,
        load_weights=False,
    )
    datamodule = Nova3RDataModule(cfg.data)
    module = build_lightning_module(cfg, model)

    ckpt_path = args.ckpt or cfg.get("resume_checkpoint")
    if not ckpt_path:
        raise ValueError("Resume requires --ckpt or experiment.resume_checkpoint")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

    if cfg.get("resume_weights_only", False):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        checkpoint.pop("optimizer_states", None)
        module.on_load_checkpoint(checkpoint)
        module.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        print(f"Loaded model weights from {ckpt_path}; starting fresh training state.")
        ckpt_path = None

    trainer = build_training_trainer(
        cfg,
        device=args.device,
        devices=args.devices,
        ddp_timeout_seconds=args.ddp_timeout_seconds,
    )
    trainer.fit(
        module,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
        weights_only=False,
    )


if __name__ == "__main__":
    main()

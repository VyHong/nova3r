import argparse
from datetime import timedelta
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    sys.path.remove(PROJECT_ROOT)
except ValueError:
    pass
sys.path.insert(0, PROJECT_ROOT)

from training.utils.distributed_env import configure, validate

CONFIGURED_DEVICES = configure()

import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
import torch

from lightning_data import Nova3RDataModule
from nova3r.models.loader import load_model
from training.utils.trainer_setup import build_lightning_module


def parse_args():
    parser = argparse.ArgumentParser(description="NOVA3R: 3D reconstruction evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation random seed (default: 42)")
    parser.add_argument(
        "--flow-matching-steps",
        type=int,
        default=None,
        help="Euler steps used for flow reconstruction (default: 100)",
    )
    parser.add_argument(
        "--config",
        default="checkpoints/hunyuan_dit/config_hunyuandit_panorama_visible_latent.yaml",
        help="Model and evaluation config",
    )
    parser.add_argument("--ckpt", default=None, help="Checkpoint path; overrides experiment.resume_checkpoint")
    parser.add_argument(
        "--low-cpu-mem-usage",
        action="store_true",
        help="Initialize in inference dtype and memory-map checkpoint weights",
    )
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument("--devices", type=int, default=CONFIGURED_DEVICES, help="Number of GPUs; defaults to experiment.gpus")
    parser.add_argument("--ddp-timeout-seconds", type=int, default=1800)
    parser.add_argument(
        "--mesh-method",
        choices=("mesh_udf", "latent2mesh"),
        default="mesh_udf",
        help="Surface meshing method (default: mesh_udf)",
    )
    parser.add_argument(
        "--mesh-axis-aligned-snug-clip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mesh on decoder-axis-aligned bounds, then remove triangles outside the transformed snug box (default: enabled)",
    )
    parser.add_argument("--mesh-octree-resolution", type=int, default=None, help="Override latent2mesh octree resolution")
    parser.add_argument("--mesh-num-chunks", type=int, default=None, help="Override latent2mesh decoder query chunk size")
    parser.add_argument("--mesh-udf-resolution", type=int, default=None)
    parser.add_argument(
        "--mesh-udf-reference-resolution",
        type=int,
        default=None,
        help="Preserve dense MeshUDF distance/normal cutoffs of this coarser grid (default: 512)",
    )
    parser.add_argument(
        "--mesh-udf-normal-band-voxels",
        type=float,
        default=None,
        help="UDF gradient computation band in voxel spacings (default: 2)",
    )
    parser.add_argument("--mesh-udf-sparse-bricks", action="store_true")
    parser.add_argument("--mesh-udf-brick-cells", type=int, default=None)
    parser.add_argument("--mesh-udf-cull-margin", type=float, default=None)
    parser.add_argument("--mesh-udf-query-batch-size", type=int, default=None)
    parser.add_argument("--mesh-udf-optimized", action="store_true")
    parser.add_argument("--mesh-udf-mc-tile-cells", type=int, default=None)
    parser.add_argument("--test-dataset", help="Evaluate only this key from data.test_datasets")
    parser.add_argument("--test-list", help="Override the configured test split list")
    parser.add_argument(
        "--test-guidance-scales",
        type=float,
        nargs="+",
        help="Evaluate multiple CFG scales while loading the checkpoint only once",
    )
    parser.add_argument(
        "--mesh-bounds-paddings",
        type=float,
        nargs="+",
        help="Evaluate multiple reconstruction-bound padding ratios while loading the checkpoint only once",
    )
    parser.add_argument(
        "--output-dir",
        help="Override experiment.output_dir; sweeps create one subdirectory per setting",
    )
    parser.add_argument("--test-sample", default=None, help="Mesh only the named test sample")
    parser.add_argument(
        "--bounds-head-ckpt",
        default=None,
        help="Optional trained SceneBoundsHead checkpoint to predict meshing bounds during testing",
    )
    return parser.parse_args()


def main():
    torch.set_float32_matmul_precision("medium")
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if args.device in {"cuda", "gpu"}:
        torch.cuda.set_device(local_rank)
        model_device = f"cuda:{local_rank}"
        inference_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        )
    else:
        model_device = args.device
        inference_dtype = torch.float32

    model, cfg = load_model(
        ckpt_path=args.ckpt,
        device=model_device,
        config_path=args.config,
        dtype=inference_dtype,
        stage="test",
        low_cpu_mem_usage=args.low_cpu_mem_usage,
    )
    if inference_dtype == torch.float16 and str(cfg.amp_dtype).startswith("bf16"):
        cfg.amp_dtype = "16-mixed"
        print("Using FP16 inference: this GPU does not support native BF16", flush=True)

    if args.flow_matching_steps is not None:
        if args.flow_matching_steps < 1:
            raise ValueError("--flow-matching-steps must be positive")
        cfg.test_flow_matching_steps = args.flow_matching_steps
    if args.mesh_udf_resolution is not None:
        cfg.mesh_mc = args.mesh_udf_resolution
    if args.mesh_udf_sparse_bricks:
        cfg.mesh_udf_sparse_bricks = True
    if args.mesh_udf_optimized:
        cfg.mesh_udf_streamed_grid = True
        cfg.mesh_udf_fast_cleanup = True

    for key in (
        "mesh_axis_aligned_snug_clip",
        "mesh_method",
        "mesh_octree_resolution",
        "mesh_num_chunks",
        "mesh_udf_mc_tile_cells",
        "mesh_udf_brick_cells",
        "mesh_udf_cull_margin",
        "mesh_udf_query_batch_size",
        "mesh_udf_normal_band_voxels",
        "mesh_udf_reference_resolution",
        "test_sample",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    if args.bounds_head_ckpt is not None:
        bounds_head_path = os.path.abspath(args.bounds_head_ckpt)
        if not os.path.isfile(bounds_head_path):
            raise FileNotFoundError(f"--bounds-head-ckpt does not exist: {bounds_head_path}")
        cfg.bounds_head_ckpt = bounds_head_path

    if args.test_dataset is not None:
        if args.test_dataset not in cfg.data.test_datasets:
            available = ", ".join(cfg.data.test_datasets.keys())
            raise ValueError(f"Unknown --test-dataset '{args.test_dataset}'; available: {available}")
        cfg.data.test_datasets = {args.test_dataset: cfg.data.test_datasets[args.test_dataset]}
    if args.test_list is not None:
        test_datasets = list(cfg.data.test_datasets.values())
        if len(test_datasets) != 1:
            raise ValueError("--test-list requires exactly one configured test dataset")
        test_datasets[0].params.list_path = args.test_list
        cfg.data.test_batch_size = 1

    data_cfg = cfg.data
    devices = args.devices if args.devices is not None else int(cfg.gpus)
    validate(torch, devices, args.device)
    base_output_dir = args.output_dir or cfg.output_dir
    guidance_scales = args.test_guidance_scales or [float(cfg.get("test_guidance_scale", 1.0))]
    bounds_paddings = args.mesh_bounds_paddings or [float(cfg.get("mesh_bounds_padding", 0.05))]

    for guidance_scale in guidance_scales:
        for bounds_padding in bounds_paddings:
            cfg.test_guidance_scale = guidance_scale
            cfg.mesh_bounds_padding = bounds_padding
            labels = []
            if args.test_guidance_scales:
                labels.append(f"cfg_{guidance_scale:g}")
            if args.mesh_bounds_paddings:
                labels.append(f"padding_{bounds_padding:g}")
            cfg.output_dir = os.path.join(base_output_dir, "_".join(labels)) if labels else base_output_dir
            print(
                f"Testing CFG scale {guidance_scale:g}, bounds padding {bounds_padding:g}; "
                f"output_dir={cfg.output_dir}",
                flush=True,
            )

            datamodule = Nova3RDataModule(data_cfg)
            module = build_lightning_module(cfg, model)
            os.makedirs(cfg.output_dir, exist_ok=True)
            logger = TensorBoardLogger(save_dir=cfg.output_dir, name="nova3r_training")
            trainer = pl.Trainer(
                accelerator=args.device,
                devices=devices,
                strategy=(
                    DDPStrategy(timeout=timedelta(seconds=args.ddp_timeout_seconds))
                    if devices > 1
                    else "auto"
                ),
                logger=logger,
                precision=cfg.amp_dtype,
            )
            trainer.test(module, datamodule=datamodule)
            del trainer, module, datamodule
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Unit tests for SceneBoundsHead and ShapeVAE/ShapeVAEDecoder integration."""

from pathlib import Path

import torch

from nova3r.heads.hunyuan_model.autoencoders.bounds_head import (
    SceneBoundsHead,
    bounds_iou_and_giou_3d,
    bounds_loss,
    pad_bounds,
    unpad_stored_bounds,
)
from nova3r.heads.hunyuan_model.autoencoders.model import ShapeVAE, ShapeVAEDecoder


def _tiny_vae_kwargs(**extra):
    params = dict(
        num_latents=16,
        embed_dim=8,
        width=32,
        heads=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        pc_size=32,
        pc_sharpedge_size=0,
        point_feats=4,
        num_freqs=2,
        include_pi=False,
        qkv_bias=False,
        qk_norm=True,
        geo_decoder_mlp_expand_ratio=2,
        geo_decoder_downsample_ratio=1,
        geo_decoder_ln_post=True,
    )
    params.update(extra)
    return params


def test_pad_and_unpad_roundtrip():
    unpadded = torch.tensor([[-1.2, -0.5, -0.8, 0.8, 0.4, 0.9]])
    padded = pad_bounds(unpadded, padding=0.1)
    recovered = unpad_stored_bounds(padded, stored_padding=0.1)
    assert torch.allclose(recovered, unpadded, atol=1e-6)


def test_iou_giou_and_loss_gradients():
    target = torch.tensor([[-1.0, -0.5, -0.8, 1.0, 0.5, 0.8]])
    iou_exact, giou_exact = bounds_iou_and_giou_3d(target, target)
    assert torch.allclose(iou_exact, torch.ones_like(iou_exact), atol=1e-6)
    assert torch.allclose(giou_exact, torch.ones_like(giou_exact), atol=1e-6)

    pred = torch.tensor([[-0.9, -0.4, -0.7, 1.1, 0.6, 0.9]], requires_grad=True)
    loss, details = bounds_loss(pred, target, giou_weight=0.5, under_coverage_weight=0.2)
    assert 0.0 < details["iou_3d"] < 1.0
    assert details["loss"] > 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_scene_bounds_head_forward_and_checkpoint(tmp_path: Path):
    head = SceneBoundsHead(
        latent_dim=32,
        hidden_dim=16,
        num_queries=4,
        num_layers=2,
        num_heads=4,
        mlp_expand_ratio=2,
    )
    latents = torch.randn(3, 16, 32)
    out = head(latents)
    assert out.shape == (3, 6)
    assert (out[:, 3:] > out[:, :3]).all()

    padded = head(latents, padding=0.1)
    assert torch.allclose(padded, pad_bounds(out, 0.1), atol=1e-6)

    ckpt = tmp_path / "bounds_head.ckpt"
    torch.save({"config": head.config, "state_dict": head.state_dict()}, ckpt)
    loaded = SceneBoundsHead.from_checkpoint(ckpt)
    loaded.eval()
    head.eval()
    with torch.no_grad():
        assert torch.allclose(head(latents), loaded(latents), atol=1e-6)


def test_shape_vae_and_decoder_parallel_bounds_head(tmp_path: Path):
    # Default: disabled and backwards-compatible.
    vae_default = ShapeVAE(**_tiny_vae_kwargs())
    assert vae_default.bounds_head is None

    dec = ShapeVAEDecoder(
        **_tiny_vae_kwargs(
            predict_bounds=True,
            bounds_head_cfg={"hidden_dim": 16, "num_queries": 4, "num_layers": 1, "num_heads": 4},
        )
    )
    raw_latents = torch.randn(2, 16, 8)
    decoded = dec.decode(raw_latents)
    bounds = dec.decode_bounds(decoded, padding=0.05)
    assert bounds.shape == (2, 6)
    assert (bounds[:, 3:] > bounds[:, :3]).all()

    # Attach a standalone bounds-head checkpoint onto a frozen decoder without predict_bounds.
    ckpt = tmp_path / "standalone_bounds.ckpt"
    torch.save({"config": dec.bounds_head.config, "state_dict": dec.bounds_head.state_dict()}, ckpt)
    dec_plain = ShapeVAEDecoder(**_tiny_vae_kwargs())
    dec_plain.load_bounds_head(ckpt)
    dec.eval()
    dec_plain.eval()
    with torch.no_grad():
        assert torch.allclose(dec.decode_bounds(decoded), dec_plain.decode_bounds(decoded), atol=1e-6)


def test_online_lightning_bounds_module_and_checkpoint_stripping(tmp_path: Path):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from torch.utils.data import DataLoader, Dataset

    from scripts.training.train_bounds_head import BoundsHeadLightningModule

    class _DummyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = 16
            self.in_channels = 8
            self.latent_scale_factor = 1.0
            self.dummy = torch.nn.Linear(8, 8)

        def forward(self, x, t, contexts, visible_geometry_latents=None, **kwargs):
            return self.dummy(x) * 0.1

        def forward_with_cfg(self, x, t, contexts, visible_geometry_latents=None, guidance_scale=1.0, **kwargs):
            return self.dummy(x) * 0.1

    class _DummyDataset(Dataset):
        def __init__(self, n: int, dataset_name: str, with_posterior: bool):
            self.n = n
            self.dataset_name = dataset_name
            self.with_posterior = with_posterior

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            item = {
                "index": idx,
                "sample_id": f"{self.dataset_name}:{idx}",
                "dataset": self.dataset_name,
                "tokens": torch.randn(4, 8),
                "vis_latent": torch.randn(16, 8),
                "gt_bounds": torch.tensor([-1.0, -0.5, -0.8, 1.0, 0.5, 0.8], dtype=torch.float32),
                "grid_size": torch.tensor([2, 2], dtype=torch.long),
                "backbone": torch.tensor(2, dtype=torch.long),
                "includes_cls": torch.tensor(True),
            }
            if self.with_posterior:
                item["gt_latent_posterior_mean"] = torch.randn(16, 8)
                item["gt_latent_posterior_logvar"] = torch.full((16, 8), -4.0)
            return item

    dec = ShapeVAEDecoder(**_tiny_vae_kwargs())
    head = SceneBoundsHead(latent_dim=32, hidden_dim=16, num_queries=4, num_layers=1, num_heads=4, mlp_expand_ratio=2)
    out_dir = tmp_path / "onestep_run"
    module = BoundsHeadLightningModule(
        dit_model=_DummyDiT(),
        vae_decoder=dec,
        bounds_head=head,
        output_dir=out_dir,
        t_min=0.5,
        t_max=1.0,
        val_steps=2,
        val_guidance_scale=2.0,
        decode_batch_size=2,
        warmup_steps=1,
        total_steps=4,
        cache_val_in_ram=True,
        log_print_every_n_steps=1,
    )

    train_loader = DataLoader(_DummyDataset(4, "3dfront", with_posterior=True), batch_size=2)
    val_loader = DataLoader(_DummyDataset(2, "scannetpp", with_posterior=False), batch_size=2)

    logger = TensorBoardLogger(save_dir=str(out_dir), name="bounds_head_training")
    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="epoch{epoch:02d}-val_iou{val/iou_3d:.4f}",
        auto_insert_metric_name=False,
        save_top_k=1,
        save_last=True,
        save_weights_only=True,
        monitor="val/iou_3d",
        mode="max",
    )
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=[ckpt_cb],
        check_val_every_n_epoch=1,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        enable_progress_bar=False,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Verify standalone SceneBoundsHead checkpoint, summary.json, TensorBoard events, and stripped PL ckpt.
    best_head_path = out_dir / "best_bounds_head.ckpt"
    assert best_head_path.is_file()
    assert (out_dir / "summary.json").is_file()
    loaded_head = SceneBoundsHead.from_checkpoint(best_head_path)
    assert loaded_head(torch.randn(2, 16, 32)).shape == (2, 6)

    pl_ckpt_files = list((out_dir / "checkpoints").glob("*.ckpt"))
    assert pl_ckpt_files, "Expected Lightning checkpoints to be saved"
    for ckpt_file in pl_ckpt_files:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        keys = list(payload["state_dict"].keys())
        assert keys and all(k.startswith("bounds_head.") for k in keys)

    tb_events = list((out_dir / "bounds_head_training").rglob("events.out.tfevents.*"))
    assert tb_events, "Expected TensorBoard event file to be written"

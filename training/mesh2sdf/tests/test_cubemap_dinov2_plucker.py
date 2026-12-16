"""Tests for cubemap DINOv2 feature loading, cubemap Plucker rays, and coordinate frames."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nova3r.models.hy3dshape.models.denoisers.hunyuandit import (
    CUBEMAP_FACE_ROTATIONS,
    HunYuanDiTPlain,
    make_cubemap_plucker_grid,
    make_equirectangular_plucker_grid,
)
from training.mesh2sdf.data.sdf_dataset_mixin import SDFDatasetMixin


def _tiny_dit(**overrides) -> HunYuanDiTPlain:
    params = dict(
        input_size=16,
        in_channels=8,
        hidden_size=32,
        context_dim=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        norm_type="layer",
        qk_norm_type="rms",
        qk_norm=True,
        qkv_bias=False,
        text_len=64,
        with_decoupled_ca=False,
        use_pos_emb=False,
        use_attention_pooling=False,
        num_moe_layers=0,
        visible_geometry_dim=8,
        plucker_ray_dim=6,
        use_panorama_plucker=True,
        panorama_input_size=(32, 64),
        panorama_patch_size=16,
    )
    params.update(overrides)
    return HunYuanDiTPlain(**params)


class CubemapPluckerAndLoadingTests(unittest.TestCase):
    def test_equirectangular_plucker_coordinate_frames(self):
        opencv = make_equirectangular_plucker_grid((4, 8), 1)
        opencv_explicit = make_equirectangular_plucker_grid((4, 8), 1, coordinate_frame="opencv")
        hunyuan = make_equirectangular_plucker_grid((4, 8), 1, coordinate_frame="hunyuan")

        torch.testing.assert_close(opencv, opencv_explicit)
        expected = opencv * torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
        torch.testing.assert_close(hunyuan, expected)
        # Moment o x d is zero for camera-centered rays; direction has unit length.
        torch.testing.assert_close(hunyuan[:, :3], torch.zeros_like(hunyuan[:, :3]))
        torch.testing.assert_close(
            torch.linalg.norm(hunyuan[:, 3:], dim=-1),
            torch.ones(32),
            atol=1e-6,
            rtol=0.0,
        )

    def test_cubemap_plucker_matches_generate_py_geometry_and_hunyuan_frame(self):
        cubemap_dir = REPO_ROOT / "scripts" / "data" / "cubemap"
        if str(cubemap_dir) not in sys.path:
            sys.path.insert(0, str(cubemap_dir))
        import utils3d
        from generate import get_panorama_cameras, get_polyhedron_vertices, unproject_cv

        grid_side = 5
        fov = 90.0
        uv = utils3d.np.uv_map((grid_side, grid_side))
        verts = get_polyhedron_vertices("cube")
        extrinsics, intrinsics = get_panorama_cameras(verts, fov=fov)

        rays_cv = make_cubemap_plucker_grid(
            (grid_side, grid_side),
            patch_size=1,
            face_indices=(0, 1, 2, 3, 4, 5),
            fov=fov,
            includes_cls=False,
            coordinate_frame="opencv",
        )
        self.assertEqual(rays_cv.shape, (6 * grid_side * grid_side, 6))
        torch.testing.assert_close(rays_cv[:, :3], torch.zeros_like(rays_cv[:, :3]))

        for face_idx in range(6):
            ref_dirs = unproject_cv(
                uv,
                np.ones_like(uv[..., 0]),
                intrinsics=intrinsics[face_idx],
                extrinsics=extrinsics[face_idx],
            )
            ref_dirs = ref_dirs / np.linalg.norm(ref_dirs, axis=-1, keepdims=True)
            face_slice = rays_cv[face_idx * 25 : (face_idx + 1) * 25, 3:].reshape(grid_side, grid_side, 3)
            torch.testing.assert_close(
                face_slice,
                torch.from_numpy(ref_dirs.astype(np.float32)),
                atol=1e-6,
                rtol=0.0,
            )

        # Verify Hunyuan rotation (+X right, +Y up, -Z forward) on face centers:
        # face 4 = front (-Z), face 5 = back (+Z), face 3 = up (+Y), face 2 = down (-Y),
        # face 0 = right (+X), face 1 = left (-X).
        rays_hy = make_cubemap_plucker_grid(
            (grid_side, grid_side),
            patch_size=1,
            face_indices=(4, 0, 5, 1, 3, 2),
            fov=fov,
            includes_cls=True,
            coordinate_frame="hunyuan",
        )
        tokens_per_face = grid_side * grid_side + 1
        self.assertEqual(rays_hy.shape, (6 * tokens_per_face, 6))
        expected_centers = [
            [0.0, 0.0, -1.0],  # face 4: front -> -Z
            [1.0, 0.0, 0.0],   # face 0: right -> +X
            [0.0, 0.0, 1.0],   # face 5: back -> +Z
            [-1.0, 0.0, 0.0],  # face 1: left -> -X
            [0.0, 1.0, 0.0],   # face 3: up -> +Y
            [0.0, -1.0, 0.0],  # face 2: down -> -Y
        ]
        center_patch_offset = 1 + (grid_side // 2) * grid_side + (grid_side // 2)
        cls_rays = []
        for slot, expected_dir in enumerate(expected_centers):
            face_block = rays_hy[slot * tokens_per_face : (slot + 1) * tokens_per_face]
            # Index 0 of each face is CLS with the mean Plucker ray of that face.
            expected_cls = face_block[1:].mean(dim=0)
            torch.testing.assert_close(face_block[0], expected_cls, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(face_block[0, :3], torch.zeros(3))
            cls_dir = face_block[0, 3:]
            cls_norm = torch.linalg.norm(cls_dir)
            self.assertGreater(cls_norm.item(), 0.5)
            self.assertLess(cls_norm.item(), 0.99)
            torch.testing.assert_close(
                cls_dir / cls_norm,
                torch.tensor(expected_dir, dtype=torch.float32),
                atol=1e-6,
                rtol=0.0,
            )
            cls_rays.append(face_block[0])
            torch.testing.assert_close(
                face_block[center_patch_offset, 3:],
                torch.tensor(expected_dir, dtype=torch.float32),
                atol=1e-6,
                rtol=0.0,
            )

        # Every face's CLS Plucker ray must be distinct from all other faces' CLS rays.
        for i in range(len(cls_rays)):
            for j in range(i + 1, len(cls_rays)):
                self.assertGreater(torch.linalg.norm(cls_rays[i] - cls_rays[j]).item(), 1.0)

        # Legacy zero CLS mode remains available when explicitly requested.
        rays_hy_zero = make_cubemap_plucker_grid(
            (grid_side, grid_side),
            patch_size=1,
            face_indices=(4, 0, 5, 1, 3, 2),
            fov=fov,
            includes_cls=True,
            coordinate_frame="hunyuan",
            cls_mode="zero",
        )
        for slot in range(6):
            face_block = rays_hy_zero[slot * tokens_per_face : (slot + 1) * tokens_per_face]
            torch.testing.assert_close(face_block[0], torch.zeros(6))

    def test_patch_pooling_averages_all_rays_in_patch(self):
        grid_side = 5
        patch_size = 14
        face_res = grid_side * patch_size
        faces = (4, 0, 5, 1, 3, 2)

        pixel_rays = make_cubemap_plucker_grid(
            (face_res, face_res),
            patch_size=1,
            face_indices=faces,
            fov=90.0,
            includes_cls=False,
            coordinate_frame="hunyuan",
        )
        pooled_rays = make_cubemap_plucker_grid(
            (face_res, face_res),
            patch_size=patch_size,
            face_indices=faces,
            fov=90.0,
            includes_cls=True,
            coordinate_frame="hunyuan",
            cls_mode="mean",
        )
        midpoint_rays = make_cubemap_plucker_grid(
            (grid_side, grid_side),
            patch_size=1,
            face_indices=faces,
            fov=90.0,
            includes_cls=True,
            coordinate_frame="hunyuan",
            cls_mode="mean",
        )

        # Manually average every patch_size x patch_size block of pixel rays per face.
        expected_blocks = []
        per_face_pixels = face_res * face_res
        for slot in range(len(faces)):
            pix = pixel_rays[slot * per_face_pixels : (slot + 1) * per_face_pixels]
            pix_grid = pix.reshape(grid_side, patch_size, grid_side, patch_size, 6)
            patch_means = pix_grid.mean(dim=(1, 3)).reshape(-1, 6)
            face_mean = pix.mean(dim=0, keepdim=True)
            expected_blocks.append(torch.cat((face_mean, patch_means), dim=0))
        expected = torch.cat(expected_blocks, dim=0)
        torch.testing.assert_close(pooled_rays, expected, atol=1e-5, rtol=0.0)
        # Pooled rays must differ from single-midpoint-per-patch rays.
        self.assertFalse(torch.allclose(pooled_rays, midpoint_rays, atol=1e-4, rtol=0.0))

        # Equirectangular patch pooling also averages all pixel rays per patch.
        erp_h, erp_w = 4, 8
        erp_pixels = make_equirectangular_plucker_grid(
            (erp_h * patch_size, erp_w * patch_size), 1, coordinate_frame="opencv"
        )
        erp_pooled = make_equirectangular_plucker_grid(
            (erp_h * patch_size, erp_w * patch_size), patch_size, coordinate_frame="opencv"
        )
        erp_mid = make_equirectangular_plucker_grid((erp_h, erp_w), 1, coordinate_frame="opencv")
        expected_erp = (
            erp_pixels.reshape(erp_h, patch_size, erp_w, patch_size, 6)
            .mean(dim=(1, 3))
            .reshape(-1, 6)
        )
        torch.testing.assert_close(erp_pooled, expected_erp, atol=1e-5, rtol=0.0)
        self.assertFalse(torch.allclose(erp_pooled, erp_mid, atol=1e-4, rtol=0.0))

        # Realistic 518x518 DINOv2 cubemap face (37x37 patches of 14x14 pixels):
        # verify shape, distinct face CLS rays, and CLS norm < center patch norm.
        rays_518 = make_cubemap_plucker_grid(
            (518, 518),
            patch_size=14,
            face_indices=faces,
            fov=90.0,
            includes_cls=True,
            coordinate_frame="hunyuan",
            cls_mode="mean",
        )
        tokens_per_face_518 = 37 * 37 + 1
        self.assertEqual(rays_518.shape, (6 * tokens_per_face_518, 6))
        center_idx_518 = 1 + 18 * 37 + 18
        expected_90deg_face_mean = math.log(2.0 + math.sqrt(3.0)) - math.pi / 6.0
        for slot in range(6):
            block = rays_518[slot * tokens_per_face_518 : (slot + 1) * tokens_per_face_518]
            cls_norm = torch.linalg.norm(block[0, 3:]).item()
            center_norm = torch.linalg.norm(block[center_idx_518, 3:]).item()
            self.assertAlmostEqual(cls_norm, expected_90deg_face_mean, places=4)
            self.assertGreater(center_norm, 0.999)
            self.assertLess(cls_norm, center_norm)

    def test_mixin_loads_equirectangular_and_cubemap_with_face_reordering(self):
        # 1. Equirectangular backward compatibility
        erp_ckpt = {
            "patch_features": torch.randn(3 * 6 + 1, 32, dtype=torch.float16),
            "grid_size": [3, 6],
            "includes_cls_token": True,
            "projection": "equirectangular",
            "model": "facebook/dinov2-large",
        }
        erp_out = SDFDatasetMixin._load_panorama_image_features(
            erp_ckpt, Path("erp.pt"), subseq_ids=(4, 0, 5, 1, 3, 2)
        )
        self.assertEqual(tuple(erp_out["image_features"].shape), (19, 32))
        self.assertEqual(erp_out["image_feature_projection"].item(), 0)
        self.assertEqual(erp_out["image_feature_patch_size"].item(), 14)
        self.assertNotIn("image_feature_face_indices", erp_out)

        # 2. Cubemap loading with subseq_ids permutation
        raw = torch.arange(6 * 10 * 32, dtype=torch.float32).reshape(6, 10, 32).half()
        cube_ckpt = {
            "patch_features": raw,
            "cls_features": raw[:, 0, :],
            "grid_size": [3, 3],
            "patch_size": 14,
            "includes_cls_token": True,
            "projection": "cubemap",
            "fov": 90.0,
            "face_indices": [0, 1, 2, 3, 4, 5],
            "model": "facebook/dinov2-large",
        }
        order = (4, 0, 5, 1, 3, 2)
        cube_out = SDFDatasetMixin._load_panorama_image_features(
            cube_ckpt, Path("cube.pt"), subseq_ids=order
        )
        self.assertEqual(tuple(cube_out["image_features"].shape), (60, 32))
        self.assertEqual(cube_out["image_feature_projection"].item(), 1)
        self.assertEqual(cube_out["image_feature_patch_size"].item(), 14)
        self.assertEqual(tuple(cube_out["image_feature_face_indices"].tolist()), order)
        self.assertAlmostEqual(cube_out["image_feature_fov"].item(), 90.0)
        # First block must match stored face 4.
        torch.testing.assert_close(cube_out["image_features"][:10], raw[4].float())
        torch.testing.assert_close(cube_out["image_features"][10:20], raw[0].float())

    def test_hunyuandit_backward_compat_and_cubemap_forward(self):
        torch.manual_seed(0)
        model_default = _tiny_dit()
        self.assertEqual(model_default.plucker_coordinate_frame, "opencv")
        self.assertEqual(model_default.plucker_patch_pooling, "cubemap")
        self.assertEqual(model_default.cubemap_cls_plucker_mode, "mean")

        model_hunyuan = _tiny_dit(plucker_coordinate_frame="hunyuan")
        model_legacy = _tiny_dit(
            plucker_coordinate_frame="opencv",
            plucker_patch_pooling="none",
            cubemap_cls_plucker_mode="zero",
        )
        model_erp_pooled = _tiny_dit(
            plucker_coordinate_frame="opencv",
            plucker_patch_pooling="all",
        )
        model_cube_midpoint = _tiny_dit(
            plucker_coordinate_frame="hunyuan",
            plucker_patch_pooling="none",
            cubemap_cls_plucker_mode="mean",
        )
        model_cube_zero_cls = _tiny_dit(
            plucker_coordinate_frame="hunyuan",
            plucker_patch_pooling="cubemap",
            cubemap_cls_plucker_mode="zero",
        )
        # Exact state_dict compatibility: old checkpoint loads cleanly into new model and vice versa.
        for m in (model_hunyuan, model_legacy, model_erp_pooled, model_cube_midpoint, model_cube_zero_cls):
            m.load_state_dict(model_default.state_dict(), strict=True)
        with torch.no_grad():
            nn_w = torch.randn_like(model_default.plucker_embedder.weight)
            nn_b = torch.randn_like(model_default.plucker_embedder.bias)
            for m in (
                model_default,
                model_hunyuan,
                model_legacy,
                model_erp_pooled,
                model_cube_midpoint,
                model_cube_zero_cls,
            ):
                m.plucker_embedder.weight.copy_(nn_w)
                m.plucker_embedder.bias.copy_(nn_b)
                m.eval()

        # Legacy ERP batch without projection/face_indices/fov keys still runs identically
        # to the original panorama model (even when patch_size is present in contexts).
        x = torch.randn(2, 16, 8)
        t = torch.tensor([0.2, 0.8])
        vis = torch.randn(2, 16, 8)
        legacy_contexts = {
            "main": torch.randn(2, 3 * 6 + 1, 32),
            "backbone": torch.tensor([2, 2], dtype=torch.uint8),
            "grid_size": torch.tensor([[3, 6], [3, 6]], dtype=torch.long),
            "includes_cls_token": torch.tensor([True, True], dtype=torch.bool),
        }
        legacy_contexts_with_patch = {
            **legacy_contexts,
            "patch_size": torch.tensor([14, 14], dtype=torch.long),
        }
        with torch.no_grad():
            y_erp_cv = model_default(x, t, legacy_contexts, visible_geometry_latents=vis)
            y_erp_cv_with_patch = model_default(x, t, legacy_contexts_with_patch, visible_geometry_latents=vis)
            y_erp_legacy = model_legacy(x, t, legacy_contexts, visible_geometry_latents=vis)
            y_erp_pooled = model_erp_pooled(x, t, legacy_contexts_with_patch, visible_geometry_latents=vis)
            y_erp_hy = model_hunyuan(x, t, legacy_contexts, visible_geometry_latents=vis)
        self.assertEqual(tuple(y_erp_cv.shape), (2, 16, 8))
        torch.testing.assert_close(y_erp_cv, y_erp_legacy, atol=0.0, rtol=0.0)
        torch.testing.assert_close(y_erp_cv, y_erp_cv_with_patch, atol=0.0, rtol=0.0)
        self.assertFalse(torch.allclose(y_erp_cv, y_erp_pooled))
        self.assertFalse(torch.allclose(y_erp_cv, y_erp_hy))

        # Collated cubemap batch through _prepare_lightning_batch + forward + forward_with_cfg.
        samples = []
        for _ in range(2):
            raw = torch.randn(6, 10, 32, dtype=torch.float16)
            item = SDFDatasetMixin._load_panorama_image_features(
                {
                    "patch_features": raw,
                    "grid_size": [3, 3],
                    "patch_size": 14,
                    "includes_cls_token": True,
                    "projection": "cubemap",
                    "fov": 90.0,
                    "face_indices": [0, 1, 2, 3, 4, 5],
                    "model": "facebook/dinov2-large",
                },
                Path("sample.pt"),
                subseq_ids=(4, 0, 5, 1, 3, 2),
            )
            item["gt_latents"] = torch.randn(16, 8)
            item["visible_geometry_latents"] = torch.randn(16, 8)
            samples.append(item)

        batch = default_collate(samples)
        contexts, gt_latents, vis_latents = model_hunyuan._prepare_lightning_batch(batch, 0)
        self.assertEqual(contexts["patch_size"].tolist(), [14, 14])
        with torch.no_grad():
            y_cube_cv = model_default.forward_with_cfg(
                gt_latents, t, contexts, visible_geometry_latents=vis_latents, guidance_scale=3.0
            )
            y_cube_hy = model_hunyuan.forward_with_cfg(
                gt_latents, t, contexts, visible_geometry_latents=vis_latents, guidance_scale=3.0
            )
            y_cube_midpoint = model_cube_midpoint.forward_with_cfg(
                gt_latents, t, contexts, visible_geometry_latents=vis_latents, guidance_scale=3.0
            )
            y_cube_zero_cls = model_cube_zero_cls.forward_with_cfg(
                gt_latents, t, contexts, visible_geometry_latents=vis_latents, guidance_scale=3.0
            )
        self.assertEqual(tuple(y_cube_hy.shape), (2, 16, 8))
        self.assertTrue(torch.isfinite(y_cube_hy).all())
        self.assertFalse(torch.allclose(y_cube_cv, y_cube_hy))
        # Verify both patch-ray averaging and distinct CLS Plucker rays affect cubemap forward.
        self.assertFalse(torch.allclose(y_cube_hy, y_cube_midpoint))
        self.assertFalse(torch.allclose(y_cube_hy, y_cube_zero_cls))

        # Verify that identical CLS tokens across faces receive 6 distinct Plucker embeddings.
        captured_cond = []
        orig_block0 = model_hunyuan.blocks[0]

        class _CaptureBlock(torch.nn.Module):
            def forward(self, bx, bc, bcond, **kwargs):
                captured_cond.append(bcond.detach().clone())
                return orig_block0(bx, bc, bcond, **kwargs)

        model_hunyuan.blocks[0] = _CaptureBlock()
        try:
            zero_contexts = dict(contexts, main=torch.zeros_like(contexts["main"]))
            with torch.no_grad():
                model_hunyuan(gt_latents, t, zero_contexts, visible_geometry_latents=vis_latents)
        finally:
            model_hunyuan.blocks[0] = orig_block0

        cls_embeddings = captured_cond[0][0, ::10]  # [6, context_dim]
        self.assertEqual(tuple(cls_embeddings.shape), (6, 32))
        for i in range(6):
            for j in range(i + 1, 6):
                self.assertFalse(torch.allclose(cls_embeddings[i], cls_embeddings[j], atol=1e-5))


if __name__ == "__main__":
    unittest.main()

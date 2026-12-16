"""Geometry filtering and explicit normal conditioning regression checks."""
import unittest
import numpy as np
import torch
from scripts.inference.predict_panorama import filter_geometry_distance, filter_geometry_genrecon, robust_geometry_bounds, normalize_predicted_geometry
from nova3r.utils.depth_surface import sample_depth_pointmap_for_vae


class GeometryTests(unittest.TestCase):
    def test_camera_origin_normalization_matches_training_for_offcenter_room(self):
        points = torch.tensor([[-1.,-2.,-1.],[9.,1.,5.],[0.,0.,0.]])
        normalized = normalize_predicted_geometry(points, 'cube', True)
        torch.testing.assert_close(normalized, points * .2)
        torch.testing.assert_close(normalized[-1], torch.zeros(3))
        old = normalize_predicted_geometry(points, 'cube', False)
        self.assertFalse(torch.allclose(old[-1], torch.zeros(3)))
        # Both methods use the same scale; the distinction is camera translation.
        torch.testing.assert_close(old[1]-old[0],normalized[1]-normalized[0])

    def test_robust_bounds_ignore_extreme_points_and_respect_vertical_axis(self):
        rng = np.random.default_rng(4)
        points = np.r_[rng.normal(size=(10000,3)), [[100,100,100]]]
        bounds, _ = robust_geometry_bounds(points, 'hunyuan', 0)
        self.assertTrue((bounds[3:] < 5).all())
        flipped = points * [1,-1,1]
        other, _ = robust_geometry_bounds(flipped, 'opencv', 0)
        np.testing.assert_allclose(other, np.r_[bounds[0],-bounds[4],bounds[2],bounds[3],-bounds[1],bounds[5]],atol=1e-10)

    def test_genrecon_filters_isolated_point_and_preserves_source_indices(self):
        points = np.r_[np.random.default_rng(8).normal(0,.01,(1000,3)), [[10,10,10]], [[np.nan,0,0]]]
        filtered, stats, mask = filter_geometry_genrecon(points)
        self.assertFalse(mask[-1])
        self.assertFalse(mask[-2])
        self.assertGreater(mask.sum(), 900)
        np.testing.assert_array_equal(filtered, points[mask])
        self.assertEqual(stats['retained_points'], int(mask.sum()))

    def test_full_geometry_mask_preserves_pixel_indices(self):
        points = np.random.default_rng(1).normal(0, .01, (1000, 3))
        points = np.concatenate([points, [[100,100,100], [np.nan,0,0]]])
        filtered, stats, mask = filter_geometry_distance(points, return_mask=True)
        np.testing.assert_array_equal(filtered, points[mask])
        self.assertFalse(mask[-1])
        self.assertFalse(mask[-2])
        self.assertEqual(stats['valid_points'], 1001)
        self.assertEqual(stats['retained_points'], int(mask.sum()))

    def test_sampler_uses_supplied_normals_and_rejects_invalid_pairs(self):
        xyz = torch.arange(1,49,dtype=torch.float32).reshape(1,16,3)
        normals = torch.tensor([0.,2.,0.]).expand_as(xyz).clone()
        xyz[0,0] = float('nan')
        normals[0,1] = 0
        # Invalid neighboring pixels must not invalidate good head normals.
        result = sample_depth_pointmap_for_vae(xyz,None,1,4,4,14,0,3,
            normalization='none',seed=42,normals=normals)
        self.assertEqual(result.shape,(1,14,6))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result[0,:,3:],torch.tensor([0.,1.,0.]).expand(14,3))
        self.assertEqual(set(result[0,:,0].tolist()),set(xyz[0,2:,0].tolist()))
        again = sample_depth_pointmap_for_vae(xyz,None,1,4,4,14,0,3,
            normalization='none',seed=42,normals=normals)
        torch.testing.assert_close(result,again)

    def test_distance_filter_keeps_sparse_points_and_rejects_dense_far_cluster(self):
        rng = np.random.default_rng(2)
        main = rng.normal([0,0,2], .1, (1000,3))
        sparse = np.array([[3.,0.,2.], [-3.,0.,2.], [0.,4.,2.]])
        far_cluster = rng.normal([0,0,100], .001, (100,3))
        points = np.concatenate([main,sparse,far_cluster])
        _, stats, mask = filter_geometry_distance(points, return_mask=True)
        self.assertTrue(mask[:1003].all())
        self.assertFalse(mask[1003:].any())
        self.assertEqual(stats['removed_points'], 100)
        _, _, disabled = filter_geometry_distance(points, 0, return_mask=True)
        self.assertTrue(disabled.all())


if __name__ == '__main__':
    unittest.main()

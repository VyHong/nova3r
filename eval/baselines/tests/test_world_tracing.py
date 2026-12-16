"""Native layered XYZ filtering and isolated worker protocol regression tests."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch
import numpy as np
from PIL import Image
from eval.baselines.adapters.world_tracing import WorldTracingAdapter, reproject_layer_ranges, valid_layer_points
from eval.baselines.adapters.world_tracing_worker import prepare_rgba


class WorldTracingTests(unittest.TestCase):
    def test_filter_preserves_all_layers_and_rejects_invalid_pixels(self):
        points = np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3) + 1
        points[0, 0, 0] = 0
        points[1, 0, 1] = np.nan
        mask = np.array([[True, True, False], [True, True, True]])
        expected = np.concatenate([points[0, 0, 1:2], points[0, 1],
                                   points[1, 0, :1], points[1, 1]])
        np.testing.assert_array_equal(valid_layer_points(points, mask), expected)
        with self.assertRaises(ValueError):
            valid_layer_points(points, np.ones((3, 2)))

    def test_worker_request_excludes_gt_and_transforms_camera_xyz(self):
        adapter = WorldTracingAdapter.__new__(WorldTracingAdapter)
        adapter.face_order = ['0']
        adapter.seed = 42
        adapter.process = SimpleNamespace(stdin=io.StringIO())
        # No actual child process, so destructor must not attempt cleanup.
        process = adapter.process
        points = np.array([[[[1., 2., 3.], [4., 5., 6.]]],
                           [[[7., 8., 9.], [10., 11., 12.]]]], dtype=np.float32)
        extrinsic = np.eye(4)
        extrinsic[:3, 3] = [10, 20, 30]
        def reply():
            request = json.loads(process.stdin.getvalue())
            self.assertEqual(set(request), {'paths', 'output', 'seed'})
            self.assertEqual(request['seed'], 54)
            output = Path(request['output'])/'0.npy'
            np.save(output, points)
            return {'outputs': [str(output)]}
        adapter._read_reply = reply
        try:
            with patch('eval.baselines.adapters.world_tracing.load_cameras',
                       return_value=([Path('rgb.png')], None, [extrinsic])), \
                 patch('eval.baselines.adapters.world_tracing.load_scannetpp_valid_mask',
                       return_value=np.array([[True, False]])):
                actual = adapter.predict(SimpleNamespace(frame=2))
            np.testing.assert_array_equal(actual, [[-9, -18, -27], [-3, -12, -21]])
            self.assertEqual(adapter.native_face_points, {'0': 2})
        finally:
            del adapter.process

    def test_spherical_reprojection_keeps_layer_ranges_and_pixel_directions(self):
        xyz = np.zeros((2, 2, 4, 3), dtype=np.float32)
        xyz[0, ..., 2] = 2
        xyz[1, ..., 2] = 3
        xyz[1, 0, 0] = np.nan
        projected = reproject_layer_ranges(xyz)
        np.testing.assert_allclose(np.linalg.norm(projected[0], axis=-1), 2, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(projected[1, 1], axis=-1), 3, atol=1e-6)
        self.assertTrue(np.isnan(projected[1, 0, 0]).all())
        self.assertLess(projected[0, 0, 0, 2], 0)
        self.assertGreater(projected[0, 0, 1, 2], 0)

    def test_erp_letterbox_preserves_aspect_and_marks_only_content(self):
        rgba, content = prepare_rgba(Image.new('RGB', (16, 8), (32, 64, 128)), 'erp', 840)
        self.assertEqual(rgba.shape, (840, 840, 4))
        self.assertEqual((content.start, content.stop), (210, 630))
        np.testing.assert_array_equal(rgba[210, 0], [32, 64, 128, 255])
        self.assertEqual(np.count_nonzero(rgba[..., 3]), 840 * 420)
        with self.assertRaisesRegex(ValueError, '2:1'):
            prepare_rgba(Image.new('RGB', (12, 8)), 'erp', 840)

    def test_erp_uses_one_image_and_shared_global_alignment(self):
        from eval.baselines.run import parse_args, single_image_settings
        with tempfile.TemporaryDirectory() as directory:
            argv = ['run', '--model', 'worldtracing', '--input-projection', 'erp', '--erp-root', directory]
            with patch('sys.argv', argv):
                args = parse_args()
            settings = single_image_settings(args)
            self.assertFalse(args.independent_faces)
            self.assertEqual(settings['alignment'], 'global_gt_scale_translation')
            adapter = WorldTracingAdapter.__new__(WorldTracingAdapter)
            adapter.input_projection = 'erp'
            adapter.erp_root = args.erp_root
            adapter.seed = 42
            process = adapter.process = SimpleNamespace(stdin=io.StringIO())
            path = Path(directory) / 'panorama.png'
            extrinsic = np.eye(4)
            extrinsic[0, 3] = 10

            def reply():
                request = json.loads(process.stdin.getvalue())
                self.assertEqual(request['paths'], [str(path)])
                output = Path(request['output']) / '0.npy'
                np.save(output, np.array([[[[1., 2., 3.], [4., 5., 6.]]]], dtype=np.float32))
                return {'outputs': [str(output)]}

            adapter._read_reply = reply
            try:
                with patch('eval.baselines.adapters.world_tracing.load_erp_input',
                           return_value=(path, extrinsic)), patch(
                           'eval.baselines.adapters.world_tracing.load_cameras') as load_faces:
                    actual = adapter.predict(SimpleNamespace(frame=2, dataset_layout='3dfront'))
                load_faces.assert_not_called()
                np.testing.assert_array_equal(actual, [[-9, 2, 3], [-6, 5, 6]])
                self.assertEqual(adapter.last_face_pointclouds, {})
            finally:
                del adapter.process

    def test_centered_chamfer_recovers_large_scale_and_far_world_shift(self):
        from eval.baselines.common import align_prediction_to_target
        from eval.baselines.run import parse_args, single_image_settings, uses_centered_global_alignment, uses_erp_pointmap_alignment
        with tempfile.TemporaryDirectory() as directory:
            argv = ['run', '--model', 'worldtracing', '--input-projection', 'erp',
                    '--erp-root', directory, '--worldtracing-alignment', 'centered-chamfer']
            with patch('sys.argv', argv):
                args = parse_args()
            self.assertFalse(uses_erp_pointmap_alignment(args))
            self.assertTrue(uses_centered_global_alignment(args))
            self.assertEqual(single_image_settings(args)['alignment'], 'centered_global_gt_scale_translation')
        rng = np.random.default_rng(7)
        target = rng.uniform(-3.0, 3.0, size=(2000, 3)).astype(np.float32) + np.array([15.0, -12.0, 4.0], dtype=np.float32)
        true_scale = 8.0
        true_shift = np.array([-40.0, 32.0, -18.0], dtype=np.float32)
        prediction = (target - true_shift) / true_scale
        with patch.dict('os.environ', {'NOVA3R_CHAMFER_KDTREE': '1'}):
            aligned, scale, shift = align_prediction_to_target(
                prediction, target, device='cpu', seed=0, max_iterations=80, lr=0.02, centered_init=True)
            uncentered, _, _ = align_prediction_to_target(
                prediction, target, device='cpu', seed=0, max_iterations=80, lr=0.02, centered_init=False)
        self.assertAlmostEqual(scale, true_scale, delta=0.25)
        np.testing.assert_allclose(shift, true_shift, atol=1.5)
        self.assertLess(np.mean(np.linalg.norm(aligned - target, axis=1)), 0.1)
        self.assertGreater(np.mean(np.linalg.norm(uncentered - target, axis=1)), 1.5)


if __name__ == '__main__':
    unittest.main()

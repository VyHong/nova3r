"""Oracle crop geometry and crash-safe checkpoint regression checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from eval.baselines.common import atomic_json, crop_to_gt_bounds


class GTBoundsTests(unittest.TestCase):
    def test_padding_is_per_side_and_rotation_invariant(self):
        import trimesh
        box = trimesh.creation.box(extents=[2, 4, 6])
        points = np.array([[0, 0, 0], [1.09, 0, 0], [1.11, 0, 0], [0, 2.19, 0], [0, 2.21, 0]])
        rotation = trimesh.transformations.euler_matrix(.3, .7, .2)[:3, :3]
        shift = np.array([17., -8., 2.])
        cropped, details = crop_to_gt_bounds(points @ rotation.T + shift,
                                             box.vertices @ rotation.T + shift, .05)
        np.testing.assert_allclose(cropped, points[[0, 1, 3]] @ rotation.T + shift)
        self.assertEqual(details['points_after'], 3)
        self.assertAlmostEqual(details['removed_fraction'], .4)

    def test_empty_crop_is_an_error(self):
        import trimesh
        with self.assertRaisesRegex(ValueError, 'removed all'):
            crop_to_gt_bounds([[100, 100, 100]], trimesh.creation.box().vertices, .05)

    def test_evaluator_crops_dense_aligned_points_without_refitting_or_cropping_gt(self):
        import trimesh
        from contextlib import ExitStack
        from types import SimpleNamespace
        from eval.baselines import run
        with patch('sys.argv', ['run', '--gt-bounds-padding', '.05', '--visibility-metrics']):
            args = run.parse_args()
        box = trimesh.creation.box(extents=[2, 4, 6])
        vertices = box.vertices + [10, 0, 0]
        sample = SimpleNamespace(key='scene 00001')
        prediction = np.array([[0., 0, 0], [.54, 0, 0], [.56, 0, 0]])
        seen = {}
        def evaluate(pred, target, **kwargs):
            seen.update(pred=pred, target=target, kwargs=kwargs)
            return pred, dict(alignment_scale=1., alignment_shift=[0., 0, 0])
        mocks = dict(resolve_sample=lambda *a, **k: sample,
            sample_points=lambda points, *a: np.asarray(points),
            load_visibility_geometry=lambda *a: (vertices, box.faces, box.faces, Path('mesh.ply')),
            sample_mesh_surface=lambda *a: vertices,
            _panorama_pose=lambda *a: np.eye(4),
            panorama_visibility_mask=lambda *a: np.ones(len(vertices), dtype=bool),
            align_prediction_to_target=lambda pred, *a, **k: (pred * 2 + [10, 0, 0], 2., np.array([10., 0, 0])),
            evaluate_point_clouds=evaluate, compute_visibility_metrics=lambda *a: {})
        with ExitStack() as stack:
            for name, replacement in mocks.items():
                stack.enter_context(patch.object(run, name, replacement))
            row = run.evaluate_sample(args, SimpleNamespace(predict=lambda sample: prediction),
                                      0, ('scene', 1), 1)
        self.assertEqual(row['status'], 'ok')
        np.testing.assert_allclose(seen['pred'], [[10, 0, 0], [11.08, 0, 0]])
        np.testing.assert_array_equal(seen['target'], vertices)
        self.assertTrue(seen['kwargs']['prealigned'])
        self.assertEqual(row['alignment_scale'], 2.)
        self.assertEqual(row['gt_crop']['points_after'], 2)

    def test_interrupted_replace_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.json'
            atomic_json(path, [{'status': 'ok'}])
            with patch('os.replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    atomic_json(path, [])
            self.assertEqual(json.loads(path.read_text()), [{'status': 'ok'}])
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == '__main__':
    unittest.main()

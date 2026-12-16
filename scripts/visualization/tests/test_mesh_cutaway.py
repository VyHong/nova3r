import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mesh_cutaway import clip_ceiling_mesh


class CeilingClipTests(unittest.TestCase):
    def test_colors_interpolate_at_cut_and_preserve_originals(self):
        vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 2]], float)
        colors = np.eye(3)
        out, faces, rgb = clip_ceiling_mesh(
            vertices, [[0, 1, 2]], np.eye(4), 1, vertex_colors=colors)
        np.testing.assert_array_equal(rgb[:3], colors)
        np.testing.assert_allclose(rgb[np.all(out == [0, 0, 1], axis=1)], [[.5, 0, .5]])
        np.testing.assert_allclose(rgb[np.all(out == [1, 0, 1], axis=1)], [[0, .5, .5]])
        self.assertEqual(len(rgb), len(out))

    def test_large_wall_retains_lower_area_and_winding(self):
        vertices = np.array([[0,0,0], [2,0,0], [2,0,2], [0,0,2]], float)
        faces = np.array([[0,1,2], [0,2,3]])
        v, f = clip_ceiling_mesh(vertices, faces, np.eye(4), 1)
        triangles = v[f]
        normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        self.assertAlmostEqual(np.linalg.norm(normals, axis=1).sum()/2, 2)
        self.assertTrue(np.all(normals[:,1] < 0))
        self.assertTrue(np.all(triangles[:,:,2] <= 1))
        # Both source triangles share the same new vertex on their diagonal.
        self.assertEqual(np.count_nonzero(np.all(v == [1,0,1], axis=1)), 1)

    def test_cut_uses_transformed_height(self):
        v = np.array([[0,0,0], [1,0,0], [0,2,0]], float)
        t = np.array([[1,0,0,0], [0,0,-1,0], [0,1,0,3], [0,0,0,1]], float)
        out, f = clip_ceiling_mesh(v, [[0,1,2]], t, 4)
        self.assertTrue(np.all((out[f] @ t[2,:3] + t[2,3]) <= 4))
        self.assertTrue(len(f) > 0)

    def test_on_plane_corner_has_no_degenerate_triangles(self):
        v = np.array([[0,0,1], [1,0,0], [0,0,2]], float)
        out, f = clip_ceiling_mesh(v, [[0,1,2]], np.eye(4), 1)
        self.assertEqual(len(f), 1)
        self.assertEqual(len(set(f[0])), 3)

    def test_all_inside_or_outside(self):
        v = np.array([[0,0,0], [1,0,0], [0,1,0]], float)
        _, f = clip_ceiling_mesh(v, [[0,1,2]], np.eye(4), 1)
        np.testing.assert_array_equal(f, [[0,1,2]])
        _, f = clip_ceiling_mesh(v, [[0,1,2]], np.eye(4), -1)
        self.assertEqual(f.shape, (0,3))


if __name__ == '__main__':
    unittest.main()

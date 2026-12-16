import os
import unittest
from unittest.mock import patch

import torch
from pytorch3d.loss import chamfer_distance as reference

from eval.mv_recon.chamfer_compat import chamfer_distance


class ChamferCompatibilityTests(unittest.TestCase):
    def clouds(self):
        generator = torch.Generator().manual_seed(19)
        return (torch.randn(2, 17, 3, generator=generator),
                torch.randn(2, 23, 3, generator=generator))

    def test_alignment_loss_and_gradients_match_pytorch3d(self):
        x, y = self.clouds()
        expected_x, expected_y = x.clone().requires_grad_(), y.clone().requires_grad_()
        actual_x, actual_y = x.clone().requires_grad_(), y.clone().requires_grad_()
        expected, _ = reference(expected_x, expected_y)
        expected.backward()
        with patch.dict(os.environ, NOVA3R_CHAMFER_KDTREE="1"):
            actual, _ = chamfer_distance(actual_x, actual_y)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_x.grad, expected_x.grad)
        torch.testing.assert_close(actual_y.grad, expected_y.grad)

    def test_unreduced_distances_match_fscore_inputs(self):
        x, y = self.clouds()
        expected, _ = reference(x, y, batch_reduction=None, point_reduction=None)
        with patch.dict(os.environ, NOVA3R_CHAMFER_KDTREE="1"):
            actual, _ = chamfer_distance(x, y, batch_reduction=None, point_reduction=None)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)

    def test_disabled_fallback_preserves_original_call(self):
        x, y = self.clouds()
        with patch.dict(os.environ, NOVA3R_CHAMFER_KDTREE="0"):
            actual, _ = chamfer_distance(x, y)
        expected, _ = reference(x, y)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()

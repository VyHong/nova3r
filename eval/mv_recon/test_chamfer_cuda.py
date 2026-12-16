"""CUDA integration checks for the locally compiled exact Chamfer kernels."""
import os
import unittest
from unittest.mock import patch

import torch
from pytorch3d.loss import chamfer_distance as reference

from eval.mv_recon.chamfer_compat import chamfer_distance


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class CudaChamferTests(unittest.TestCase):
    def test_loss_and_gradients_match_cpu_reference(self):
        generator = torch.Generator().manual_seed(19)
        x = torch.randn(2, 37, 3, generator=generator, requires_grad=True)
        y = torch.randn(2, 53, 3, generator=generator, requires_grad=True)
        expected, _ = reference(x, y)
        expected_gradients = torch.autograd.grad(expected, (x, y))
        a, b = x.detach().cuda().requires_grad_(), y.detach().cuda().requires_grad_()
        with patch.dict(os.environ, NOVA3R_CHAMFER_CUDA='1'):
            actual, _ = chamfer_distance(a, b)
        actual_gradients = torch.autograd.grad(actual, (a, b))
        torch.testing.assert_close(actual.cpu(), expected)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient.cpu(), expected_gradient)

    def test_reductions_and_directional_distances_match(self):
        torch.manual_seed(23)
        x, y = torch.randn(2, 31, 3), torch.randn(2, 43, 3)
        for point in [None, 'mean', 'sum']:
            for batch in [None, 'mean', 'sum']:
                if point is None and batch is not None:
                    continue
                for single in [False, True]:
                    with self.subTest(point=point, batch=batch, single=single):
                        kwargs = dict(point_reduction=point, batch_reduction=batch, single_directional=single)
                        expected, _ = reference(x, y, **kwargs)
                        with patch.dict(os.environ, NOVA3R_CHAMFER_CUDA='1'):
                            actual, _ = chamfer_distance(x.cuda(), y.cuda(), **kwargs)
                        if isinstance(actual, tuple):
                            for a, b in zip(actual, expected):
                                torch.testing.assert_close(a.cpu(), b)
                        else:
                            torch.testing.assert_close(actual.cpu(), expected)

    def test_scale_and_translation_alignment_match_cpu(self):
        from eval.mv_recon.metric import scale_shift_alignment_chamfer

        torch.manual_seed(7)
        x = torch.randn(1, 128, 3)
        y = x * 1.4 + torch.tensor([.2, -.1, .3])
        kwargs = dict(max_iterations=30, lr=.02, num_sample=128, return_transform=True)
        with patch.dict(os.environ, NOVA3R_CHAMFER_CUDA='0', NOVA3R_CHAMFER_KDTREE='1'):
            expected = scale_shift_alignment_chamfer(x, y, **kwargs)
        with patch.dict(os.environ, NOVA3R_CHAMFER_CUDA='1'):
            actual = scale_shift_alignment_chamfer(x.cuda(), y.cuda(), **kwargs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a.cpu(), b, rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()

"""Exact Chamfer backends for installed PyTorch3D and local CUDA builds."""
import os

import torch
from pytorch3d.loss import chamfer_distance as pytorch3d_chamfer_distance
from scipy.spatial import cKDTree


def chamfer_distance(x, y, **kwargs):
    local_cuda = os.environ.get("NOVA3R_CHAMFER_CUDA") == "1"
    if not local_cuda and os.environ.get("NOVA3R_CHAMFER_KDTREE") != "1":
        return pytorch3d_chamfer_distance(x, y, **kwargs)
    # Evaluation uses full, unpadded tensors without normals or batch weights.
    supported = {"batch_reduction", "point_reduction", "norm", "single_directional"}
    if set(kwargs) - supported:
        raise ValueError("Exact Chamfer backends support unpadded point tensors only")
    if kwargs.get("norm", 2) != 2:
        raise ValueError("Exact Chamfer backends require squared Euclidean distance")
    batch_reduction = kwargs.get("batch_reduction", "mean")
    point_reduction = kwargs.get("point_reduction", "mean")
    single = kwargs.get("single_directional", False)
    if x.ndim != 3 or y.ndim != 3 or len(x) != len(y):
        raise ValueError("Expected matching batches of point clouds")

    def directional(source, target):
        if local_cuda:
            from eval.mv_recon.chamfer_cuda import nearest_indices

            indices = nearest_indices(source, target)
            nearest = target.gather(1, indices[..., None].expand(-1, -1, 3))
            return (source - nearest).square().sum(-1)
        # Neighbor selection is discrete in PyTorch3D too. Compute its exact
        # indices on CPU, then use torch distances to retain gradients through
        # the selected points and the scale/translation alignment parameters.
        distances = []
        for a, b in zip(source, target):
            _, indices = cKDTree(b.detach().float().cpu().numpy()).query(
                a.detach().float().cpu().numpy(), k=1, eps=0,
                workers=int(os.environ.get("NOVA3R_CHAMFER_KDTREE_WORKERS", "1")),
            )
            indices = torch.as_tensor(indices, device=b.device, dtype=torch.long)
            distances.append((a - b[indices]).square().sum(-1))
        return torch.stack(distances)

    forward = directional(x, y)
    backward = None if single else directional(y, x)
    if point_reduction is None:
        if batch_reduction is not None:
            raise ValueError("Unreduced points require batch_reduction=None")
        return (forward if single else (forward, backward)), None
    if point_reduction not in ("mean", "sum"):
        raise ValueError("Exact Chamfer backends support mean, sum, or no point reduction")
    result = getattr(forward, point_reduction)(dim=1)
    if backward is not None:
        result = result + getattr(backward, point_reduction)(dim=1)
    if batch_reduction is not None:
        if batch_reduction not in ("mean", "sum"):
            raise ValueError("Invalid Chamfer batch reduction")
        result = getattr(result, batch_reduction)()
    return result, None

"""Build the vendored exact KNN kernels for the current CUDA architecture."""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=None)
def _extension(major, minor):
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parents[2]
    source = root / 'third_party/chamferdist_custom/chamferdist'
    build = root / 'artifacts/cuda_extensions' / f'chamfer_sm{major}{minor}'
    build.mkdir(parents=True, exist_ok=True)
    # Some minimal host images omit libgcc.a. A locally extracted GCC dev
    # package can supply it without installing or replacing system packages.
    gcc_lib = root / "artifacts/cuda_extensions/toolchain/usr/lib/gcc/x86_64-linux-gnu/13"
    ldflags = [f"-L{gcc_lib}"] if (gcc_lib / "libgcc.a").exists() else []
    c_lib = root / "artifacts/cuda_extensions/toolchain/usr/lib/x86_64-linux-gnu"
    if (c_lib / "libc_nonshared.a").exists():
        ldflags.append(f"-L{c_lib}")
    return load(
        name=f'nova3r_chamfer_sm{major}{minor}',
        sources=[str(source / name) for name in ('ext.cpp', 'knn_cpu.cpp', 'knn.cu')],
        extra_cflags=['-O3', '-DWITH_CUDA'],
        extra_cuda_cflags=['-O3', '-DWITH_CUDA',
                          f'-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}'],
        build_directory=str(build),
        extra_ldflags=ldflags,
    )


def nearest_indices(source, target):
    """Exact nearest neighbors; torch gather supplies the Chamfer gradients."""
    if not source.is_cuda or not target.is_cuda or source.device != target.device:
        raise ValueError('CUDA Chamfer requires clouds on the same CUDA device')
    if source.ndim != 3 or target.ndim != 3 or source.shape[0] != target.shape[0]:
        raise ValueError('Expected matching batches of unpadded point clouds')
    if source.shape[-1] != 3 or target.shape[-1] != 3 or not source.shape[1] or not target.shape[1]:
        raise ValueError('CUDA Chamfer requires nonempty XYZ clouds')
    if source.dtype != torch.float32 or target.dtype != torch.float32:
        raise ValueError('CUDA Chamfer requires float32 clouds')
    with torch.cuda.device(source.device):
        extension = _extension(*torch.cuda.get_device_capability(source.device))
        lengths_source = torch.full((len(source),), source.shape[1], device=source.device, dtype=torch.int64)
        lengths_target = torch.full((len(target),), target.shape[1], device=target.device, dtype=torch.int64)
        indices, _ = extension.knn_points_idx(
            source.detach().contiguous(), target.detach().contiguous(),
            lengths_source, lengths_target, 1, -1,
        )
    return indices[..., 0]

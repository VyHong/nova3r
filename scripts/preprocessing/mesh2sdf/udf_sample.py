import argparse
from dataclasses import dataclass
import io
import os
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - optional fallback to libigl
    o3d = None

try:
    import igl
except ImportError:  # pragma: no cover - optional fallback to open3d
    igl = None


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    srgb = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


def _to_linear_rgb_factor(factor) -> Optional[np.ndarray]:
    if factor is None:
        return None
    arr = np.asarray(factor, dtype=np.float64).reshape(-1)
    if arr.size < 3 or not np.isfinite(arr[:3]).all():
        return None
    rgb = arr[:3]
    if np.issubdtype(np.asarray(factor).dtype, np.integer) or rgb.max() > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _to_uint8_rgb(values) -> Optional[np.ndarray]:
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.ndim == 1:
        if arr.size < 3:
            return None
        rgb = arr[:3].astype(np.float64)
        if np.issubdtype(arr.dtype, np.floating) and rgb.max() <= 1.0:
            rgb = rgb * 255.0
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
        return None
    rgb = arr[:, :3]
    if np.issubdtype(rgb.dtype, np.floating) and rgb.max() <= 1.0:
        rgb = rgb * 255.0
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _sample_uv_image(uv: np.ndarray, image_rgb: np.ndarray) -> np.ndarray:
    """Sample RGB uint8 pixels from an sRGB image using trimesh UV conventions."""
    uv = np.nan_to_num(np.asarray(uv, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    h, w = image_rgb.shape[:2]
    x = np.rint((uv[:, 0] * (w - 1)) % w).astype(np.int64) % w
    y = np.rint(((1.0 - uv[:, 1]) * (h - 1)) % h).astype(np.int64) % h
    return image_rgb[y, x]


@dataclass
class _PartColorSource:
    """Color representation for a contiguous face range of a concatenated mesh."""

    kind: str  # "texture", "solid", "vertex", "face"
    face_start: int
    face_end: int
    vertex_offset: int
    solid_rgb: Optional[np.ndarray] = None  # (3,) uint8
    image_rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8 (already tinted by factor)
    uv: Optional[np.ndarray] = None  # (V_part, 2) float32
    vertex_rgb: Optional[np.ndarray] = None  # (V_part, 3) uint8
    face_rgb: Optional[np.ndarray] = None  # (F_part, 3) uint8


class MeshColorSampler:
    """Sample crisp RGB colors at arbitrary (face_idx, barycentric) locations."""

    def __init__(self, faces: np.ndarray, parts: list[_PartColorSource]):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.parts = parts
        self.part_ends = np.asarray([p.face_end for p in parts], dtype=np.int64)

    def sample_rgb(
        self,
        face_indices: np.ndarray,
        barycentric: np.ndarray,
        chunk_size: int = 262144,
    ) -> np.ndarray:
        face_indices = np.asarray(face_indices, dtype=np.int64)
        barycentric = np.asarray(barycentric, dtype=np.float64)
        n = len(face_indices)
        out = np.empty((n, 3), dtype=np.uint8)
        if n == 0:
            return out

        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            f_chunk = face_indices[start:stop]
            b_chunk = np.nan_to_num(
                barycentric[start:stop],
                nan=1.0 / 3.0,
                posinf=1.0 / 3.0,
                neginf=1.0 / 3.0,
            )
            part_ids = np.searchsorted(self.part_ends, f_chunk, side="right")
            part_ids = np.clip(part_ids, 0, len(self.parts) - 1)
            rgb_chunk = out[start:stop]

            for pid in np.unique(part_ids):
                mask = part_ids == pid
                part = self.parts[int(pid)]
                if part.kind == "solid":
                    rgb_chunk[mask] = part.solid_rgb
                elif part.kind == "face":
                    local_f = f_chunk[mask] - part.face_start
                    rgb_chunk[mask] = part.face_rgb[local_f]
                elif part.kind == "vertex":
                    local_v = self.faces[f_chunk[mask]] - part.vertex_offset
                    vals = np.einsum("ni,nij->nj", b_chunk[mask], part.vertex_rgb[local_v])
                    rgb_chunk[mask] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
                elif part.kind == "texture":
                    local_v = self.faces[f_chunk[mask]] - part.vertex_offset
                    uvs = np.einsum("ni,nij->nj", b_chunk[mask], part.uv[local_v])
                    rgb_chunk[mask] = _sample_uv_image(uvs, part.image_rgb)
                else:
                    rgb_chunk[mask] = 255
        return out

    def sample_rgb_from_points(
        self,
        points: np.ndarray,
        face_indices: np.ndarray,
        vertices: np.ndarray,
        chunk_size: int = 262144,
    ) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        face_indices = np.asarray(face_indices, dtype=np.int64)
        n = len(points)
        out = np.empty((n, 3), dtype=np.uint8)
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            f_chunk = face_indices[start:stop]
            triangles = vertices[self.faces[f_chunk]]
            bary = trimesh.triangles.points_to_barycentric(triangles, points[start:stop])
            out[start:stop] = self.sample_rgb(f_chunk, bary, chunk_size=chunk_size)
        return out


def _extract_part_color(
    part: trimesh.Trimesh,
    face_start: int,
    face_end: int,
    vertex_offset: int,
    image_cache: dict,
) -> Optional[_PartColorSource]:
    visual = getattr(part, "visual", None)
    kind = getattr(visual, "kind", None)

    if kind == "vertex":
        vrgb = _to_uint8_rgb(getattr(visual, "vertex_colors", None))
        if vrgb is not None and len(vrgb) == len(part.vertices):
            return _PartColorSource(
                kind="vertex",
                face_start=face_start,
                face_end=face_end,
                vertex_offset=vertex_offset,
                vertex_rgb=vrgb,
            )

    if kind == "face":
        frgb = _to_uint8_rgb(getattr(visual, "face_colors", None))
        if frgb is not None and len(frgb) == len(part.faces):
            return _PartColorSource(
                kind="face",
                face_start=face_start,
                face_end=face_end,
                vertex_offset=vertex_offset,
                face_rgb=frgb,
            )

    if kind == "texture":
        mat = getattr(visual, "material", None)
        uv = getattr(visual, "uv", None)
        is_pbr = isinstance(mat, trimesh.visual.material.PBRMaterial)
        pil_img = None
        if mat is not None:
            pil_img = getattr(mat, "baseColorTexture", None)
            if pil_img is None:
                pil_img = getattr(mat, "image", None)

        bcf_linear = _to_linear_rgb_factor(getattr(mat, "baseColorFactor", None)) if mat is not None else None

        if pil_img is not None and uv is not None and len(uv) == len(part.vertices):
            factor_key = None if bcf_linear is None else tuple(np.round(bcf_linear, 4).tolist())
            cache_key = (id(pil_img), factor_key)
            img_rgb = image_cache.get(cache_key)
            if img_rgb is None:
                img_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
                if bcf_linear is not None and not np.allclose(bcf_linear, 1.0, atol=1.0 / 255.0):
                    tinted = _linear_to_srgb(_srgb_to_linear(img_rgb / 255.0) * bcf_linear)
                    img_rgb = np.clip(np.rint(tinted * 255.0), 0, 255).astype(np.uint8)
                image_cache[cache_key] = img_rgb
            return _PartColorSource(
                kind="texture",
                face_start=face_start,
                face_end=face_end,
                vertex_offset=vertex_offset,
                image_rgb=img_rgb,
                uv=np.asarray(uv, dtype=np.float32),
            )

        if pil_img is not None:
            # Texture without valid per-vertex UVs: fall back to mean texture color.
            arr = np.asarray(pil_img.convert("RGB"), dtype=np.float64)
            mean_rgb = arr.reshape(-1, 3).mean(axis=0)
            if bcf_linear is not None and not np.allclose(bcf_linear, 1.0, atol=1.0 / 255.0):
                mean_rgb = _linear_to_srgb(_srgb_to_linear(mean_rgb / 255.0) * bcf_linear) * 255.0
            return _PartColorSource(
                kind="solid",
                face_start=face_start,
                face_end=face_end,
                vertex_offset=vertex_offset,
                solid_rgb=np.clip(np.rint(mean_rgb), 0, 255).astype(np.uint8),
            )

        if bcf_linear is not None:
            solid = np.clip(np.rint(_linear_to_srgb(bcf_linear) * 255.0), 0, 255).astype(np.uint8)
            return _PartColorSource(
                kind="solid",
                face_start=face_start,
                face_end=face_end,
                vertex_offset=vertex_offset,
                solid_rgb=solid,
            )

        if mat is not None:
            for attr in ("diffuse", "main_color"):
                val = _to_uint8_rgb(getattr(mat, attr, None))
                if val is not None:
                    return _PartColorSource(
                        kind="solid",
                        face_start=face_start,
                        face_end=face_end,
                        vertex_offset=vertex_offset,
                        solid_rgb=val,
                    )
            if is_pbr:
                # Per glTF 2.0 spec, omitted baseColorFactor defaults to [1, 1, 1, 1].
                return _PartColorSource(
                    kind="solid",
                    face_start=face_start,
                    face_end=face_end,
                    vertex_offset=vertex_offset,
                    solid_rgb=np.array([255, 255, 255], dtype=np.uint8),
                )

    return None


def load_mesh_and_colors(
    input_file,
    include_color: bool = True,
    *,
    file_type: Optional[str] = None,
):
    """Load a mesh or scene rapidly via scene.graph, preserving per-part UV/PBR colors."""
    if isinstance(input_file, (bytes, bytearray, memoryview)):
        input_label = f"<bytes:{file_type or 'unknown'}>"
        geometry = trimesh.load(
            io.BytesIO(input_file),
            file_type=file_type,
            force=None,
            process=False,
        )
    elif isinstance(input_file, io.IOBase):
        input_label = f"<stream:{file_type or 'unknown'}>"
        geometry = trimesh.load(
            input_file,
            file_type=file_type,
            force=None,
            process=False,
        )
    else:
        input_path = Path(input_file)
        input_label = str(input_path)
        geometry = trimesh.load(
            str(input_path),
            file_type=file_type,
            force=None,
            process=False,
        )

    verts_list = []
    faces_list = []
    parts: list[_PartColorSource] = []
    image_cache = {}
    has_any_color = False
    v_offset = 0
    f_offset = 0

    if isinstance(geometry, trimesh.Scene):
        if len(geometry.geometry) == 0:
            raise ValueError(f"Mesh scene is empty: {input_label}")
        for node_name in geometry.graph.nodes_geometry:
            transform, geom_name = geometry.graph[node_name]
            part = geometry.geometry[geom_name]
            if not isinstance(part, trimesh.Trimesh) or len(part.faces) == 0:
                continue
            v = trimesh.transform_points(np.asarray(part.vertices, dtype=np.float64), transform)
            f = np.asarray(part.faces, dtype=np.int64)
            if np.linalg.det(transform[:3, :3]) < 0:
                f = f[:, [0, 2, 1]]
            verts_list.append(v)
            faces_list.append(f + v_offset)
            if include_color:
                src = _extract_part_color(part, f_offset, f_offset + len(f), v_offset, image_cache)
                if src is not None:
                    has_any_color = True
                    parts.append(src)
                else:
                    parts.append(
                        _PartColorSource(
                            kind="solid",
                            face_start=f_offset,
                            face_end=f_offset + len(f),
                            vertex_offset=v_offset,
                            solid_rgb=np.array([255, 255, 255], dtype=np.uint8),
                        )
                    )
            v_offset += len(v)
            f_offset += len(f)
    elif isinstance(geometry, trimesh.Trimesh) and len(geometry.faces) > 0:
        v = np.asarray(geometry.vertices, dtype=np.float64)
        f = np.asarray(geometry.faces, dtype=np.int64)
        verts_list.append(v)
        faces_list.append(f)
        if include_color:
            src = _extract_part_color(geometry, 0, len(f), 0, image_cache)
            if src is not None:
                has_any_color = True
                parts.append(src)
        v_offset = len(v)
        f_offset = len(f)
    else:
        raise ValueError(f"Input does not contain a triangle mesh: {input_label}")

    if not faces_list:
        raise ValueError(f"Input does not contain a triangle mesh: {input_label}")

    V = verts_list[0] if len(verts_list) == 1 else np.concatenate(verts_list, axis=0)
    F = faces_list[0] if len(faces_list) == 1 else np.concatenate(faces_list, axis=0)
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

    # Preserve single-mesh vertex colors on mesh.visual for callers using mesh_vertex_rgb.
    if has_any_color and len(parts) == 1 and parts[0].kind == "vertex":
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=parts[0].vertex_rgb)

    color_sampler = MeshColorSampler(F, parts) if (include_color and has_any_color) else None
    return mesh, color_sampler


def random_sample_pointcloud(mesh, num=30000, return_index=False):
    points, face_idx = mesh.sample(num, return_index=True)
    normals = mesh.face_normals[face_idx]
    if return_index:
        return points, normals, face_idx
    return points, normals


def sharp_sample_pointcloud(
    mesh,
    num=16384,
    vertex_rgb=None,
    color_sampler: Optional[MeshColorSampler] = None,
):
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    N = np.asarray(mesh.face_normals)
    VN = np.asarray(mesh.vertex_normals)

    VN2 = np.ones(V.shape[0])

    for i in range(3):
        dot = np.stack(
            (
                VN2[F[:, i]],
                np.sum(VN[F[:, i]] * N, axis=-1),
            ),
            axis=-1,
        )
        VN2[F[:, i]] = np.min(dot, axis=-1)

    sharp_mask = VN2 < 0.985

    edge_a = np.concatenate((F[:, 0], F[:, 1], F[:, 2]))
    edge_b = np.concatenate((F[:, 1], F[:, 2], F[:, 0]))

    sharp_edge = sharp_mask[edge_a] * sharp_mask[edge_b]
    sharp_edge_mask = sharp_edge > 0

    edge_a = edge_a[sharp_edge_mask]
    edge_b = edge_b[sharp_edge_mask]

    need_color = (color_sampler is not None) or (vertex_rgb is not None)
    if need_color and color_sampler is not None:
        num_faces = len(F)
        edge_face = np.tile(np.arange(num_faces, dtype=np.int64), 3)[sharp_edge_mask]
        edge_slot = np.repeat(np.arange(3, dtype=np.int8), num_faces)[sharp_edge_mask]
    else:
        edge_face = edge_slot = None

    if len(edge_a) == 0:
        print("Warning: no sharp edges found. Falling back to random surface samples.")
        if not need_color:
            return random_sample_pointcloud(mesh, num=num)
        points, normals, face_idx = random_sample_pointcloud(
            mesh, num=num, return_index=True
        )
        if color_sampler is not None:
            colors = color_sampler.sample_rgb_from_points(points, face_idx, V)
        else:
            colors = closest_surface_rgb(points, face_idx, V, F, vertex_rgb)
        return points, normals, colors

    sharp_verts_a = V[edge_a]
    sharp_verts_b = V[edge_b]
    sharp_verts_an = VN[edge_a]
    sharp_verts_bn = VN[edge_b]

    weights = np.linalg.norm(sharp_verts_b - sharp_verts_a, axis=-1)
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        print("Warning: degenerate sharp edges. Falling back to random surface samples.")
        if not need_color:
            return random_sample_pointcloud(mesh, num=num)
        points, normals, face_idx = random_sample_pointcloud(
            mesh, num=num, return_index=True
        )
        if color_sampler is not None:
            colors = color_sampler.sample_rgb_from_points(points, face_idx, V)
        else:
            colors = closest_surface_rgb(points, face_idx, V, F, vertex_rgb)
        return points, normals, colors

    weights = weights / weight_sum

    random_number = np.random.rand(num)
    w = np.random.rand(num, 1)

    index = np.clip(np.searchsorted(weights.cumsum(), random_number), 0, len(edge_a) - 1)

    samples = w * sharp_verts_a[index] + (1.0 - w) * sharp_verts_b[index]
    normals = w * sharp_verts_an[index] + (1.0 - w) * sharp_verts_bn[index]

    if not need_color:
        return samples, normals
    if color_sampler is not None:
        sampled_face = edge_face[index]
        sampled_slot = edge_slot[index]
        w_flat = w[:, 0]
        bary = np.zeros((num, 3), dtype=np.float64)
        s0 = sampled_slot == 0
        s1 = sampled_slot == 1
        s2 = sampled_slot == 2
        bary[s0, 0] = w_flat[s0]
        bary[s0, 1] = 1.0 - w_flat[s0]
        bary[s1, 1] = w_flat[s1]
        bary[s1, 2] = 1.0 - w_flat[s1]
        bary[s2, 2] = w_flat[s2]
        bary[s2, 0] = 1.0 - w_flat[s2]
        colors = color_sampler.sample_rgb(sampled_face, bary)
        return samples, normals, colors

    colors = w * vertex_rgb[edge_a[index]] + (1.0 - w) * vertex_rgb[edge_b[index]]
    return samples, normals, np.clip(np.rint(colors), 0, 255).astype(np.uint8)


def mesh_radius_scale(V):
    centroid = V.mean(axis=0)
    centered = V - centroid
    distances = np.linalg.norm(centered, axis=1)
    if distances.size == 0:
        return 1.0
    return max(float(distances.max()) * 1.01, 1e-6)


def _mesh_with_vertex_colors(mesh):
    """Convert textures/material colors to vertex colors before concatenation."""
    if getattr(mesh.visual, "kind", None) not in ("vertex", "face", "texture"):
        return mesh
    try:
        colors = np.asarray(mesh.visual.to_color().vertex_colors)
    except (AttributeError, TypeError, ValueError):
        colors = np.asarray(getattr(mesh.visual, "vertex_colors", []))
    if colors.ndim != 2 or len(colors) != len(mesh.vertices) or colors.shape[1] < 3:
        return mesh

    converted = mesh.copy()
    converted.visual = trimesh.visual.ColorVisuals(
        mesh=converted, vertex_colors=colors
    )
    return converted


def load_mesh(input_file):
    mesh, _ = load_mesh_and_colors(input_file, include_color=True)
    return mesh


def load_vertices_and_faces(input_file):
    mesh = load_mesh(input_file)
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )


def load_excluded_vertex_indices(mask_file, num_vertices):
    mask_path = Path(mask_file)
    try:
        indices = np.loadtxt(mask_path, dtype=np.int64, ndmin=1)
    except ValueError as error:
        raise ValueError(f"Could not parse vertex indices from {mask_path}: {error}") from error

    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    if indices.size == 0:
        return indices

    invalid = indices[(indices < 0) | (indices >= num_vertices)]
    if invalid.size:
        preview = ", ".join(str(index) for index in invalid[:10])
        raise ValueError(
            f"Vertex mask {mask_path} contains {invalid.size} out-of-range indices "
            f"for a mesh with {num_vertices} vertices (first: {preview})."
        )
    return np.unique(indices)


def remove_vertices_and_incident_faces(V, F, excluded_indices, vertex_colors=None):
    excluded_indices = np.asarray(excluded_indices, dtype=np.int64).reshape(-1)
    if excluded_indices.size == 0:
        if vertex_colors is None:
            return V, F
        return V, F, vertex_colors

    excluded = np.zeros(len(V), dtype=bool)
    excluded[excluded_indices] = True
    kept_faces = F[~excluded[F].any(axis=1)]
    if kept_faces.size == 0:
        raise ValueError("Removing masked vertices would leave the mesh with no faces.")

    used_vertices = np.unique(kept_faces)
    old_to_new = np.full(len(V), -1, dtype=np.int64)
    old_to_new[used_vertices] = np.arange(len(used_vertices))
    if vertex_colors is None:
        return V[used_vertices], old_to_new[kept_faces]
    return V[used_vertices], old_to_new[kept_faces], vertex_colors[used_vertices]


def mesh_vertex_rgb(mesh):
    """Return uint8 RGB vertex colors, including colors derived from textures."""
    if getattr(mesh.visual, "kind", None) not in ("vertex", "face", "texture"):
        return None
    try:
        colors = np.asarray(mesh.visual.to_color().vertex_colors)
    except (AttributeError, TypeError, ValueError):
        colors = np.asarray(getattr(mesh.visual, "vertex_colors", []))
    if colors.ndim != 2 or len(colors) != len(mesh.vertices) or colors.shape[1] < 3:
        return None
    colors = colors[:, :3]
    if np.issubdtype(colors.dtype, np.floating) and colors.size and colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(np.rint(colors), 0, 255).astype(np.uint8)


def closest_surface_rgb(
    closest_points,
    face_indices,
    vertices,
    faces,
    vertex_rgb,
    chunk_size=262144,
):
    rgb = np.empty((len(closest_points), 3), dtype=np.uint8)
    for start in range(0, len(closest_points), chunk_size):
        stop = min(start + chunk_size, len(closest_points))
        face_vertices = faces[face_indices[start:stop]]
        triangles = vertices[face_vertices]
        barycentric = trimesh.triangles.points_to_barycentric(
            triangles, closest_points[start:stop]
        )
        barycentric = np.nan_to_num(
            barycentric, nan=1.0 / 3.0, posinf=1.0 / 3.0, neginf=1.0 / 3.0
        )
        values = np.einsum("ni,nij->nj", barycentric, vertex_rgb[face_vertices])
        rgb[start:stop] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    return rgb


def padded_mesh_bounds(mesh, padding_ratio=0.2, min_padding=0.1, sampling_scale=1.0):
    """Return ordered corners of a padded mesh-oriented bounding box."""
    to_box, extent = trimesh.bounds.oriented_bounds(mesh)
    extent = np.asarray(extent, dtype=np.float64)
    if not np.isfinite(extent).all() or np.any(extent <= 0):
        raise ValueError(f"Invalid oriented mesh extents: {extent}")
    padding = max(float(extent.max()) * padding_ratio, min_padding * sampling_scale)
    half_extent = extent * 0.5 + padding
    bits = np.array([[x, y, z] for x in (0, 1)
                     for y in (0, 1) for z in (0, 1)], dtype=np.float64)
    local_corners = (2 * bits - 1) * half_extent
    return trimesh.transform_points(local_corners, np.linalg.inv(to_box))


def sample_volume_points(bounds, num_points):
    corners = np.asarray(bounds, dtype=np.float64).reshape(8, 3)
    edges = corners[[4, 2, 1]] - corners[0]
    return np.random.rand(num_points, 3) @ edges + corners[0]


def _sample_symmetric_truncnorm(scale: float, bound: float, size) -> np.ndarray:
    """Fast exact rejection sampling for N(0, scale^2) truncated to [-bound, bound]."""
    samples = np.random.normal(loc=0.0, scale=scale, size=size)
    if bound <= 0.0:
        return np.zeros_like(samples)
    out = np.abs(samples) > bound
    while np.any(out):
        samples[out] = np.random.normal(loc=0.0, scale=scale, size=int(np.sum(out)))
        out = np.abs(samples) > bound
    return samples


def _resolve_distance_backend(backend: str) -> str:
    if backend == "auto":
        if o3d is not None:
            return "open3d"
        if igl is not None:
            return "igl"
        raise ImportError(
            "Neither open3d nor libigl (igl) is installed; install open3d or libigl for UDF sampling."
        )
    if backend == "open3d":
        if o3d is None:
            raise ImportError("open3d backend requested, but open3d is not installed.")
        return "open3d"
    if backend == "igl":
        if igl is None:
            raise ImportError("igl backend requested, but libigl (igl) is not installed.")
        return "igl"
    raise ValueError(f"Unsupported distance backend: {backend!r} (expected 'auto', 'open3d', or 'igl')")


def sample_udf(
    mesh,
    random_surface,
    sharp_surface,
    sampling_scale=1.0,
    vertex_rgb=None,
    color_sampler: Optional[MeshColorSampler] = None,
    color_max_distance=0.05,
    batch_size=None,
    volume_bounds=None,
    backend="auto",
    nthreads: int = 0,
):
    n_volume_points = sharp_surface.shape[0] * 2

    if volume_bounds is None:
        volume_bounds = padded_mesh_bounds(mesh, sampling_scale=sampling_scale)
    vol_points = sample_volume_points(volume_bounds, n_volume_points)

    # Near-surface random samples
    bound = 0.25 * sampling_scale
    offset1 = _sample_symmetric_truncnorm(
        scale=0.005 * sampling_scale,
        bound=bound,
        size=(len(random_surface), 3),
    )
    offset2 = _sample_symmetric_truncnorm(
        scale=0.05 * sampling_scale,
        bound=bound,
        size=(len(random_surface), 3),
    )

    random_near_points = np.concatenate(
        [
            random_surface + offset1,
            random_surface + offset2,
        ],
        axis=0,
    )

    # Near-sharp-edge samples
    unit_num = len(sharp_surface) // 6

    sharp_near_points = np.concatenate(
        [
            sharp_surface[:unit_num] + np.random.normal(scale=0.001 * sampling_scale, size=(unit_num, 3)),
            sharp_surface[unit_num : unit_num * 2] + np.random.normal(scale=0.003 * sampling_scale, size=(unit_num, 3)),
            sharp_surface[unit_num * 2 : unit_num * 3] + np.random.normal(scale=0.006 * sampling_scale, size=(unit_num, 3)),
            sharp_surface[unit_num * 3 : unit_num * 4] + np.random.normal(scale=0.01 * sampling_scale, size=(unit_num, 3)),
            sharp_surface[unit_num * 4 : unit_num * 5] + np.random.normal(scale=0.02 * sampling_scale, size=(unit_num, 3)),
            sharp_surface[unit_num * 5 :]
            + np.random.normal(
                scale=0.04 * sampling_scale,
                size=(len(sharp_surface) - 5 * unit_num, 3),
            ),
        ],
        axis=0,
    )

    np.random.shuffle(random_near_points)
    np.random.shuffle(sharp_near_points)

    V_np = np.asarray(mesh.vertices, dtype=np.float64, order="C")
    F_np = np.asarray(mesh.faces, dtype=np.int64, order="C")

    all_points = np.concatenate(
        [
            vol_points,
            random_near_points,
            sharp_near_points,
        ],
        axis=0,
    ).astype(np.float64)

    resolved_backend = _resolve_distance_backend(backend)
    if batch_size is None:
        batch_size = 524288 if resolved_backend == "open3d" else len(all_points)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    want_color = (color_sampler is not None) or (vertex_rgb is not None)
    udf = np.empty(len(all_points), dtype=np.float64)
    all_rgb = np.empty((len(all_points), 3), dtype=np.uint8) if want_color else None

    if resolved_backend == "open3d":
        ray_scene = o3d.t.geometry.RaycastingScene()
        ray_scene.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(V_np, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(F_np, dtype=np.uint32)),
        )
        for start in range(0, len(all_points), batch_size):
            stop = min(start + batch_size, len(all_points))
            q_chunk = all_points[start:stop]
            ans = ray_scene.compute_closest_points(
                o3d.core.Tensor(np.ascontiguousarray(q_chunk, dtype=np.float32)),
                nthreads=int(nthreads),
            )
            closest_points = ans["points"].numpy().astype(np.float64)
            udf[start:stop] = np.linalg.norm(q_chunk - closest_points, axis=1)
            if all_rgb is not None:
                face_indices = ans["primitive_ids"].numpy().astype(np.int64)
                puv = ans["primitive_uvs"].numpy().astype(np.float64)
                bary = np.empty((stop - start, 3), dtype=np.float64)
                bary[:, 0] = 1.0 - puv[:, 0] - puv[:, 1]
                bary[:, 1] = puv[:, 0]
                bary[:, 2] = puv[:, 1]
                if color_sampler is not None:
                    all_rgb[start:stop] = color_sampler.sample_rgb(face_indices, bary)
                else:
                    face_vertices = F_np[face_indices]
                    values = np.einsum("ni,nij->nj", bary, vertex_rgb[face_vertices])
                    all_rgb[start:stop] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    else:
        for start in range(0, len(all_points), batch_size):
            stop = min(start + batch_size, len(all_points))
            squared_distance, face_indices, closest_points = igl.point_mesh_squared_distance(
                all_points[start:stop], V_np, F_np
            )
            udf[start:stop] = np.sqrt(np.maximum(squared_distance, 0.0))
            if all_rgb is not None:
                if color_sampler is not None:
                    all_rgb[start:stop] = color_sampler.sample_rgb_from_points(
                        closest_points, face_indices, V_np
                    )
                else:
                    all_rgb[start:stop] = closest_surface_rgb(
                        closest_points, face_indices, V_np, F_np, vertex_rgb
                    )

    idx1 = len(vol_points)
    idx2 = idx1 + len(random_near_points)

    vol_udf = udf[:idx1]
    random_near_udf = udf[idx1:idx2]
    sharp_near_udf = udf[idx2:]

    data = {
        "vol_points": vol_points.astype(np.float16),
        "vol_label": vol_udf.astype(np.float16),
        "random_near_points": random_near_points.astype(np.float16),
        "random_near_label": random_near_udf.astype(np.float16),
        "sharp_near_points": sharp_near_points.astype(np.float16),
        "sharp_near_label": sharp_near_udf.astype(np.float16),
        "bounds": np.stack((volume_bounds.min(axis=0), volume_bounds.max(axis=0))).astype(np.float32).reshape(6),
        "sampling_bounds_corners": volume_bounds.astype(np.float32),
        "mesh_bounds": np.asarray(mesh.bounds, dtype=np.float32).reshape(6),
        "sampling_scale": np.float32(sampling_scale),
    }

    if want_color:
        vol_rgb_valid = vol_udf <= color_max_distance * sampling_scale
        vol_rgb = all_rgb[:idx1].copy()
        vol_rgb[~vol_rgb_valid] = 0
        data.update(
            {
                "vol_rgb": vol_rgb,
                "vol_rgb_valid": vol_rgb_valid,
                "random_near_rgb": all_rgb[idx1:idx2],
                "sharp_near_rgb": all_rgb[idx2:],
                "color_max_distance": np.float32(
                    color_max_distance * sampling_scale
                ),
            }
        )

    return data


def sample_mesh_udf(
    mesh,
    color_max_distance=0.05,
    sample_num=524288,
    include_sharp_surface=True,
    include_color=True,
    progress=None,
    batch_size=None,
    color_sampler: Optional[MeshColorSampler] = None,
    backend="auto",
    nthreads: int = 0,
    verbose=True,
):
    V = np.asarray(mesh.vertices, dtype=np.float64)
    if not include_color:
        color_sampler = None
        vertex_rgb = None
    elif color_sampler is not None:
        vertex_rgb = None
    else:
        vertex_rgb = mesh_vertex_rgb(mesh)

    want_color = (color_sampler is not None) or (vertex_rgb is not None)
    sampling_scale = mesh_radius_scale(V)
    volume_bounds = padded_mesh_bounds(mesh, sampling_scale=sampling_scale)

    if verbose:
        print(f"Watertight: {mesh.is_watertight}")
        print(f"Bounds min: {mesh.vertices.min(axis=0)}")
        print(f"Bounds max: {mesh.vertices.max(axis=0)}")
        print(f"Sampling scale: {sampling_scale}")
        print(f"Volume sample bounds min: {volume_bounds.min(axis=0)}")
        print(f"Volume sample bounds max: {volume_bounds.max(axis=0)}")

    if not want_color:
        random_surface, random_normal = random_sample_pointcloud(mesh, num=sample_num)
        sharp_surface, sharp_normal = sharp_sample_pointcloud(mesh, num=sample_num)
        random_surface_rgb = sharp_surface_rgb = None
    else:
        random_surface, random_normal, random_face_idx = random_sample_pointcloud(
            mesh, num=sample_num, return_index=True
        )
        if color_sampler is not None:
            random_surface_rgb = color_sampler.sample_rgb_from_points(
                random_surface, random_face_idx, V
            )
        else:
            random_surface_rgb = closest_surface_rgb(
                random_surface,
                random_face_idx,
                V,
                np.asarray(mesh.faces),
                vertex_rgb,
            )
        if include_sharp_surface:
            sharp_surface, sharp_normal, sharp_surface_rgb = sharp_sample_pointcloud(
                mesh,
                num=sample_num,
                vertex_rgb=vertex_rgb,
                color_sampler=color_sampler,
            )
        else:
            sharp_surface, sharp_normal = sharp_sample_pointcloud(mesh, num=sample_num)
            sharp_surface_rgb = None

    surface_data = {
        "random_surface": np.concatenate((random_surface, random_normal), axis=1).astype(np.float16),
        "bounds": np.stack((volume_bounds.min(axis=0), volume_bounds.max(axis=0))).astype(np.float32).reshape(6),
        "sampling_bounds_corners": volume_bounds.astype(np.float32),
        "mesh_bounds": np.asarray(mesh.bounds, dtype=np.float32).reshape(6),
        "sampling_scale": np.float32(sampling_scale),
    }
    if include_sharp_surface:
        surface_data["sharp_surface"] = np.concatenate((sharp_surface, sharp_normal), axis=1).astype(np.float16)
    if want_color:
        surface_data["random_surface_rgb"] = random_surface_rgb
        if include_sharp_surface:
            surface_data["sharp_surface_rgb"] = sharp_surface_rgb
    if progress is not None:
        progress()

    udf_data = sample_udf(
        mesh,
        random_surface,
        sharp_surface,
        sampling_scale=sampling_scale,
        vertex_rgb=vertex_rgb,
        color_sampler=color_sampler,
        color_max_distance=color_max_distance,
        batch_size=batch_size,
        volume_bounds=volume_bounds,
        backend=backend,
        nthreads=nthreads,
    )
    if progress is not None:
        progress()

    return surface_data, udf_data


def _save_npz_atomic(target_path: Path, data: dict) -> None:
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.stem}.{os.getpid()}.tmp.npz"
    try:
        np.savez(tmp_path, **data)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def process_mesh_file(
    input_obj,
    output_prefix,
    *,
    exclude_vertex_indices=None,
    color_max_distance=0.05,
    sample_num=524288,
    omit_sharp_surface=False,
    omit_color=False,
    coordinate_frame=None,
    batch_size=None,
    backend="auto",
    nthreads: int = 0,
    file_type: Optional[str] = None,
    progress=None,
    verbose=True,
):
    include_color = not omit_color
    mesh, color_sampler = load_mesh_and_colors(
        input_obj, include_color=include_color, file_type=file_type
    )

    if exclude_vertex_indices is not None:
        V = np.asarray(mesh.vertices, dtype=np.float64)
        F = np.asarray(mesh.faces, dtype=np.int64)
        vertex_rgb = mesh_vertex_rgb(mesh) if include_color else None
        original_vertex_count = len(V)
        original_face_count = len(F)
        excluded_indices = load_excluded_vertex_indices(exclude_vertex_indices, original_vertex_count)
        if vertex_rgb is None:
            V, F = remove_vertices_and_incident_faces(V, F, excluded_indices)
        else:
            V, F, vertex_rgb = remove_vertices_and_incident_faces(
                V, F, excluded_indices, vertex_rgb
            )
        mesh = trimesh.Trimesh(
            vertices=V,
            faces=F,
            vertex_colors=vertex_rgb,
            process=False,
        )
        color_sampler = None
        if verbose:
            print(
                f"Excluded {len(excluded_indices)} masked vertices; mesh reduced from "
                f"{original_vertex_count} vertices/{original_face_count} faces to "
                f"{len(V)} vertices/{len(F)} faces."
            )

    if progress is not None:
        progress()

    surface_data, udf_data = sample_mesh_udf(
        mesh,
        color_max_distance=color_max_distance,
        sample_num=sample_num,
        include_sharp_surface=not omit_sharp_surface,
        include_color=include_color,
        progress=progress,
        batch_size=batch_size,
        color_sampler=color_sampler,
        backend=backend,
        nthreads=nthreads,
        verbose=verbose,
    )
    if coordinate_frame:
        surface_data["coordinate_frame"] = np.asarray(coordinate_frame)
        udf_data["coordinate_frame"] = np.asarray(coordinate_frame)

    export_surface = Path(f"{output_prefix}_surface.npz")
    export_udf = Path(f"{output_prefix}_udf.npz")
    _save_npz_atomic(export_surface, surface_data)
    _save_npz_atomic(export_udf, udf_data)
    if progress is not None:
        progress()

    if verbose:
        print(f"Saved surface samples to: {export_surface}")
        print(f"Saved UDF samples to: {export_udf}")
    return export_surface, export_udf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample UDF data from a mesh without adding a bounding box.")

    parser.add_argument(
        "--input_obj",
        type=str,
        required=True,
        help="Path to the input mesh file, e.g. OBJ, GLB, PLY, STL.",
    )

    parser.add_argument(
        "--output_prefix",
        type=str,
        required=True,
        help="Base path for output file, e.g. output/room_001.",
    )
    parser.add_argument(
        "--exclude_vertex_indices",
        type=Path,
        default=None,
        help="Text file containing mesh vertex indices to remove, one or more per line.",
    )
    parser.add_argument(
        "--color_max_distance",
        type=float,
        default=0.05,
        help=(
            "Maximum UDF for assigning RGB to uniform volume points, as a "
            "fraction of sampling_scale (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--sample_num",
        type=int,
        default=524288,
        help="Number of random-surface and sharp-surface samples (default: 524288).",
    )
    parser.add_argument(
        "--omit_sharp_surface",
        action="store_true",
        help="Omit sharp_surface and sharp_surface_rgb from the surface NPZ; keep sharp-near UDF samples.",
    )
    parser.add_argument(
        "--omit_color",
        action="store_true",
        help="Do not sample or store RGB arrays even when the input mesh has colors or textures.",
    )
    parser.add_argument(
        "--coordinate_frame",
        help="Optional coordinate-frame label stored in both output NPZ files.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "open3d", "igl"),
        default="auto",
        help="Closest-point distance backend (default: auto -> open3d if available else igl).",
    )
    parser.add_argument("--progress_events", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch_size", type=int, default=None, help="Maximum UDF distance queries per batch.")

    args = parser.parse_args()
    if args.color_max_distance < 0:
        parser.error("--color_max_distance must be non-negative")
    if args.sample_num < 1:
        parser.error("--sample_num must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch_size must be positive")

    progress = (lambda: print("SAGE_UDF_PROGRESS", flush=True)) if args.progress_events else None
    process_mesh_file(
        args.input_obj,
        args.output_prefix,
        exclude_vertex_indices=args.exclude_vertex_indices,
        color_max_distance=args.color_max_distance,
        sample_num=args.sample_num,
        omit_sharp_surface=args.omit_sharp_surface,
        omit_color=args.omit_color,
        coordinate_frame=args.coordinate_frame,
        batch_size=args.batch_size,
        backend=args.backend,
        progress=progress,
        verbose=True,
    )

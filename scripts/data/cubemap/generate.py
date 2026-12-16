import argparse
import functools
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import utils3d

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cubemap_utils import pad_to_2to1


def get_polyhedron_vertices(shape="icosahedron"):
    """
    Returns normalized vectors pointing to the centers of the faces
    of the specified polyhedron.
    """
    shape = shape.lower()
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi

    # Duality Logic: To look at the FACES of shape X,
    # we look at the VERTICES of its dual shape.
    if shape == "tetrahedron":
        # 4 Faces. Dual is also a tetrahedron.
        verts = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]])
    elif shape == "cube":
        # 6 Faces. Dual is an octahedron.
        verts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    elif shape == "octahedron":
        # 8 Faces. Dual is a cube.
        verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    elif shape == "dodecahedron":
        # 12 Faces. Dual is an icosahedron.
        verts = np.array(
            [
                [-1, phi, 0],
                [1, phi, 0],
                [-1, -phi, 0],
                [1, -phi, 0],
                [0, -1, phi],
                [0, 1, phi],
                [0, -1, -phi],
                [0, 1, -phi],
                [phi, 0, -1],
                [phi, 0, 1],
                [-phi, 0, -1],
                [-phi, 0, 1],
            ]
        )
    elif shape == "icosahedron":
        # 20 Faces. Dual is a dodecahedron.
        cube_verts = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        extra_verts = [
            [0, phi, inv_phi],
            [0, phi, -inv_phi],
            [0, -phi, inv_phi],
            [0, -phi, -inv_phi],
            [inv_phi, 0, phi],
            [-inv_phi, 0, phi],
            [inv_phi, 0, -phi],
            [-inv_phi, 0, -phi],
            [phi, inv_phi, 0],
            [phi, -inv_phi, 0],
            [-phi, inv_phi, 0],
            [-phi, -inv_phi, 0],
        ]
        verts = np.array(cube_verts + extra_verts)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    # Normalize to unit vectors
    return verts / np.linalg.norm(verts, axis=1, keepdims=True)


def extrinsics_look_at(eye, look_at, up):
    """
    Creates an OpenCV-style extrinsic matrix (World-to-Camera).

    Args:
        eye: [3] Camera position (e.g., [0, 0, 0])
        look_at: [N,3] Points the camera is facing
        up: [3] World 'Up' direction (e.g., [0, 0, 1])

    Returns:
        [N, 4, 4] float32 Extrinsic matrices for each look_at point
    """
    eye = np.array(eye, dtype=np.float32)
    look_at = np.array(look_at, dtype=np.float32)
    up = np.array(up, dtype=np.float32)

    # 1. Calculate the Forward vector (Z)
    # OpenCV looks down the +Z axis
    z = look_at - eye

    # Identify which vectors are looking exactly up and down
    mask_up = np.all(np.isclose(z, [0, -1, 0]), axis=-1)
    mask_down = np.all(np.isclose(z, [0, 1, 0]), axis=-1)

    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    x = np.cross(-up, z)
    x[mask_up | mask_down] = [1, 0, 0]  # If looking straight up/down, set right to world X
    x /= np.linalg.norm(x, axis=-1, keepdims=True)

    # 3. Calculate the Down vector (Y)
    # Orthogonal to both Z and X
    y = np.cross(z, x)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)

    # 4. Construct Rotation Matrix (R)
    # Stack as rows because extrinsics are World -> Camera
    R = np.stack([x, y, z], axis=-2)

    # 5. Construct Translation Vector (t)
    # t = -R @ eye
    t = -R @ eye

    # 6. Assemble the nx4x4 Matrix
    n, _ = look_at.shape
    extrinsic = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    extrinsic[..., :3, :3] = R
    extrinsic[:, :3, 3] = t

    return extrinsic


def get_panorama_cameras(vertices, fov=90):
    intrinsics = utils3d.np.intrinsics_from_fov(fov_x=np.deg2rad(fov), fov_y=np.deg2rad(fov))
    extrinsics = extrinsics_look_at([0, 0, 0], vertices, [0, -1, 0]).astype(np.float32)
    return extrinsics, [intrinsics] * len(vertices)


# not fixed yet, need to check the order of multiplication and transposes
def spherical_uv_to_directions(uv: np.ndarray):
    theta, phi = (1 - uv[..., 0]) * (2 * np.pi), uv[..., 1] * np.pi
    directions = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)
    return directions


def directions_to_spherical_uv(directions: np.ndarray, aspect_ratio=2):
    """
    Maps 3D directions to UV coordinates for a partial panorama.

    Args:
        directions: N x 3 array of vectors
        aspect_ratio: The width/height ratio of your original image (e.g., 2.5)
    """
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    # Horizontal (u) remains the same as it's still a 360 degree wrap
    u = (np.arctan2(directions[..., 0], directions[..., 2]) / (2 * np.pi) + 0.5) % 1.0

    # Standard spherical v (0.0 at top pole, 1.0 at bottom pole)
    v_spherical = np.arccos(-directions[..., 1]) / np.pi

    # Calculate vertical coverage factor
    # For 2:1, factor is 1.0. For 2.5:1, factor is 0.8.
    vertical_coverage = 2.0 / aspect_ratio

    # Calculate the offset (how much of the sphere is 'missing' at the top)
    offset = (1.0 - vertical_coverage) / 2.0

    # Map the spherical v to the image v
    # This stretches the middle section to fill the 0-1 range
    v = (v_spherical - offset) / vertical_coverage

    return np.stack([u, v], axis=-1)


def unproject_cv(uv: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """
    Unproject pixels to world coordinates using OpenCV convention.

    ## Parameters
        uv (ndarray): [..., N, 2] pixel coordinates (u, v)
        depth (ndarray): [..., N] depth values at those pixels
        intrinsics (ndarray): [..., 3, 3] camera intrinsics
        extrinsics (ndarray): [..., 4, 4] world-to-camera matrix (R|t)

    ## Returns
        (ndarray): [..., N, 3] world coordinates
    """
    uv_homo = np.concatenate([uv, np.ones_like(uv[..., :1])], axis=-1)
    inv_K = np.linalg.inv(intrinsics)
    p_cam = np.matmul(inv_K, uv_homo.swapaxes(-1, -2))
    p_cam = p_cam * depth[..., None, :]
    p_cam_homo = np.concatenate([p_cam, np.ones_like(p_cam[..., :1, :])], axis=-2)
    inv_E = np.linalg.inv(extrinsics)
    p_world_homo = np.matmul(inv_E, p_cam_homo)
    p_world = p_world_homo[..., :3, :].swapaxes(-1, -2)
    return p_world


@functools.lru_cache(maxsize=32)
def get_cached_panorama_cameras(shape: str, fov: float):
    verts = get_polyhedron_vertices(shape)
    extrinsics, intrinsics = get_panorama_cameras(verts, fov=fov)
    return extrinsics, tuple(intrinsics)


@functools.lru_cache(maxsize=32)
def get_cached_spherical_uv(shape: str, fov: float, resolution: int):
    extrinsics, intrinsics = get_cached_panorama_cameras(shape, fov)
    uv = utils3d.np.uv_map((resolution, resolution))
    ones = np.ones_like(uv[..., 0])
    spherical_tables = []
    for i in range(len(extrinsics)):
        directions = unproject_cv(
            uv,
            ones,
            extrinsics=extrinsics[i],
            intrinsics=intrinsics[i],
        )
        spherical_uv = directions_to_spherical_uv(directions)
        ray_mag = np.ascontiguousarray(np.linalg.norm(directions, axis=-1))
        spherical_tables.append((spherical_uv, ray_mag))
    return extrinsics, intrinsics, tuple(spherical_tables)


@functools.lru_cache(maxsize=64)
def get_cached_remap_tables(height: int, width: int, shape: str, fov: float, resolution: int):
    extrinsics, intrinsics, spherical_tables = get_cached_spherical_uv(shape, fov, resolution)
    tables = []
    for spherical_uv, ray_mag in spherical_tables:
        pixels = utils3d.np.uv_to_pixel(spherical_uv, (height, width)).astype(np.float32)
        map_x = np.ascontiguousarray(pixels[..., 0], dtype=np.float32)
        map_y = np.ascontiguousarray(pixels[..., 1], dtype=np.float32)
        tables.append((map_x, map_y, ray_mag))
    return extrinsics, intrinsics, tuple(tables)


def split_panorama_image_with_tables(
    image: np.ndarray,
    tables,
    is_depth: bool = False,
    interpolation: int = cv2.INTER_LINEAR,
):
    splitted_images = []
    for map_x, map_y, ray_mag in tables:
        if is_depth:
            splitted_image = cv2.remap(
                image,
                map_x,
                map_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            splitted_image = splitted_image / ray_mag
        else:
            splitted_image = cv2.remap(
                image,
                map_x,
                map_y,
                interpolation=interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        splitted_images.append(splitted_image)
    return splitted_images


def split_panorama_image(
    image: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    resolution: int,
    is_depth: bool = False,
    interpolation: int = cv2.INTER_LINEAR,
):
    height, width = image.shape[:2]
    uv = utils3d.np.uv_map((resolution, resolution))
    splitted_images = []
    for i in range(len(extrinsics)):
        directions = unproject_cv(
            uv,
            np.ones_like(uv[..., 0]),
            extrinsics=extrinsics[i],
            intrinsics=intrinsics[i],
        )
        spherical_uv = directions_to_spherical_uv(directions)
        pixels = utils3d.np.uv_to_pixel(spherical_uv, (height, width)).astype(np.float32)
        ray_mag = np.linalg.norm(directions, axis=-1)

        if is_depth:
            splitted_image = cv2.remap(image, pixels[..., 0], pixels[..., 1], interpolation=cv2.INTER_NEAREST)
            splitted_image = splitted_image / ray_mag
        else:
            splitted_image = cv2.remap(image, pixels[..., 0], pixels[..., 1], interpolation=interpolation)
        splitted_images.append(splitted_image)
    return splitted_images


def generate_cubemap(
    *,
    image=None,
    depth=None,
    anon_mask=None,
    image_bytes=None,
    depth_bytes=None,
    anon_mask_bytes=None,
    image_out=None,
    depth_out=None,
    anon_mask_out=None,
    shape="cube",
    fov=95.0,
    res=518,
    quiet=False,
):
    """Project one equirectangular RGB, depth, and/or mask panorama into faces."""
    has_image = image is not None or image_bytes is not None
    has_depth = depth is not None or depth_bytes is not None
    has_mask = anon_mask is not None or anon_mask_bytes is not None
    if not any((has_image, has_depth, has_mask)):
        raise ValueError("at least one of image, depth, or anon_mask is required")

    fov_float = float(fov)
    res_int = int(res)
    suffix = f"{shape}_{int(fov_float)}"

    image_out_dir = None
    if has_image:
        if image_out:
            image_out_dir = f"{image_out}_{suffix}"
            base_dir = os.path.dirname(image_out_dir)
        else:
            img_path = Path(image)
            base_dir = f"data/concourse/test_scene/{img_path.stem}_{suffix}"
            image_out_dir = os.path.join(base_dir, "image")
    elif depth_out:
        base_dir = os.path.dirname(f"{depth_out}_{suffix}")
    elif anon_mask_out:
        base_dir = os.path.dirname(f"{anon_mask_out}_{suffix}")
    else:
        source_path = Path(depth or anon_mask)
        base_dir = f"data/concourse/test_scene/{source_path.stem}_{suffix}"

    if depth_out:
        depth_out_dir = f"{depth_out}_{suffix}"
    else:
        depth_out_dir = os.path.join(base_dir, "depth")

    if anon_mask_out:
        anon_mask_out_dir = f"{anon_mask_out}_{suffix}"
    else:
        anon_mask_out_dir = os.path.join(base_dir, "anon_mask")

    os.makedirs(base_dir or ".", exist_ok=True)
    if image_out_dir:
        os.makedirs(image_out_dir, exist_ok=True)
    if has_depth:
        os.makedirs(depth_out_dir, exist_ok=True)
    if has_mask:
        os.makedirs(anon_mask_out_dir, exist_ok=True)

    splitted_extrinsics, splitted_intrinsics = get_cached_panorama_cameras(shape, fov_float)

    splitted_images = []
    if has_image:
        if image_bytes is not None:
            rgb = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        else:
            rgb = cv2.imread(str(image))
        if rgb is None:
            raise ValueError(f"Could not read panorama image: {image}")
        # Virtual bottom-padding to 2:1 via BORDER_CONSTANT=0 in cv2.remap avoids
        # copying huge panoramas (e.g. 10316x4267 ScanNet++) while matching pad_to_2to1 bit-for-bit.
        target_height = max(rgb.shape[0], rgb.shape[1] // 2)
        _, _, tables = get_cached_remap_tables(target_height, rgb.shape[1], shape, fov_float, res_int)
        splitted_images = split_panorama_image_with_tables(rgb, tables)
        for i, im in enumerate(splitted_images):
            ok = cv2.imwrite(os.path.join(image_out_dir, f"{i:04d}.jpg"), im)
            if not ok:
                raise IOError(f"Failed to write cubemap image face {i:04d} to {image_out_dir}")

    split_depths = []
    if has_depth:
        if depth_bytes is not None:
            depth_img = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        else:
            depth_img = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            raise ValueError(f"Could not read depth map: {depth}")
        target_height = max(depth_img.shape[0], depth_img.shape[1] // 2)
        _, _, tables = get_cached_remap_tables(
            target_height, depth_img.shape[1], shape, fov_float, res_int
        )
        split_depths = split_panorama_image_with_tables(depth_img, tables, is_depth=True)
        for i, d in enumerate(split_depths):
            ok = cv2.imwrite(os.path.join(depth_out_dir, f"{i:04d}.png"), d.astype(np.uint16))
            if not ok:
                raise IOError(f"Failed to write cubemap depth face {i:04d} to {depth_out_dir}")

    split_anon_masks = []
    if has_mask:
        if anon_mask_bytes is not None:
            mask_img = cv2.imdecode(np.frombuffer(anon_mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            mask_img = cv2.imread(str(anon_mask), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise ValueError(f"Could not read anonymization mask: {anon_mask}")
        target_height = max(mask_img.shape[0], mask_img.shape[1] // 2)
        _, _, tables = get_cached_remap_tables(
            target_height, mask_img.shape[1], shape, fov_float, res_int
        )
        split_anon_masks = split_panorama_image_with_tables(
            mask_img,
            tables,
            interpolation=cv2.INTER_NEAREST,
        )
        for i, mask in enumerate(split_anon_masks):
            ok = cv2.imwrite(os.path.join(anon_mask_out_dir, f"{i:04d}.png"), mask)
            if not ok:
                raise IOError(f"Failed to write cubemap mask face {i:04d} to {anon_mask_out_dir}")

    camera_data = {}
    for i in range(len(splitted_extrinsics)):
        camera_data[f"{i:04d}"] = {
            "extrinsics": splitted_extrinsics[i].tolist(),
            "intrinsics": splitted_intrinsics[i].tolist(),
        }

    metadata_dir = image_out_dir or (depth_out_dir if has_depth else anon_mask_out_dir)
    json_path = os.path.join(metadata_dir, "camera_data.json")
    tmp_json_path = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_json_path, "w") as f:
        json.dump(camera_data, f, indent=4)
    os.replace(tmp_json_path, json_path)

    if not quiet:
        print(f"Success! Output folder: {metadata_dir}")
        print(
            f"Saved: {len(splitted_images)} images, {len(split_depths)} depth maps, "
            f"{len(split_anon_masks)} anonymization masks, and camera_data.json"
        )
    return metadata_dir


def main():
    parser = argparse.ArgumentParser(description="Split Panorama into Perspective Views")
    parser.add_argument("--image", type=str, help="Path to panorama image")
    parser.add_argument("--depth", type=str, required=False, help="Path to panorama depth")
    parser.add_argument("--anon_mask", type=str, required=False, help="Path to panorama anonymization mask")
    parser.add_argument("--image_out", type=str, required=False, help="Folder to save the output images")
    parser.add_argument("--depth_out", type=str, required=False, help="Folder to save the output depth maps")
    parser.add_argument("--anon_mask_out", type=str, required=False, help="Folder to save output anonymization masks")
    parser.add_argument("--shape", type=str, default="cube", help="Polyhedron shape")
    parser.add_argument("--fov", type=float, default=95.0, help="FOV in degrees")
    parser.add_argument("--res", type=int, default=518, help="Output resolution")
    args = parser.parse_args()
    if not any((args.image, args.depth, args.anon_mask)):
        parser.error("at least one of --image, --depth, or --anon_mask is required")

    generate_cubemap(
        image=args.image,
        depth=args.depth,
        anon_mask=args.anon_mask,
        image_out=args.image_out,
        depth_out=args.depth_out,
        anon_mask_out=args.anon_mask_out,
        shape=args.shape,
        fov=args.fov,
        res=args.res,
    )


if __name__ == "__main__":
    main()

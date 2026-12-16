"""Color a native panorama-camera mesh using the alignment editor's cleanup."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

from align_panorama import (
    HIDDEN_RGB, color_small_hidden_islands, extend_color_to_local_occlusions,
    project, sample_rgb,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('panorama', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pose', type=Path, help='Optional saved panorama_pose.json')
    args = parser.parse_args()
    pose = json.loads(args.pose.read_text()) if args.pose else {}
    center = np.asarray(pose.get('camera_center', [0, 0, 0]), dtype=np.float32)
    angles = pose.get('rotation_xyz_degrees', [0, 0, 0])
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    vertices = np.asarray(mesh.vertices).astype(np.float32)
    faces = np.asarray(mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces.astype(np.uint32)))
    gap = np.full(len(vertices), np.inf, np.float32)
    distance = np.linalg.norm(vertices-center, axis=1)
    for start in range(0, len(vertices), 150000):
        stop = min(start+150000, len(vertices))
        directions = (vertices[start:stop]-center)/np.maximum(distance[start:stop, None], 1e-10)
        rays = np.column_stack((np.broadcast_to(center, directions.shape), directions))
        hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)['t_hit'].numpy()
        gap[start:stop] = np.abs(hit-distance[start:stop])
    raw = np.isfinite(gap) & (gap <= .002) & (distance > 1e-6)
    visible = raw.copy()
    if visible.any():
        visible = extend_color_to_local_occlusions(vertices, visible, gap)
        visible = color_small_hidden_islands(vertices, faces, visible)
    colors = np.full((len(vertices), 3), HIDDEN_RGB, np.uint8)
    rgb = np.asarray(Image.open(args.panorama).convert('RGB'))
    u, v = project(vertices[visible], center, angles)
    colors[visible] = sample_rgb(rgb, u, v)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors/255.)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.stem+'.tmp.ply')
    if not o3d.io.write_triangle_mesh(str(temporary), mesh):
        raise RuntimeError(f'Could not write {temporary}')
    check = o3d.io.read_triangle_mesh(str(temporary))
    if not (np.array_equal(np.asarray(mesh.vertices), np.asarray(check.vertices))
            and np.array_equal(faces, np.asarray(check.triangles))):
        raise RuntimeError('Export changed geometry')
    temporary.replace(args.output)
    report = dict(source=str(args.mesh), panorama=str(args.panorama),
                  camera_center=center.tolist(), rotation_xyz_degrees=angles,
                  vertices=len(vertices), faces=len(faces), raw_visible=int(raw.sum()),
                  cleanup_colored=int((visible & ~raw).sum()), hidden=int((~visible).sum()),
                  hidden_rgb=HIDDEN_RGB, geometry_unchanged=True,
                  visibility_tolerance=.002, local_radius=.08, max_depth_gap=.10,
                  island_max_area=.005, island_radius=.04)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

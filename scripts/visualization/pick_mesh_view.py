#!/usr/bin/env python3
"""Open a mesh in Open3D; press P to save numbered views for Blender rendering."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def ceiling_height(vertices, transform, depth=0.15):
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError('Ceiling depth must be finite and positive')
    vertices = np.asarray(vertices)
    transform = np.asarray(transform)
    z = vertices @ transform[2, :3] + transform[2, 3]
    return float(np.percentile(z, 99.5) - depth)


def clip_ceiling_mesh(vertices, faces, transform, height, vertex_colors=None):
    """Clip triangles to world Z <= height, preserving winding and leaving the top open."""
    if not np.isfinite(height):
        raise ValueError('Ceiling height must be finite')
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    transform = np.asarray(transform, dtype=np.float64)
    if vertex_colors is not None:
        vertex_colors = np.asarray(vertex_colors, dtype=np.float64)
        if vertex_colors.shape != (len(vertices), 3):
            raise ValueError('Expected one RGB color per vertex')
    added_colors = []
    z = vertices @ transform[2, :3] + transform[2, 3]
    inside = z <= height
    counts = inside[faces].sum(axis=1)
    retained = faces[counts == 3]
    added_vertices, added_faces, intersections = [], [], {}

    def intersect(a, b):
        if z[a] == height:
            return int(a)
        if z[b] == height:
            return int(b)
        key = (int(min(a, b)), int(max(a, b)))
        if key not in intersections:
            ratio = (height-z[a])/(z[b]-z[a])
            intersections[key] = len(vertices)+len(added_vertices)
            added_vertices.append(vertices[a]+ratio*(vertices[b]-vertices[a]))
            if vertex_colors is not None:
                added_colors.append(vertex_colors[a]+ratio*(vertex_colors[b]-vertex_colors[a]))
        return intersections[key]

    for triangle in faces[(counts > 0) & (counts < 3)]:
        polygon = []
        for a, b in zip(np.roll(triangle, 1), triangle):
            if inside[a] != inside[b]:
                polygon.append(intersect(a, b))
            if inside[b]:
                polygon.append(int(b))
        # Exact-on-plane corners can be emitted twice by neighboring edges.
        polygon = [v for i, v in enumerate(polygon) if v != polygon[i-1]]
        for i in range(1, len(polygon)-1):
            added_faces.append((polygon[0], polygon[i], polygon[i+1]))
    result_vertices = np.vstack([vertices, np.asarray(added_vertices).reshape(-1, 3)])
    result_faces = np.vstack([retained, np.asarray(added_faces, dtype=np.int64).reshape(-1, 3)])
    if vertex_colors is not None:
        return result_vertices, result_faces, np.vstack([vertex_colors, np.asarray(added_colors).reshape(-1, 3)])
    return result_vertices, result_faces


def camera_payload(parameters, mesh_path, mesh_transform):
    """Open3D uses world-to-camera OpenCV axes; Blender cameras look along -Z."""
    extrinsic = np.asarray(parameters.extrinsic)
    camera_to_world = np.linalg.inv(extrinsic)
    return {
        'mesh_path': str(mesh_path),
        'mesh_matrix_world': mesh_transform.tolist(),
        'width': parameters.intrinsic.width,
        'height': parameters.intrinsic.height,
        'intrinsic_matrix': np.asarray(parameters.intrinsic.intrinsic_matrix).tolist(),
        'extrinsic_world_to_camera': extrinsic.tolist(),
        'camera_position': camera_to_world[:3, 3].tolist(),
        'look_direction': camera_to_world[:3, 2].tolist(),
        'up_direction': (-camera_to_world[:3, 1]).tolist(),
        'blender_camera_matrix_world': (camera_to_world @ np.diag([1., -1., -1., 1.])).tolist(),
    }



def save_numbered_view(output, payload):
    """Reserve a new camera file; never overwrite a view from this or an earlier session."""
    output.parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        path = output.with_name(f'{output.stem}_{number:03d}{output.suffix or ".json"}')
        try:
            with path.open('x') as stream:
                stream.write(json.dumps(payload, indent=2) + '\n')
            return path
        except FileExistsError:
            number += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path, help='Mesh file, e.g. test_mesh.ply')
    parser.add_argument('--output', type=Path, help='Filename base for numbered JSONs (default: mesh folder/view_001.json, view_002.json, ...)')
    parser.add_argument('--z-up', action='store_true', help='Mesh is already Z-up; skip NOVA3R Y-up conversion')
    parser.add_argument('--remove-ceiling', action='store_true', help='Start with the ceiling hidden; C toggles it')
    parser.add_argument('--ceiling-height', type=float, help='Cut height in displayed world Z coordinates')
    parser.add_argument('--ceiling-depth', type=float, default=0.15, help='Automatic cut depth below the 99.5th height percentile')
    args = parser.parse_args()
    if args.ceiling_depth <= 0 or not np.isfinite(args.ceiling_depth):
        parser.error('--ceiling-depth must be finite and positive')
    if args.ceiling_height is not None and not np.isfinite(args.ceiling_height):
        parser.error('--ceiling-height must be finite')
    mesh_path = args.mesh.expanduser().resolve()
    if not mesh_path.is_file():
        parser.error(f'Mesh not found: {mesh_path}')
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty() or not mesh.has_triangles():
        parser.error('File does not contain a triangle mesh')
    transform = np.eye(4)
    if not args.z_up:
        transform[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        mesh.transform(transform)
    mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors():
        mesh.paint_uniform_color([0.5, 0.5, 0.5])
    original_mesh = copy.deepcopy(mesh)
    cut_height = args.ceiling_height if args.ceiling_height is not None else ceiling_height(np.asarray(mesh.vertices), np.eye(4), args.ceiling_depth)
    cut_enabled = args.remove_ceiling
    original_faces = np.asarray(original_mesh.triangles).copy()
    original_colors = np.asarray(original_mesh.vertex_colors).copy()

    def apply_cut():
        if cut_enabled:
            vertices, faces, colors = clip_ceiling_mesh(
                np.asarray(original_mesh.vertices), original_faces, np.eye(4), cut_height,
                vertex_colors=original_colors)
        else:
            vertices, faces = np.asarray(original_mesh.vertices), original_faces
            colors = original_colors
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
        mesh.compute_vertex_normals()

    apply_cut()
    output = (args.output or mesh_path.parent / 'view.json').expanduser().resolve()
    viewer = o3d.visualization.VisualizerWithKeyCallback()
    if not viewer.create_window('Mesh view — P: save | C: ceiling | [ / ]: cut height | Esc: close', width=1280, height=960):
        raise RuntimeError('Could not open a window. Run this on a desktop with a display.')
    viewer.add_geometry(mesh)
    options = viewer.get_render_option()
    options.mesh_show_back_face = True
    options.mesh_color_option = o3d.visualization.MeshColorOption.Color
    options.background_color = np.asarray([0.18, 0.18, 0.18])
    control = viewer.get_view_control()
    control.set_lookat(mesh.get_center())
    control.set_up([0, 0, 1])
    control.set_front([1, -1, 0.8])
    control.set_zoom(0.7)

    def save_view(vis):
        params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        if params.intrinsic.width <= 0 or not np.isfinite(params.extrinsic).all():
            print('Could not capture this camera. Use a perspective view and try again.')
            return False
        payload = camera_payload(params, mesh_path, transform)
        payload['ceiling_cut'] = {'enabled': cut_enabled, 'height': cut_height, 'coordinate_frame': 'world_z', 'method': 'clip_triangles_at_height'}
        saved_path = save_numbered_view(output, payload)
        print(f'\nSaved camera: {saved_path}\n'
              f'Position: {payload["camera_position"]}\n'
              f'Look direction: {payload["look_direction"]}\n'
              f'Up direction: {payload["up_direction"]}\n'
              'Send the JSON file to reproduce this exact view.\n', flush=True)
        return False

    def update_cut(vis, delta=0.0, toggle=False):
        nonlocal cut_enabled, cut_height
        if toggle:
            cut_enabled = not cut_enabled
        cut_height += delta
        apply_cut()
        vis.update_geometry(mesh)
        print(f'Ceiling removal: {cut_enabled}; world-Z cut height: {cut_height:.3f}', flush=True)
        return False

    viewer.register_key_callback(ord('C'), lambda vis: update_cut(vis, toggle=True))
    viewer.register_key_callback(ord('['), lambda vis: update_cut(vis, delta=-0.05))
    viewer.register_key_callback(ord(']'), lambda vis: update_cut(vis, delta=0.05))
    viewer.register_key_callback(ord('P'), save_view)
    print('Left drag: orbit | Ctrl + left drag: pan | Wheel: zoom\n'
          'C: toggle ceiling removal | [: lower cut 5 cm | ]: raise cut 5 cm\n'
          'Press P to save a new view_001.json, view_002.json, ...; Esc to close. Existing views are preserved.', flush=True)
    try:
        viewer.run()
    finally:
        viewer.destroy_window()


if __name__ == '__main__':
    main()

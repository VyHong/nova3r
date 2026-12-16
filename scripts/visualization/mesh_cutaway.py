"""Shared world-Z ceiling cut for the view picker and Blender renderer."""
import numpy as np


def ceiling_height(vertices, transform, depth=0.15):
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError('Ceiling depth must be finite and positive')
    vertices = np.asarray(vertices)
    transform = np.asarray(transform)
    z = vertices @ transform[2, :3] + transform[2, 3]
    return float(np.percentile(z, 99.5) - depth)


def ceiling_face_mask(vertices, faces, transform, height):
    """Keep only triangles entirely below the plane; do not cap the opening."""
    if not np.isfinite(height):
        raise ValueError('Ceiling height must be finite')
    transform = np.asarray(transform)
    z = np.asarray(vertices) @ transform[2, :3] + transform[2, 3]
    return np.all(z[np.asarray(faces)] <= height, axis=1)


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

"""Fill mesh boundary holes using Open3D's general triangulation, for rendering."""
import argparse
import json
from pathlib import Path
import numpy as np
import open3d as o3d

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mesh', type=Path)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--max-radius', type=float, default=0.5, help='Approximate maximum hole radius in mesh units')
args = parser.parse_args()
if args.output.resolve() == args.mesh.resolve():
    parser.error('Output must differ from input')
if args.max_radius <= 0:
    parser.error('--max-radius must be positive')
mesh = o3d.io.read_triangle_mesh(str(args.mesh))
vertices = np.asarray(mesh.vertices).copy()
faces = np.asarray(mesh.triangles).copy()
print(f'Input: {len(vertices)} vertices, {len(faces)} faces; filling radius <= {args.max_radius}', flush=True)
filled = o3d.t.geometry.TriangleMesh.from_legacy(mesh).fill_holes(hole_size=args.max_radius).to_legacy()
# The CPU hole-filling backend uses float32. Restore original coordinates
# after confirming it retained vertex indexing and all original triangles.
assert len(filled.vertices) == len(vertices)
assert np.array_equal(faces, np.asarray(filled.triangles)[:len(faces)])
filled.vertices = o3d.utility.Vector3dVector(vertices)
# The backend can round color values outside [0, 1]. Vertex indexing is
# unchanged, so retain the source colors exactly instead of its conversion.
if mesh.has_vertex_colors():
    filled.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors).copy())
filled.compute_vertex_normals()
v = np.asarray(filled.vertices)
f = np.asarray(filled.triangles)
args.output.parent.mkdir(parents=True, exist_ok=True)
assert o3d.io.write_triangle_mesh(str(args.output), filled)
report = dict(source=str(args.mesh), output=str(args.output), method='open3d_boundary_hole_triangulation',
              max_radius=args.max_radius, vertices_before=len(vertices), vertices_after=len(v),
              faces_before=len(faces), faces_after=len(f), added_faces=len(f)-len(faces),
              original_vertex_positions_unchanged=bool(np.array_equal(vertices, v)),
              original_faces_unchanged=bool(np.array_equal(faces, f[:len(faces)])),
              source_modified=False)
args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)

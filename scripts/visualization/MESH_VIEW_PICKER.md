# Pick and save mesh viewpoints

Use the standalone Open3D picker on a desktop with a display. Requires
`open3d` and `numpy`.

```bash
python scripts/visualization/pick_mesh_view.py /path/to/test_mesh.ply
```

Left-drag to orbit, Ctrl-left-drag to pan, and use the wheel to zoom.
Press **P** at each desired viewpoint; press **Esc** to close.

Meshes with vertex colors display those colors automatically; uncolored meshes
use grey. Ceiling cuts preserve colors and interpolate them at new edge vertices.

Each save creates a separate camera file beside the mesh: `view_001.json`,
`view_002.json`, etc. Existing files, including `view.json`, are preserved;
reopening the picker skips occupied numbers. To choose a directory and prefix:

```bash
python scripts/visualization/pick_mesh_view.py /path/to/test_mesh.ply \
  --output /path/to/views/inside.json
```

This saves `inside_001.json`, `inside_002.json`, etc. Use `--z-up` for a mesh
already in Z-up coordinates; otherwise the picker converts NOVA3R Y-up to Z-up
for viewing. The original mesh is never modified.

Each JSON records mesh transforms, image dimensions, camera intrinsics,
world-to-camera extrinsics, camera position, look/up directions, and the
camera transform for Blender.

## Render a saved view

```bash
blender --background --python scripts/visualization/render_saved_mesh_view.py -- \
  /path/to/views/inside_001.json --mesh /path/to/test_mesh.ply \
  --output /path/to/render.png
```

The renderer uses Blender Cycles with an OptiX GPU. Camera geometry and mesh
transforms come from the JSON; lighting and materials are configured by the
renderer.

For overhead and ceiling-cutaway shots, use `--transparent --images-only`.
These shots should be RGBA PNGs with a transparent background. For faithful
panorama vertex colors, also use `--vertex-colors --lighting-mode unlit --exposure 0`.

Use `--device CPU` if OptiX initialization is unavailable or slow. If a saved
camera is immediately behind a wall that the picker clipped away, use
`--near-clip 0.2` (mesh units) to skip that nearby surface without moving the
camera. The renderer keeps two-sided materials, matching the picker's
`mesh_show_back_face = True`.

For thin UDF meshes with black patches after winding repair, try
`--two-sided-lighting`. It uses geometric face normals oriented toward each
incoming ray for direct and indirect shading, instead of interpolated vertex
normals. Both sides use the same reflective grey material. This changes shading
only; it does not fill holes, remove overlapping sheets, or suppress shadows.
The output settings record `shading_normals: ray_facing_geometric`.

To compare shading artifacts without changing geometry, use `--lighting-mode`:

- `physical` (default): ordinary Cycles lighting and shadows.
- `no-shadows`: disable the mesh's visibility to shadow rays. Indirect light
  still interacts with the mesh; this is a diagnostic rather than a full
  removal of every occlusion effect.
- `ao`: grey ambient occlusion only, with a 0.05 mesh-unit radius.
- `studio`: viewer-style, two-sided headlight shading with an ambient floor,
  evaluated through emission so shadows and indirect lighting do not darken it.
  This is a presentation shader rather than physically traced illumination.

Each render records the selected mode in its `.settings.json` file.

For conservative hole filling on a winding-repaired rendering copy:

```bash
python scripts/visualization/fill_small_render_holes.py winding_fixed.ply \
  --output winding_fixed_holes_filled.ply --max-diameter 0.03
```

This caps only simple convex boundary loops of at most 64 edges, at most 0.03
mesh units in diameter, and within 0.003 units of a plane. For metre-scale
meshes, these limits are 3 cm and 3 mm. Original faces and vertex positions
are preserved; caps add center vertices and triangles with winding opposite
to the existing boundary. Large openings, branching boundaries, and concave
loops are skipped. A JSON sidecar records the changes. Render with the same
lighting and camera to compare the geometric effect.

For a heavier pass that also triangulates concave boundary loops:

```bash
python scripts/visualization/fill_render_holes.py winding_fixed.ply \
  --output winding_fixed_heavy_fill.ply --max-radius 0.5
```

This uses Open3D's general hole triangulation with an approximate maximum
radius of 0.5 mesh units (50 cm for metre-scale meshes). It can cap intentional
openings, so keep it as a separate rendering copy. Original vertex coordinates
and faces are verified and retained. It does not weld cracks or remove
intersecting sheets. The JSON sidecar records the number of added triangles.

## Preview and save an outside view without the ceiling

Press **C** in the picker to toggle ceiling removal. Press **[** to lower the
cut plane by 0.05 mesh units, or **]** to raise it. The camera stays in place.
You can also start with the ceiling hidden:

```bash
python scripts/visualization/pick_mesh_view.py test_mesh.ply --remove-ceiling
```

The automatic cut is 0.15 units below the 99.5th percentile of displayed world-Z
vertex heights. Override it with `--ceiling-height HEIGHT` (absolute world Z),
or change the automatic depth with `--ceiling-depth DEPTH`. Mesh units are
metres for the evaluated room meshes.

Press **P** to save the camera and current `ceiling_cut` settings. The Blender
renderer honors these automatically; add `--transparent` for an outside PNG
with an alpha background. Existing views without this field render unchanged.
The preview and renderer clip triangles at the plane, retaining their lower
portions and leaving the top open. Large wall triangles are split rather than
discarded. Older saved ceiling-cut settings also use the corrected clipping. This cuts upper walls and any other geometry above the
height too; it does not identify ceiling materials or modify the source mesh.

## Render a scene against existing baseline exports

```bash
python scripts/visualization/render_scene_baselines.py /path/to/scene --views 1 2
```

This expects `test_mesh_taubin30.ply`, numbered camera JSONs, the baseline
`<method>/predictions/*pred*.ply` exports, and the saved ground-truth
`world_to_geometry` transform. Outputs go to
`renders_taubin30_baselines/view_001/<method>.png` (and the other views).
The batch keeps cameras, grey material, exposure, and light placement fixed
across methods; baseline world coordinates are transformed only at render time.
Saved ceiling cuts apply to every method, and cutaway views get transparency.
Baseline exports are not smoothed, remeshed, or rewritten. Exports without
faces render as instanced 1 cm-radius spheres at their original points; this
is a point-cloud display rather than a reconstructed surface. Each image has
settings and logs, and the batch manifest records source files and completion.

Use `render_saved_mesh_view.py --images-only` to save only the PNG without a
settings sidecar. Camera inputs and any redirected logs can be kept in `/tmp`
when preparing a folder intended to contain only comparison images.

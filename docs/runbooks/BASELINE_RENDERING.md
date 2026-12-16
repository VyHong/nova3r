# Baseline rendering decisions

User decision recorded 2026-11-14. Applies to VolFill, PaGeR, and LaRI qualitative renders.

## Geometry and alignment

- Render full native geometry. Use an original triangle mesh when available;
  when a method outputs points, render its complete valid point cloud directly.
  Do not reconstruct a mesh merely to change the appearance of a point cloud.
- Fit alignment on deterministic subsamples, normally at most 100,000 source
  points and 100,000 GT points per face (PaGeR uses one global cloud).
  LaRI's first-layer pixel correspondence initialization uses at most 100,000
  matched pairs, followed by camera-space Chamfer on subsampled all-layer points
  and frustum GT. Apply the resulting transform to every valid native point.
- Preserve saved alignment when changing render density. Do not refit just for
  a render. A historical transform can be reused even when its original fitting
  protocol differs; record its original protocol rather than relabeling it.
- No random render/export point cap, smoothing, hole filling, surface
  reconstruction, or decimation for these baselines unless explicitly requested.
  Invalid/nonfinite/empty-value masks and the model's native validity/near-surface
  threshold still apply. Shared camera ceiling cuts are view clipping, not
  downsampling; record their removed point/face counts separately.
- Preserve the camera, lighting, material, and point radius across a density
  comparison. The established comparison views use point radius 0.01 scene units.
- Evaluation metric subsampling is independent of the full render source.

## Native sources

- **LaRI:** all valid points from all five 512×512 layers of each of six faces
  (up to 7,864,320 points), transformed by saved per-face scale/translation.
- **VolFill:** all selected near-surface voxel centers from the native 256³
  fields, threshold 0.8 voxel units for the current runs. The evaluator's
  100k-per-face cap is not a render policy. Upstream visualization's default
  300k cap must also be bypassed (`field_to_pointcloud` has no such cap).
- **PaGeR:** every valid pixel in the native ERP point map, including the normal
  model/sky/edge/anonymization masks; no random 100k export cap.

Use `scripts/visualization/baseline_render_sources.py` to select verified full
sources. Missing full exports must produce an explicit error, never a silent
fallback to a sampled evaluation cloud.

## Provenance

Keep native fields/point maps where possible. Record source and alignment paths,
SHA-256 hashes, model settings, inference and fitting seeds, native valid counts,
alignment sample counts/protocol, saved transforms, export counts, camera,
clipping, point radius, and the renderer's actual input count. Record whether
inference was regenerated. Regeneration can produce numerical differences;
do not claim it is the exact original prediction without checking.

Current exporters:

- `export_dense_pager_scene.py`: complete valid native PaGeR cloud.
- `render_dense_lari_saved_alignment.py`: full LaRI cloud with frozen alignment.
- `render_dense_volfill_saved_alignment.py`: uncapped VolFill cloud with frozen
  alignment; retains raw fields and can reuse them.

## Current comparison images

The canonical `lari.png` and `volfill.png` in all three requested comparison
views now use complete native clouds with frozen saved alignments. The original
capped images have been replaced. Existing raw ScanNet++ variants were reused,
without rerendering. Full-density variants remain beside the canonical PNGs.

| Scene | LaRI input points | VolFill input points |
| --- | ---: | ---: |
| Bedroom | 7864320 | 972781 |
| Living room | 7864320 | 1186401 |
| ScanNet++ | 7864320 | 1362837 |

Counts are before saved camera ceiling clipping. Both 3D-FRONT VolFill exports
reuse original raw fields; ScanNet++ VolFill was regenerated and its numerical
differences remain documented. PaGeR corrected inputs contain 534,419 (bedroom),
531,565 (living room), and 1,711,012 (ScanNet++) valid points. See each view's
`verified_baselines.json`, render settings, and native export provenance.

## Output and lighting preferences (2026-11-15)

Final render view folders contain PNGs only, named by method (`ours.png`,
`ground_truth.png`, `lari.png`, `nova3r.png`, `pager.png`, `volfill.png`,
`genrecon.png`). Do not leave camera JSONs, settings sidecars, logs, duplicate
`*_full_density.png` images, or diagnostic subfolders there. Use temporary
camera configurations/diagnostics and remove them after rendering. Keep source
model/evaluation provenance outside the image folder; summarize render decisions
in Markdown when needed.

For the 9071e139d9 view, the user requested a neutral result with one generic
broad overhead light, rather than strong multi-fill or boosted exposure. Place
the light inside the room below the actual ceiling (raycast), and share its
position, energy, camera, gray material and exposure across methods. The current
preset is a 300 W, 3-unit area light 15 cm below the ceiling, exposure -0.4,
no added soft emission and no multi-fill. Geometry, alignments and density stay
fixed during lighting adjustments. Reuse existing correct raw renders unless
a requested lighting/camera change requires rerendering.

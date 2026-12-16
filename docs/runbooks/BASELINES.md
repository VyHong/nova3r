# Baseline Evaluation Runbook

## Install extra baseline dependencies from the ZIP

Start with the original, working `nova3r` environment and cloned baseline
repositories under `third_party/`. The bundle contains extra baseline packages,
their supporting Python dependencies, and compiled GenRecon extensions. It does
**not** contain the `nova3r` environment, PyTorch, torchvision, Triton, CUDA
runtime packages, datasets, or model checkpoints.

```bash

apt update
apt install --reinstall gcc-13 g++-13 libgcc-13-dev
apt install --reinstall libc6-dev -y
conda activate nova3r
bash scripts/setup/install_baseline_dependencies.sh /mnt/home/vyhong/deps.zip
```

The installer validates the bundle's Python, architecture, PyTorch and
torchvision versions, extracts to a temporary directory, and installs the wheels
without accessing the network. PyTorch and its CUDA stack remain in the original
environment. The compiled wheels require a compatible Linux/CUDA/GPU setup;
this is not a universal installer for other PyTorch versions. Some native
extensions may still compile kernels on first use and require a CUDA toolkit.

Common packages install into the activated environment. VolFill's separate
package versions install under `$CONDA_PREFIX/share/nova3r-baselines/volfill`,
which its worker reads automatically. Temporary extraction files are removed
when installation ends. No complete environment copy is created.

```bash
# Validate compatibility and preview package installation without installing:
bash scripts/setup/install_baseline_dependencies.sh /mnt/home/vyhong/deps.zip --dry-run
```

Before installing wheels, the installer compiles and links a small shared library
using the active Python headers and `CC` (default `gcc`). This catches missing
`libgcc` and `libc_nonshared.a` files that otherwise fail only when GenReCon
builds Triton's CUDA helpers at inference time. The ZIP does not contain these
system development libraries. On Debian/Ubuntu, install or repair them with:

```bash
bash scripts/setup/install_baseline_dependencies.sh /mnt/home/vyhong/deps.zip --install-system-deps
```

This explicit option uses apt and requires network access and root or sudo. It
reinstalls `build-essential`, `libc6-dev`, `python3-dev`, and the `libgcc` development
package matching the active GCC major version. It cannot be combined with
`--dry-run`. On other distributions, install equivalent development packages
manually. The default path remains offline and reports actionable errors if
the compiler check fails. A passing compiler check does not validate GPU drivers
or replace an inference smoke test.

Installation finishes with `pip check`. Packages already installed at the same
version are reused. Errors do not roll back packages installed in earlier steps.
Baseline source repositories, their initialized submodules, model weights, and
system GPU drivers remain separate prerequisites.

The original bundle's FlexGEMM, O-Voxel, CuMesh, nvdiffrast, and nvdiffrec kernels were built for
Hopper (`sm_90`) without a compatible Ada fallback. Matching Python, Torch, and
CUDA versions does not make those binaries executable on an RTX 4090 (`sm_89`).
Imports can pass while the first sparse-convolution or meshing kernel fails with
`no kernel image is available for execution on the device`. Rebuild those five
packages with `TORCH_CUDA_ARCH_LIST='8.9+PTX'` for this machine. Keep rebuilt
wheels and source/build provenance under
`artifacts/cuda_extensions/genrecon_sm89/`; reinstalling the original ZIP can
overwrite these GPU-specific repairs. GenReCon should use
`ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers`, its default low-VRAM mode,
and one worker for the first full-scene smoke test on the 24 GB GPU.


To rebuild a bundle from a working installation (including the VolFill
supplements in `deps/volfill-runtime`), use:

```bash
python scripts/setup/bundle_baseline_dependencies.py --output /tmp/baseline-extras/deps
```

The resulting `deps/manifest.json` records all packaged distributions and the
required base stack versions. Zip the resulting `deps/` directory to distribute
it. The installer also accepts any custom archive path as its first argument.

## Manual GenRecon installation reference


```bash
apt update
apt install --reinstall gcc-13 g++-13 libgcc-13-dev
apt install --reinstall libc6-dev -y

cd /mnt/home/vyhong/projects/nova3r/third_party/GenRecon

git submodule update --init --recursive

python -m pip install \
  easydict \
  ninja \
  transformers==4.57.3 \
  lpips \
  kornia \
  timm \
  psutil \
  xformers

export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')"

. ./setup.sh \
  --nvdiffrast \
  --nvdiffrec \
  --cumesh \
  --o-voxel \
  --flexgemm

```

## Default meshing for our model

Dense `mesh_udf` now defaults to the tuned 768 preset used by the ongoing
ScanNet++ and 3D-FRONT evaluations:

```yaml
mesh_mc: 768
mesh_udf_reference_resolution: 512
mesh_bounds_padding: 0.05
mesh_udf_surface_threshold: 0.01
mesh_udf_normal_band_voxels: 2.0
mesh_udf_query_batch_size: 262144
mesh_udf_vertex_batch_size: 131072
mesh_udf_streamed_grid: true
mesh_udf_fast_cleanup: true
mesh_udf_mc_tile_cells: 0
smooth_borders: false
```

Explicit config and CLI values still override defaults. Set
`mesh_udf_reference_resolution: null` to use native-resolution distance cutoffs.
Sparse-brick extraction defaults to no reference resolution because it does not
support that option. Other mesh methods retain their defaults. Existing saved
configs with explicit older settings retain those settings.
The evaluation launcher uses 16 OMP/MKL threads, 8 OpenBLAS threads and 100 flow
steps; these runtime/model settings are separate from the mesher defaults.


Mesh extraction defaults to `mesh_bounds_padding: 0.05`: each side receives
5% of that axis's full box dimension. This margin applies to both sampling and
snug clipping, preserving boundary surfaces such as floors. Explicit config or
`--mesh-bounds-paddings` values override this default.

Mesh extraction samples on a decoder-coordinate-axis-aligned box enclosing
its transformed snug oriented bounds, then removes every triangle with any
vertex outside those snug bounds. This applies when bounds are inferred from
the surface; explicit `mesh_bounds` remain axis-aligned without an inferred snug
box. Boundary caps are not added. Use `--no-mesh-axis-aligned-snug-clip` with
`training/test.py` to reproduce the previous oriented-grid extraction, or set
`mesh_axis_aligned_snug_clip: false` in the config.

The six-scene qualitative rerun is under `artifacts/qualitative_scenes_1024/`.
It uses MeshUDF resolution 1024, CFG 5, zero padding, surface threshold 0.01,
and `exp_output/hunyuandit_panorama/checkpoints/last-v1.ckpt`.

At high resolution, MeshUDF automatically tiles marching cubes when the native
32-bit face-buffer indexing limit would be exceeded. Tiled fields are rescaled
to preserve the full grid's distance cutoff. The six-scene rerun also uses
streamed-grid sampling and fast cleanup to reduce memory use.

Future qualitative runs prepared by `artifacts/qualitative_scenes_1024/prepare.py`
and its run script use 1% padding. Existing zero-padding result files retain
their original metadata. The two padded 3DFront candidate outputs are the
preferred versions under `3dfront_candidates/ours_padded/`.

## Direct single-ERP baseline ablation

Run LaRI, released NOVA3R, and VolFill across the final ScanNet++, SAGE-10K,
and 3D-FRONT test manifests:

```bash
conda activate nova3r
bash scripts/eval/benchmark_erp.sh all all
```

Arguments can select one model and dataset, e.g. `lari scannetpp`. Additional
runner flags follow those arguments. The launcher requires CUDA and uses
`datasets/scannetpp/panos/updated_final_test_100_prepared_erp` for ScanNet++.
It passes the panorama directly through each model's existing image preprocessing;
no cubemap faces or intrinsics are supplied. NOVA3R uses its official single-view
image duplication. LaRI and VolFill treat ERP as an ordinary image, so this is an
input ablation, with their native predicted XYZ retained rather than reinterpreted
as spherical depth. NOVA3R and VolFill receive one global GT scale/translation fit for scoring.
LaRI now initializes scale and camera-Z translation from first-layer pixel
correspondences using spherical ERP GT raycasts, then refines scale and XYZ
translation in panorama camera coordinates against all GT. The native predicted
XYZ is retained; it is not reinterpreted as spherical depth. Centered padding
bands are excluded from every layer. Fits use deterministic subsamples capped
at 100,000 points; the composed transform applies to all valid native points.
Camera poses place predictions for evaluation; GT geometry is used for alignment
and metrics, not as model input.

Results, visible/occluded/complete tables, and aligned predictions are saved in
`eval_results/baselines/<model>/<dataset>_single_erp`. Resume is enabled.

ERP preprocessing preserves the panorama aspect ratio: NOVA3R fits the full
panorama into 518×392 with centered black padding (2:1 content is 518×259),
and LaRI fits into 512×512 (2:1 content is 512×256). VolFill uses `max_size=504`, giving exactly 504×252 for 2:1 ERP input,
with both dimensions divisible by 14. Non-2:1 ERP inputs fail explicitly.
Its MoGe branch receives the original image through upstream preprocessing. ERP resume requires the
`aspect_preserving_v1` record marker, recomputing older preprocessing results.

`benchmark_erp.sh all all` runs all nine model/dataset jobs in parallel.
A single-model `all` invocation also parallelizes its three datasets. Logs are
written under `eval_results/baselines/erp_suite/` as `<model>_<dataset>.log`.
Each job holds a model/dataset-specific lock to prevent duplicate launches.
Ensure the GPU has memory for the concurrent models. Resume remains enabled.

## Panorama colors on qualitative meshes

The accepted projection and cleanup recipe for the two padded 3D-FRONT meshes
is saved in [the colorization README](../../artifacts/panorama_mesh_colorization/README.md).
Run `OMP_NUM_THREADS=4 python artifacts/panorama_mesh_colorization/colorize.py --preset 3dfront-padded`
from the repository root in the `nova3r` environment. The same script accepts custom
`--mesh` and `--panorama` inputs; saved ScanNet++ recipes are listed by `--help`. The script projects ERP RGB,
colors nearby small hidden islands to remove blue speckles, and leaves other
hidden surfaces muted slate blue. The README records all thresholds and the
coordinate convention. This visualization cleanup does not alter mesh geometry
or evaluation visibility metrics.

### World Tracing on one ERP image

Run a single 3D-FRONT test panorama using the World Tracing scene checkpoint:

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python BENCHMARK_SUFFIX=smoke \
  bash scripts/eval/benchmark_erp.sh worldtracing 3dfront --limit 1 --fail-fast
```

The optional `--worldtracing-checkpoint /path/to/model.pt` uses a local
checkpoint. The default resolves `hf://haoz19/scene-model-6layer-840` and
caches it under the launcher's `HF_HOME`. Use `--worldtracing-python` if
World Tracing requires a separate interpreter.

This ERP ablation runs the released r69l model once on a centered 840×420
panorama inside its required 840×840 input. Padding is masked and removed
from all six output layers. The camera pose places the native predicted XYZ
in world coordinates, and the evaluator fits one global scale and XYZ
translation to GT, as for VolFill and NOVA3R in single-ERP mode. Results,
visibility metrics, and aligned point clouds are written under
`eval_results/baselines/worldtracing/3dfront_single_erp_smoke`.

If the global alignment gives a poor fit, compare the same sample with LaRI's
first-layer spherical-ray initialization followed by camera-space Chamfer
refinement:

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python BENCHMARK_SUFFIX=smoke_initialized \
  bash scripts/eval/benchmark_erp.sh worldtracing 3dfront --limit 1 --fail-fast \
  --worldtracing-alignment initialized-chamfer
```

For an experimental single-image reprojection, use
`--worldtracing-alignment spherical-initialized-chamfer` and a separate
`BENCHMARK_SUFFIX`. This places the native camera-space range from each
predicted layer on the corresponding ERP pixel ray. World Tracing's
first layer then initializes the same LaRI fit and refinement. Keep these
results separate from the native-XYZ baseline.

The released checkpoint is gated. If the launcher cannot find your existing
Hugging Face credentials, keep your authenticated `HF_HOME` and set
`HF_HUB_CACHE="$PWD/checkpoints/hf_baselines/hub"` separately to use the
project cache.

### World Tracing cubemap benchmark

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python \
  bash scripts/eval/benchmark_single_image.sh worldtracing all
```

The launcher runs the three 100-scene splits serially. For each panorama,
the persistent r69l worker processes the six 90° faces one at a time and
keeps the six native point layers per face. The evaluator fits scale and
translation independently against each ground-truth frustum, merges the
aligned faces, and reports the shared visibility and complete-scene metrics.
Successful records are checkpointed per scene under
`eval_results/baselines/worldtracing/<dataset>_independent_faces_cube90`.
Add `--save-predictions` when dense aligned point clouds are needed.
Use `HF_HUB_OFFLINE=1` once the checkpoint is cached.

## VolFill empty cubemap face recovery

The single-image adapter omits empty/nonfinite face clouds from alignment and
merging. Nonempty faces are fitted normally and the merged cloud is scored
against the unchanged full GT target. Results record omitted face IDs in
`empty_faces`; the total sample fails only if all input faces are empty (or
another inference/alignment error occurs). The original panorama-only empty
prediction cannot be recovered by this policy because it has no other views.

Resume accepts legacy VolFill cubemap settings without an explicit
`input_projection` key, treating them as cubemap only. This preserves successful
old records while retrying failed ones. Before the first recovery, old result
files were backed up under `artifacts/volfill_empty_face_recovery/<dataset>/`.
Recovery logs are in that directory as `<dataset>.log`.

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python \
  bash scripts/eval/benchmark_single_image.sh volfill all
```

## LaRI cubemap: merge before alignment

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python \
BENCHMARK_SUFFIX=merged_layers_global \
  bash scripts/eval/benchmark_single_image.sh lari all --lari-alignment merged-chamfer
```

This mode flattens all five XYZ layers per face, drops nonfinite and exact-zero
XYZ entries, transforms all six faces into world coordinates, concatenates them,
and samples the merged cloud for a single global GT Chamfer scale/translation fit.
It does not average layers or fit individual faces. Empty faces are omitted; an
all-empty sample fails. The scene point checkpoint has no occupancy prediction
(its mask is a zero placeholder), so finite absent-surface predictions cannot be
identified without a separate segmentation checkpoint. No holes are filled.
The separate output suffix preserves earlier benchmark results.

### Merge LaRI layers within each face, then align faces independently

```bash
BENCHMARK_PYTHON=/opt/conda/envs/nova3r/bin/python \
BENCHMARK_SUFFIX=merged_layers_per_face \
  bash scripts/eval/benchmark_single_image.sh lari all --lari-alignment all-chamfer
```

For each cubemap face, flatten all five layers into one XYZ cloud, discard
NaN/Inf and exact-zero XYZ, and fit that cloud independently to GT points in
its camera frustum using Chamfer scale/translation alignment. Merge the six
aligned face clouds afterward; do not perform another global alignment.

Faces with no valid GT points in their alignment target are skipped and recorded
in `skipped_faces` with reason `no_valid_gt_points`. Their predictions are omitted
from the merged cloud; the full GT scoring target stays unchanged. A sample
fails if no alignable faces remain. Resume retains successful samples and retries
previous failures.

### LaRI evaluation throughput

Visibility geometry loading skips GLB materials and textures. Metrics only
consume vertex/face arrays; the old scene concatenation also built an unused
texture atlas. A real SAGE scene took 40.9–44.8 seconds through the old loader
and 1.28–1.31 seconds with materials skipped, with exactly identical float32
vertices and int64 faces. A synthetic multi-material GLB regression test also
checks geometry and face ordering, alongside the anonymization tests.

A complete one-panorama validation took 82.4 seconds before and 37.1 seconds
after the change, including model startup under concurrent GPU load. Its nine
metrics differed by less than 0.003 percentage points (or 0.002 cm for CD);
the alignment optimizer already has small GPU numerical variability. This
single-scene timing does not guarantee the same gain for every panorama.

Six-face batching was also measured: model inference fell from 0.79 seconds
to 0.47 seconds, with small point-map numerical changes. It was not enabled:
the larger gain comes from geometry loading. Alignment remains 300 iterations
per face at LR 0.1, with the same six faces, 100k-point scoring, seeds and
visibility protocol. New records include `timings` for prediction, GT preparation,
face alignment, metrics and total time.

Raw measurements and metric comparisons are under
`eval_results/baselines/lari/merged_layers_per_face_suite/` in
`geometry_speed_probe.json`, `geometry_full_metric_comparison.json`,
`profile_baseline.log`, `profile_fast_geometry.log` and `batch_speed_probe.json`.
The resumable supervisor is `scripts/eval/resume_lari_corrected.py`; its current
state is `resume_status.json` in that same suite directory.

## Qualitative render policy

Use full native VolFill, PaGeR, and LaRI geometry, with alignment fitted on
subsamples. See [BASELINE_RENDERING.md](BASELINE_RENDERING.md) for the user
decisions, source selection, and provenance requirements.

## LaRI machine readiness after dataset mounts

Run the input check in the execution environment that can see the dataset FUSE
mounts (outside the Codex filesystem sandbox):

```bash
/opt/conda/envs/nova3r/bin/python scripts/eval/check_lari_inputs.py
```

It checks every final test entry for six images, camera metadata, poses, GT
surfaces, and visibility meshes, writes
`eval_results/baselines/lari/input_readiness.json`, and exits nonzero if any
sample is missing required inputs. A mount process existing does not mean its
files are ready. In particular, SAGE requires the separate
`/tmp/datasets/sage-10k/panorama-scenes` mesh mount.

The machine preflight verified RTX 4090 CUDA execution, offline LaRI checkpoint
loading and inference, all three CUDA Chamfer integration tests, and one full
ScanNet++ sample with initialized camera Chamfer and visibility metrics.
Evidence is under `eval_results/baselines/lari/machine_readiness/`.
The supervisor runs two datasets concurrently by default and queues the third.
Each dataset waits for its own input check to pass, retries incomplete runs, and
resumes successful records with the initialized camera-space alignment. Run using:

```bash
/opt/conda/envs/nova3r/bin/python scripts/eval/resume_lari_initialized.py --parallel 2
```

Live status and per-dataset logs are in
`eval_results/baselines/lari/initialized_camera_chamfer_suite/`. The optional
`--pause-keepalive-pid PID` pauses only a verified `gpu_keepalive.py` process
while the suite runs and restores it on completion or graceful shutdown.
CUDA alignment uses deterministic 100k-point fitting, 300 iterations, and the
existing learning rate; concurrency does not reduce the evaluation protocol.


Corrected LaRI ERP rerun (100 samples per dataset, separate from legacy ERP):

```bash
BENCHMARK_SUFFIX=initialized_camera_chamfer NOVA3R_CHAMFER_CUDA=1 \
  bash scripts/eval/benchmark_erp.sh lari all --lari-alignment initialized-chamfer
```

Outputs are `eval_results/baselines/lari/<dataset>_single_erp_initialized_camera_chamfer`;
logs are in `eval_results/baselines/erp_suite_initialized_camera_chamfer`.
Records identify `lari_first_layer_initialized_camera_erp_chamfer`, spherical
pixel-center correspondences, exclusion of square padding, initialization,
refinement, and the composed world-space transform. Resume rejects old global-fit
settings. Nonpositive initial scales remain explicit failed samples.

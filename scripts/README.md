# Scripts

This directory contains executable project workflows:

- `data/`: dataset download, rendering, cubemap generation, and mask preparation utilities.
- `eval/`: baseline evaluation launchers (`benchmark_single_image.sh`, `benchmark_erp.sh`, `eval_scrream_n{1,2}_stage2.sh`, `run_gt_bounds_suite.py`).
- `inference/`: the NOVA3R demo (`demo_nova3r.py`, `demo_nova3r_ae.py`) and standalone panorama inference (`predict_panorama.py`).
- `panorama_alignment/`: interactive panorama-to-mesh alignment and vertex coloring.
- `preprocessing/`: image feature (`features/`), ShapeVAE latent (`latents/`), and UDF/surface (`mesh2sdf/`) preparation programs.
- `room_editor/`: standalone GUI for curating ScanNet++ test rooms.
- `setup/`: offline baseline dependency bundling and installation.
- `training/`: training launcher helpers (`run_cubemap_518_ablation.sh`, `gpu_keepalive.py`, `train_bounds_head.py`).
- `visualization/`: viewpoint picker (`pick_mesh_view.py`), Blender Cycles renderer (`render_saved_mesh_view.py`), cutaway helper (`mesh_cutaway.py`), and mesh coloring (`color_panorama_prediction.py`).

Root-level shell launchers: `setup.sh`, `podman.sh`, `train.sh`, `bulk_mount_mount_zip.sh`, and `mount_datasets.sh`.
Reusable Python modules live under `nova3r/` or `training/`.

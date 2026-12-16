#!/usr/bin/env python3
"""Generate scene-level surface and UDF samples for rendered SAGE-10K meshes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import sys
import zipfile

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_WORKER_THREADS = 1
_WORKER_ZIP = None


def _init_worker(threads_per_worker: int, zip_path=None) -> None:
    global _WORKER_THREADS, _WORKER_ZIP
    _WORKER_THREADS = max(1, int(threads_per_worker))
    os.environ["OMP_NUM_THREADS"] = str(_WORKER_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if zip_path is not None:
        _WORKER_ZIP = zipfile.ZipFile(zip_path, "r")


def _process_scene_worker(
    mesh_source: str,
    output_prefix: str,
    overwrite: bool,
    color_max_distance: float,
    sample_num: int,
    omit_sharp_surface: bool,
    omit_color: bool,
    batch_size,
    backend: str,
) -> tuple[str, str]:
    outputs = (
        Path(f"{output_prefix}_surface.npz"),
        Path(f"{output_prefix}_udf.npz"),
    )
    if not overwrite and all(path.is_file() for path in outputs):
        return "skipped", ""

    from scripts.preprocessing.mesh2sdf.udf_sample import process_mesh_file

    try:
        if _WORKER_ZIP is not None:
            input_obj = _WORKER_ZIP.read(mesh_source)
            file_type = Path(mesh_source).suffix.lstrip(".") or "glb"
        else:
            input_obj = mesh_source
            file_type = None
        process_mesh_file(
            input_obj,
            output_prefix,
            color_max_distance=color_max_distance,
            sample_num=sample_num,
            omit_sharp_surface=omit_sharp_surface,
            omit_color=omit_color,
            batch_size=batch_size,
            backend=backend,
            nthreads=_WORKER_THREADS,
            file_type=file_type,
            verbose=False,
        )
        del input_obj
        gc.collect()
        return "processed", ""
    except Exception as error:
        return "failed", f"[Error] {mesh_source}: {error}"


def load_scene_ids(json_paths):
    scene_ids = []
    for json_path in json_paths:
        items = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"{json_path} must contain a JSON list")
        for item in items:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Invalid entry in {json_path}: {item!r}")
            scene_ids.append(item.strip().split()[0])
    return list(dict.fromkeys(scene_ids))


def main(args):
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    is_zip = data_root.is_file() and data_root.suffix.lower() == ".zip"

    if is_zip:
        with zipfile.ZipFile(data_root, "r") as zf:
            zip_infos = {
                Path(info.filename).parent.name: info
                for info in zf.infolist()
                if info.filename.endswith("/scene.glb")
            }
        if args.scene_list:
            scene_ids = load_scene_ids(args.scene_list)
            selected_infos = []
            missing = []
            for scene_id in scene_ids:
                info = zip_infos.get(scene_id)
                if info is not None:
                    selected_infos.append((scene_id, info))
                else:
                    missing.append(scene_id)
            selected_infos.sort(key=lambda item: item[1].header_offset)
            jobs = [
                (info.filename, output_root / scene_id / "scene")
                for scene_id, info in selected_infos
            ]
            print(
                f"Loaded {len(scene_ids)} unique scene IDs from {len(args.scene_list)} list(s); "
                f"found {len(jobs)} scene.glb entries in {data_root.name} ({len(missing)} missing)."
            )
            if missing:
                for sid in missing[:10]:
                    print(f"  missing: {sid}")
        else:
            selected_infos = sorted(zip_infos.items(), key=lambda item: item[1].header_offset)
            jobs = [
                (info.filename, output_root / sid / "scene")
                for sid, info in selected_infos
            ]
    else:
        if args.scene_list:
            scene_ids = load_scene_ids(args.scene_list)
            meshes = []
            missing = []
            for scene_id in scene_ids:
                mesh_path = data_root / scene_id / "scene.glb"
                if mesh_path.is_file():
                    meshes.append(mesh_path)
                else:
                    missing.append(scene_id)
            print(
                f"Loaded {len(scene_ids)} unique scene IDs from {len(args.scene_list)} list(s); "
                f"found {len(meshes)} scene.glb files ({len(missing)} missing)."
            )
            if missing:
                for sid in missing[:10]:
                    print(f"  missing: {sid}")
        else:
            meshes = sorted(data_root.glob("*/scene.glb"))
        jobs = [(str(mesh), output_root / mesh.parent.name / "scene") for mesh in meshes]

    if args.limit is not None:
        jobs = jobs[: args.limit]
    if not jobs:
        raise ValueError(f"No <scene>/scene.glb meshes found under {data_root}")

    if args.dry_run:
        for mesh, prefix in jobs:
            print(f"{mesh} -> {prefix}_{{surface,udf}}.npz")
        return

    counts = {"processed": 0, "skipped": 0, "failed": 0}
    if not args.overwrite:
        pending_jobs = []
        for mesh, prefix in jobs:
            if (
                Path(f"{prefix}_surface.npz").is_file()
                and Path(f"{prefix}_udf.npz").is_file()
            ):
                counts["skipped"] += 1
            else:
                pending_jobs.append((mesh, prefix))
        if counts["skipped"]:
            print(
                f"Pre-skipped {counts['skipped']} already-completed scene(s); "
                f"{len(pending_jobs)} remaining."
            )
        jobs = pending_jobs
        if not jobs:
            print(f"Complete: 0 processed, {counts['skipped']} skipped, 0 failed.")
            return

    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads_per_worker = max(1, cpu_count // max(args.workers, 1))
    source_desc = f"zip={data_root}" if is_zip else f"dir={data_root}"
    print(
        f"Processing {len(jobs)} SAGE-10K scenes with {args.workers} worker(s) "
        f"({threads_per_worker} thread(s)/worker, backend={args.backend}, {source_desc})..."
    )

    chunk_size = args.chunk_size or len(jobs)
    progress = tqdm(
        total=len(jobs),
        desc="Processing SAGE-10K scenes",
        unit="scene",
    )
    try:
        for chunk_start in range(0, len(jobs), chunk_size):
            chunk = jobs[chunk_start : chunk_start + chunk_size]
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(threads_per_worker, str(data_root) if is_zip else None),
            ) as executor:
                futures = {
                    executor.submit(
                        _process_scene_worker,
                        mesh,
                        str(prefix),
                        args.overwrite,
                        args.color_max_distance,
                        args.sample_num,
                        not args.include_sharp_surface,
                        args.omit_color,
                        args.batch_size,
                        args.backend,
                    ): mesh
                    for mesh, prefix in chunk
                }
                for future in as_completed(futures):
                    mesh = futures[future]
                    try:
                        status, err_msg = future.result()
                        counts[status] += 1
                        if err_msg:
                            tqdm.write(err_msg)
                    except Exception as error:
                        counts["failed"] += 1
                        tqdm.write(f"[Fatal] {mesh}: {error}")
                    progress.update(1)
                    progress.set_postfix(
                        processed=counts["processed"],
                        skipped=counts["skipped"],
                        failed=counts["failed"],
                    )
    finally:
        progress.close()

    print(
        f"Complete: {counts['processed']} processed, {counts['skipped']} skipped, "
        f"{counts['failed']} failed."
    )
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run UDF sampling on SAGE-10K scene.glb files."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root containing <scene>/scene.glb files.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--scene-list",
        type=Path,
        nargs="+",
        default=None,
        help="Optional JSON list(s) of '<scene_id> <frame>' or '<scene_id>' entries to filter scenes.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Recreate the worker pool every N scenes to bound native memory growth cleanly.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Maximum UDF distance queries per batch.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--color-max-distance",
        type=float,
        default=0.05,
        help="Near-surface RGB band as a fraction of each mesh's sampling scale.",
    )
    parser.add_argument(
        "--sample-num",
        type=int,
        default=524288,
        help="Random-surface and sharp-surface samples per scene.",
    )
    parser.add_argument(
        "--include-sharp-surface",
        action="store_true",
        help="Also save sharp-edge surface points for models that use them.",
    )
    parser.add_argument(
        "--omit-color",
        action="store_true",
        help="Omit all RGB arrays from generated NPZ files.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "open3d", "igl"),
        default="auto",
        help="Closest-point distance backend (default: auto).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parsed = parser.parse_args()
    if parsed.workers < 1:
        parser.error("--workers must be at least 1")
    if parsed.batch_size is not None and parsed.batch_size < 1:
        parser.error("--batch-size must be positive")
    if parsed.limit is not None and parsed.limit < 1:
        parser.error("--limit must be at least 1")
    if parsed.color_max_distance < 0:
        parser.error("--color-max-distance must be non-negative")
    if parsed.sample_num < 1:
        parser.error("--sample-num must be positive")
    main(parsed)

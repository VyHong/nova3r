import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nova3r.utils.three_d_front import parse_room_id

WATERTIGHT_PROCESSING_SCRIPT = Path(__file__).with_name("watertight_and_sample.py").resolve()
UDF_PROCESSING_SCRIPT = Path(__file__).with_name("udf_sample.py").resolve()


_WORKER_THREADS = 1


def _init_udf_worker(threads_per_worker: int) -> None:
    global _WORKER_THREADS
    _WORKER_THREADS = max(1, int(threads_per_worker))
    os.environ["OMP_NUM_THREADS"] = str(_WORKER_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _run_udf_in_worker(
    mesh_path: str,
    output_prefix: str,
    overwrite: bool,
    omit_color: bool,
    omit_sharp_surface: bool,
    color_max_distance: float,
    sample_num: int,
    batch_size,
    backend: str,
) -> tuple[str, str]:
    expected_surface = Path(f"{output_prefix}_surface.npz")
    expected_distance = Path(f"{output_prefix}_udf.npz")
    if not overwrite and expected_surface.is_file() and expected_distance.is_file():
        return "skipped", ""

    from scripts.preprocessing.mesh2sdf.udf_sample import process_mesh_file

    try:
        process_mesh_file(
            mesh_path,
            output_prefix,
            color_max_distance=color_max_distance,
            sample_num=sample_num,
            omit_sharp_surface=omit_sharp_surface,
            omit_color=omit_color,
            coordinate_frame="gltf_y_up",
            batch_size=batch_size,
            backend=backend,
            nthreads=_WORKER_THREADS,
            verbose=False,
        )
        return "processed", ""
    except Exception as error:
        return "failed", f"[Error] {mesh_path}: {error}"


def output_prefix_for(room_id, output_root):
    """Keep the canonical ``scene/room_full`` UDF layout."""
    room_path = Path(room_id)
    return output_root / room_path.parent / f"{room_path.name}_full"


def discover_all_meshes(data_root):
    meshes = []
    seen_rooms = set()
    for mesh_path in sorted(data_root.glob("*/*/room.glb")):
        room_id = f"{mesh_path.parents[1].name}/{mesh_path.parent.name}"
        seen_rooms.add(room_id)
        meshes.append((room_id, mesh_path))
    for mesh_path in sorted(data_root.glob("*/*_full.glb")):
        room_name = mesh_path.name[: -len("_full.glb")]
        room_id = f"{mesh_path.parent.name}/{room_name}"
        if room_id not in seen_rooms:
            seen_rooms.add(room_id)
            meshes.append((room_id, mesh_path))
    return meshes


def load_room_ids(json_paths):
    room_ids = []

    for json_path in json_paths:
        json_path = Path(json_path)
        with open(json_path, "r") as f:
            ids = json.load(f)

        if not isinstance(ids, list):
            raise ValueError(f"{json_path} must contain a JSON list of room ids")

        for value in ids:
            try:
                if isinstance(value, dict):
                    scene = Path(value["scene"]).stem
                    room_ids.append(parse_room_id(f"{scene}/{value['room']}"))
                else:
                    room_ids.append(parse_room_id(value))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid entry in {json_path}: {error}") from error
            except KeyError as error:
                raise ValueError(
                    f"Invalid manifest entry in {json_path}: missing {error.args[0]!r}"
                ) from error

    # remove duplicates while preserving order
    return list(dict.fromkeys(room_ids))


def find_selected_meshes(data_root, room_ids):
    meshes = []
    missing_rooms = []
    missing_meshes = []

    for room_id in room_ids:
        room_dir = data_root / room_id

        if not room_dir.is_dir():
            missing_rooms.append(room_id)
            continue

        # New renderer layout: scene_id/RoomName-1234/room.glb.
        # Retain compatibility with the old sibling *_full.glb layout.
        candidates = (
            room_dir / "room.glb",
            room_dir.parent / f"{room_dir.name}_full.glb",
        )
        mesh_path = next((path for path in candidates if path.is_file()), None)
        if mesh_path is None:
            missing_meshes.append(room_id)
            continue

        meshes.append((room_id, mesh_path))

    meshes = list(dict.fromkeys(meshes))
    return meshes, missing_rooms, missing_meshes


def process_mesh(mesh_path, output_prefix, overwrite, udf_only, omit_color):
    expected_surface = Path(f"{output_prefix}_surface.npz")
    expected_distance = Path(f"{output_prefix}_{'udf' if udf_only else 'sdf'}.npz")

    if not overwrite and expected_surface.exists() and expected_distance.exists():
        return "skipped"

    processing_script = UDF_PROCESSING_SCRIPT if udf_only else WATERTIGHT_PROCESSING_SCRIPT
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(processing_script),
        "--input_obj",
        str(mesh_path),
        "--output_prefix",
        str(output_prefix),
    ]
    if udf_only and omit_color:
        command.append("--omit_color")
    if udf_only:
        command.extend(("--coordinate_frame", "gltf_y_up"))

    try:
        with tempfile.TemporaryDirectory(prefix=f".{output_prefix.name}_", dir=output_prefix.parent) as work_dir:
            subprocess.run(command, check=True, cwd=work_dir)
        return "processed"

    except subprocess.CalledProcessError as error:
        tqdm.write(f"[Error] {mesh_path} exited with code {error.returncode}")
        return "failed"

    except Exception as error:
        tqdm.write(f"[Error] {mesh_path}: {error}")
        return "failed"


def main(
    data_root,
    output_root,
    workers,
    overwrite,
    dry_run,
    limit,
    room_id_json,
    udf_only,
    omit_color,
    omit_sharp_surface=False,
    color_max_distance=0.05,
    sample_num=524288,
    batch_size=None,
    backend="auto",
):
    data_root = data_root.resolve()
    output_root = output_root.resolve()

    if not data_root.is_dir():
        raise ValueError(f"Data root directory does not exist: {data_root}")
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")

    missing_rooms = []
    missing_meshes = []
    if room_id_json:
        room_ids = load_room_ids(room_id_json)

        print(f"Loaded {len(room_ids)} room ids from:")
        for path in room_id_json:
            print(f"  {path}")

        print(f"Searching selected rooms under {data_root}...")
        meshes, missing_rooms, missing_meshes = find_selected_meshes(data_root, room_ids)
    else:
        print(f"Discovering all room GLB meshes under {data_root}...")
        meshes = discover_all_meshes(data_root)

    if limit is not None:
        meshes = meshes[:limit]

    print(f"Found {len(meshes)} selected room GLB meshes.")

    if missing_rooms:
        print(f"Warning: {len(missing_rooms)} room directories were missing.")
        for room_id in missing_rooms[:10]:
            print(f"  missing dir: {room_id}")
        if len(missing_rooms) > 10:
            print("  ...")

    if missing_meshes:
        print(f"Warning: {len(missing_meshes)} room directories had no *_full.glb.")
        for room_id in missing_meshes[:10]:
            print(f"  no room.glb or *_full.glb: {room_id}")
        if len(missing_meshes) > 10:
            print("  ...")

    if not meshes:
        return

    jobs = [
        (mesh_path, output_prefix_for(room_id, output_root))
        for room_id, mesh_path in meshes
    ]

    if dry_run:
        for mesh_path, output_prefix in jobs:
            output_suffixes = "surface,udf" if udf_only else "surface,sdf"
            print(f"{mesh_path} -> {output_prefix}_{{{output_suffixes}}}.npz")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    counts = {"processed": 0, "skipped": 0, "failed": 0}

    if udf_only:
        cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        threads_per_worker = max(1, cpu_count // max(workers, 1))
        print(
            f"Processing {len(jobs)} 3D-FRONT rooms with {workers} worker(s) "
            f"({threads_per_worker} thread(s)/worker, backend={backend})..."
        )
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_udf_worker,
            initargs=(threads_per_worker,),
        ) as executor:
            futures = {
                executor.submit(
                    _run_udf_in_worker,
                    str(mesh_path),
                    str(output_prefix),
                    overwrite,
                    omit_color,
                    omit_sharp_surface,
                    color_max_distance,
                    sample_num,
                    batch_size,
                    backend,
                ): mesh_path
                for mesh_path, output_prefix in jobs
            }

            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Processing 3D-FRONT rooms",
                unit="mesh",
            )

            for future in progress:
                mesh_path = futures[future]
                try:
                    status, err_msg = future.result()
                    counts[status] += 1
                    if err_msg:
                        tqdm.write(err_msg)
                except Exception as error:
                    counts["failed"] += 1
                    tqdm.write(f"[Fatal] {mesh_path}: {error}")

                progress.set_postfix(
                    processed=counts["processed"],
                    skipped=counts["skipped"],
                    failed=counts["failed"],
                )
    else:
        print(f"Processing with {workers} concurrent worker(s)...")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_mesh, mesh_path, output_prefix, overwrite, udf_only, omit_color
                ): mesh_path
                for mesh_path, output_prefix in jobs
            }

            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Processing selected 3D-FRONT rooms",
                unit="mesh",
            )

            for future in progress:
                mesh_path = futures[future]
                try:
                    counts[future.result()] += 1
                except Exception as error:
                    counts["failed"] += 1
                    tqdm.write(f"[Fatal] {mesh_path}: {error}")

                progress.set_postfix(
                    processed=counts["processed"],
                    skipped=counts["skipped"],
                    failed=counts["failed"],
                )

    print("Complete: " f"{counts['processed']} processed, " f"{counts['skipped']} skipped, " f"{counts['failed']} failed.")

    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SDF or UDF sampling on selected 3D-FRONT room meshes.")
    parser.add_argument(
        "--data_root",
        type=Path,
        required=True,
        help=("Room-render root containing scene/room/room.glb, e.g. "
              "artifacts/3dfront_2100. The legacy scene/room_full.glb layout "
              "is also accepted."),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        required=True,
        help="Writable output directory. The input directory structure is preserved.",
    )
    parser.add_argument(
        "--room_id_json",
        type=Path,
        nargs="+",
        default=None,
        help=("Optional JSON lists containing scene/room ids, 'scene/room frame' samples, "
              "scene/room/room_panorama_N.png paths, or renderer manifest "
              "objects with 'scene' and 'room' fields. Omit to process all rooms under --data_root."),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent workers. Default: 1.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess meshes whose surface and SDF NPZ files already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected inputs and outputs without processing.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N selected meshes, useful for a small test run.",
    )
    parser.add_argument(
        "--udf-only",
        action="store_true",
        help="Sample unsigned distance data with udf_sample.py instead of running watertight_and_sample.py.",
    )
    parser.add_argument(
        "--omit-color",
        action="store_true",
        help="With --udf-only, omit all RGB arrays from generated NPZ files.",
    )
    parser.add_argument(
        "--omit-sharp-surface",
        action="store_true",
        help="With --udf-only, omit sharp_surface and sharp_surface_rgb from the surface NPZ.",
    )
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
        help="Number of random-surface and sharp-surface samples per room.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Maximum UDF distance queries per batch.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "open3d", "igl"),
        default="auto",
        help="Closest-point distance backend (default: auto).",
    )

    args = parser.parse_args()

    main(
        data_root=args.data_root,
        output_root=args.output_root,
        workers=args.workers,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        limit=args.limit,
        room_id_json=args.room_id_json,
        udf_only=args.udf_only,
        omit_color=args.omit_color,
        omit_sharp_surface=args.omit_sharp_surface,
        color_max_distance=args.color_max_distance,
        sample_num=args.sample_num,
        batch_size=args.batch_size,
        backend=args.backend,
    )

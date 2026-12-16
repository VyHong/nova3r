import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate import generate_cubemap, get_polyhedron_vertices

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
_WORKER_ZIP = None


def _init_worker(source_zip_str=None):
    global _WORKER_ZIP
    cv2.setNumThreads(1)
    if source_zip_str:
        _WORKER_ZIP = zipfile.ZipFile(source_zip_str, "r")


def find_matching_mask(mask_dir, pano_entry):
    if not mask_dir.is_dir():
        return None
    matches = sorted(path for path in mask_dir.glob(f"{pano_entry.stem}.*") if path.is_file())
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple anonymization masks match {pano_entry.name}: {matches}")
    return matches[0]


def find_matching_depth(panocam_dir, images_dir_name, pano_entry, depth_dir_name):
    if depth_dir_name:
        candidate_names = [depth_dir_name]
    elif images_dir_name == "resized_images":
        candidate_names = ["resized_depth", "resized_depths", "depth", "depths"]
    else:
        candidate_names = ["depth", "depths"]

    matches = []
    for directory_name in candidate_names:
        directory = panocam_dir / directory_name
        if not directory.is_dir():
            continue
        matches.extend(
            path
            for path in directory.glob(f"{pano_entry.stem}.*")
            if path.is_file()
        )
    matches = sorted(set(matches))
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple depth maps match {pano_entry.name}: {matches}")
    return matches[0]


def _output_is_complete(
    image_out_dir,
    mask_out_dir,
    depth_out_dir,
    *,
    num_faces,
    depth_only,
    has_depth,
):
    if not depth_only:
        if not (image_out_dir / "camera_data.json").is_file():
            return False
        if not all((image_out_dir / f"{i:04d}.jpg").is_file() for i in range(num_faces)):
            return False
        if not all((mask_out_dir / f"{i:04d}.png").is_file() for i in range(num_faces)):
            return False
    if has_depth:
        if depth_only and not (depth_out_dir / "camera_data.json").is_file():
            return False
        if not all((depth_out_dir / f"{i:04d}.png").is_file() for i in range(num_faces)):
            return False
    return True


def _process_job(job):
    (
        mode,
        scene_name,
        panocam_name,
        images_dir_name,
        mask_dir_name,
        depth_dir_actual,
        frame_stem,
        image_src,
        mask_src,
        depth_src,
        output_root_str,
        depth_only,
        shape,
        fov,
        res,
        overwrite,
        num_faces,
    ) = job

    output_root = Path(output_root_str)
    suffix = f"{shape}_{int(fov)}"

    image_out_base = output_root / scene_name / panocam_name / images_dir_name / frame_stem
    mask_out_base = output_root / scene_name / panocam_name / mask_dir_name / frame_stem
    depth_out_base = (
        output_root / scene_name / panocam_name / depth_dir_actual / frame_stem
        if depth_src is not None
        else None
    )

    image_out_dir = Path(f"{image_out_base}_{suffix}")
    mask_out_dir = Path(f"{mask_out_base}_{suffix}")
    depth_out_dir = Path(f"{depth_out_base}_{suffix}") if depth_out_base is not None else None

    if not overwrite and _output_is_complete(
        image_out_dir,
        mask_out_dir,
        depth_out_dir,
        num_faces=num_faces,
        depth_only=depth_only,
        has_depth=depth_src is not None,
    ):
        return "skipped"

    if mode == "zip":
        image_bytes = None if depth_only else _WORKER_ZIP.read(image_src)
        mask_bytes = None if depth_only else _WORKER_ZIP.read(mask_src)
        depth_bytes = _WORKER_ZIP.read(depth_src) if depth_src is not None else None
        generate_cubemap(
            image=None if depth_only else image_src,
            depth=depth_src,
            anon_mask=None if depth_only else mask_src,
            image_bytes=image_bytes,
            depth_bytes=depth_bytes,
            anon_mask_bytes=mask_bytes,
            image_out=None if depth_only else str(image_out_base),
            depth_out=str(depth_out_base) if depth_out_base is not None else None,
            anon_mask_out=None if depth_only else str(mask_out_base),
            shape=shape,
            fov=fov,
            res=res,
            quiet=True,
        )
    else:
        generate_cubemap(
            image=None if depth_only else image_src,
            depth=depth_src,
            anon_mask=None if depth_only else mask_src,
            image_out=None if depth_only else str(image_out_base),
            depth_out=str(depth_out_base) if depth_out_base is not None else None,
            anon_mask_out=None if depth_only else str(mask_out_base),
            shape=shape,
            fov=fov,
            res=res,
            quiet=True,
        )
    return "processed"


def _discover_jobs_from_zip(source_zip, output_root, args, num_faces):
    with zipfile.ZipFile(source_zip, "r") as zf:
        names = zf.namelist()

    # Map (scene, panocam, subdir, stem) -> zip member name.
    # Handles optional leading root folder (e.g. "data/<scene>/panocam/images/0.jpg").
    index = {}
    image_entries = []
    for name in names:
        if name.endswith("/"):
            continue
        parts = name.split("/")
        if len(parts) < 4:
            continue
        # Locate "panocam*" segment
        pano_idx = None
        for idx, part in enumerate(parts):
            if part.startswith("panocam") and idx >= 1 and idx + 2 == len(parts) - 1:
                pano_idx = idx
                break
        if pano_idx is None:
            continue
        scene = parts[pano_idx - 1]
        panocam_name = parts[pano_idx]
        subdir = parts[pano_idx + 1]
        filename = parts[pano_idx + 2]
        stem, ext = os.path.splitext(filename)
        if not stem:
            continue
        key = (scene, panocam_name, subdir, stem)
        index.setdefault(key, []).append(name)
        if subdir.startswith("images") and ext.lower() in IMAGE_SUFFIXES:
            image_entries.append((scene, panocam_name, subdir, stem, name))

    def _lookup_one(scene, panocam_name, subdir, stem, label):
        matches = sorted(index.get((scene, panocam_name, subdir, stem), ()))
        if not matches:
            return None
        if len(matches) > 1:
            raise ValueError(f"Multiple {label} entries match {scene}/{stem}: {matches}")
        return matches[0]

    def _lookup_depth(scene, panocam_name, images_dir_name, stem):
        if args.no_depth:
            return None, None
        if args.depth_dir_name:
            candidates = [args.depth_dir_name]
        elif images_dir_name == "resized_images":
            candidates = ["resized_depth", "resized_depths", "depth", "depths"]
        else:
            candidates = ["depth", "depths"]
        found = []
        for cand in candidates:
            for m in index.get((scene, panocam_name, cand, stem), ()):
                found.append((cand, m))
        if not found:
            return None, None
        if len(found) > 1:
            raise ValueError(f"Multiple depth entries match {scene}/{stem}: {found}")
        return found[0]

    jobs = []
    if args.sample_list is not None:
        entries = json.loads(args.sample_list.read_text())
        for entry in entries:
            scene_name, frame_text = entry.split()
            frame_stem = str(int(frame_text))
            img_matches = [
                m
                for m in index.get((scene_name, "panocam", "images", frame_stem), ())
                if os.path.splitext(m)[1].lower() in IMAGE_SUFFIXES
            ]
            if not img_matches:
                raise FileNotFoundError(
                    f"Manifest panorama missing for {entry!r} in {source_zip}"
                )
            if len(img_matches) > 1:
                raise ValueError(f"Multiple panoramas match {entry!r}: {img_matches}")
            img_member = img_matches[0]
            mask_member = (
                None
                if args.depth_only
                else _lookup_one(scene_name, "panocam", "anon_mask", frame_stem, "anon_mask")
            )
            if not args.depth_only and mask_member is None:
                raise FileNotFoundError(f"No mask found for {entry!r} in {source_zip}")
            depth_dir_actual, depth_member = _lookup_depth(
                scene_name, "panocam", "images", frame_stem
            )
            if args.require_depth and depth_member is None:
                raise FileNotFoundError(f"No depth map found for {entry!r} in {source_zip}")
            jobs.append(
                (
                    "zip",
                    scene_name,
                    "panocam",
                    "images",
                    "anon_mask",
                    depth_dir_actual,
                    frame_stem,
                    img_member,
                    mask_member,
                    depth_member,
                    str(output_root),
                    args.depth_only,
                    args.shape,
                    float(args.fov),
                    int(args.res),
                    args.overwrite,
                    num_faces,
                )
            )
    else:
        for scene_name, panocam_name, images_dir_name, frame_stem, img_member in sorted(
            image_entries
        ):
            mask_dir_name = (
                "resized_anon_mask" if images_dir_name == "resized_images" else "anon_mask"
            )
            mask_member = (
                None
                if args.depth_only
                else _lookup_one(scene_name, panocam_name, mask_dir_name, frame_stem, "anon_mask")
            )
            if not args.depth_only and mask_member is None:
                raise FileNotFoundError(f"No mask found for {img_member} in {source_zip}")
            depth_dir_actual, depth_member = _lookup_depth(
                scene_name, panocam_name, images_dir_name, frame_stem
            )
            if args.require_depth and depth_member is None:
                raise FileNotFoundError(f"No depth map found for {img_member} in {source_zip}")
            jobs.append(
                (
                    "zip",
                    scene_name,
                    panocam_name,
                    images_dir_name,
                    mask_dir_name,
                    depth_dir_actual,
                    frame_stem,
                    img_member,
                    mask_member,
                    depth_member,
                    str(output_root),
                    args.depth_only,
                    args.shape,
                    float(args.fov),
                    int(args.res),
                    args.overwrite,
                    num_faces,
                )
            )
    if args.limit is not None:
        jobs = jobs[: args.limit]
    return jobs


def discover_jobs(data_root, output_root, args, num_faces):
    if args.source_zip is not None:
        return _discover_jobs_from_zip(args.source_zip, output_root, args, num_faces)

    jobs = []

    def _build_fs_job(scene_name, panocam_dir, images_dir_name, pano_entry):
        mask_dir_name = (
            "resized_anon_mask" if images_dir_name == "resized_images" else "anon_mask"
        )
        mask_path = (
            None if args.depth_only else find_matching_mask(panocam_dir / mask_dir_name, pano_entry)
        )
        depth_path = (
            None
            if args.no_depth
            else find_matching_depth(panocam_dir, images_dir_name, pano_entry, args.depth_dir_name)
        )
        if args.require_depth and depth_path is None:
            raise FileNotFoundError(f"No depth map found for {pano_entry}")
        if not args.depth_only and mask_path is None:
            raise FileNotFoundError(
                f"No mask found for {pano_entry} in {panocam_dir / mask_dir_name}"
            )
        return (
            "fs",
            scene_name,
            panocam_dir.name,
            images_dir_name,
            mask_dir_name,
            depth_path.parent.name if depth_path is not None else None,
            pano_entry.stem,
            str(pano_entry),
            str(mask_path) if mask_path is not None else None,
            str(depth_path) if depth_path is not None else None,
            str(output_root),
            args.depth_only,
            args.shape,
            float(args.fov),
            int(args.res),
            args.overwrite,
            num_faces,
        )

    if args.sample_list is not None:
        entries = json.loads(args.sample_list.read_text())
        for entry in entries:
            scene_name, frame_text = entry.split()
            frame_stem = str(int(frame_text))
            panocam_dir = data_root / scene_name / "panocam"
            images_dir = panocam_dir / "images"
            matches = (
                sorted(
                    p
                    for p in images_dir.glob(f"{frame_stem}.*")
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                )
                if images_dir.is_dir()
                else []
            )
            if not matches:
                raise FileNotFoundError(
                    f"Manifest panorama missing for {entry!r} under {images_dir}"
                )
            if len(matches) > 1:
                raise ValueError(f"Multiple panoramas match {entry!r}: {matches}")
            jobs.append(_build_fs_job(scene_name, panocam_dir, "images", matches[0]))
    else:
        for scene in sorted(data_root.glob("*")):
            if not scene.is_dir():
                continue
            scene_name = scene.name
            for panocam_dir in sorted(scene.glob("panocam*")):
                if not panocam_dir.is_dir():
                    continue
                for images_dir in sorted(panocam_dir.glob("images*")):
                    if not images_dir.is_dir():
                        continue
                    for pano_entry in sorted(images_dir.glob("*")):
                        if pano_entry.is_file() and pano_entry.suffix.lower() in IMAGE_SUFFIXES:
                            jobs.append(
                                _build_fs_job(scene_name, panocam_dir, images_dir.name, pano_entry)
                            )
    if args.limit is not None:
        jobs = jobs[: args.limit]
    return jobs


def main(data_root, output_root, workers, args):
    if args.source_zip is not None:
        if not args.source_zip.is_file():
            raise ValueError(f"Source ZIP does not exist: {args.source_zip}")
    elif not data_root.is_dir():
        raise ValueError(f"Data root does not exist: {data_root}")
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    num_faces = len(get_polyhedron_vertices(args.shape))
    print(f"Source: {args.source_zip if args.source_zip else data_root}", flush=True)
    print(f"Output root: {output_root}", flush=True)

    jobs = discover_jobs(data_root, output_root, args, num_faces)
    total = len(jobs)
    print(
        f"Discovered {total} panoramas (workers={workers}, shape={args.shape}, "
        f"fov={args.fov}, res={args.res}, no_depth={args.no_depth}).",
        flush=True,
    )
    if not jobs:
        return

    processed = 0
    skipped = 0
    failed = 0
    done = 0
    start_time = time.monotonic()
    last_report = start_time

    max_in_flight = max(workers * 4, 16)
    job_iter = iter(jobs)
    in_flight = {}
    init_args = (str(args.source_zip),) if args.source_zip is not None else (None,)

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=init_args
    ) as executor:
        while len(in_flight) < max_in_flight:
            try:
                job = next(job_iter)
            except StopIteration:
                break
            in_flight[executor.submit(_process_job, job)] = job

        while in_flight:
            completed_set, _ = concurrent.futures.wait(
                in_flight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in completed_set:
                job = in_flight.pop(future)
                done += 1
                try:
                    status = future.result()
                    if status == "skipped":
                        skipped += 1
                    else:
                        processed += 1
                except Exception as error:
                    failed += 1
                    print(f"Failed {job[1]}/{job[6]}: {error}", file=sys.stderr, flush=True)

                try:
                    next_job = next(job_iter)
                    in_flight[executor.submit(_process_job, next_job)] = next_job
                except StopIteration:
                    pass

            now = time.monotonic()
            if done == total or now - last_report >= 10.0:
                elapsed = max(now - start_time, 1e-6)
                rate = done / elapsed
                eta = (total - done) / rate if rate > 0 else 0.0
                print(
                    f"[{done}/{total}] processed={processed} skipped={skipped} "
                    f"failed={failed} rate={rate:.1f}/s eta={eta:.0f}s",
                    flush=True,
                )
                last_report = now

    print(
        f"All processes completed ({processed} processed, {skipped} skipped, {failed} failed).",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate ScanNet++ RGB, depth, and anonymization-mask cubemaps."
    )
    parser.add_argument("--data_root", type=Path, default=Path("/tmp/scannetpp_data/data"))
    parser.add_argument(
        "--source-zip",
        type=Path,
        help="Read directly from scannetpp_panorama.zip in parallel across workers (faster than mount-zip).",
    )
    parser.add_argument("--output_root", type=Path, default=Path("/tmp/scannetpp_data/cubemap_data"))
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument(
        "--sample-list",
        type=Path,
        help="Optional JSON manifest of '<scene> <frame>' entries to process.",
    )
    parser.add_argument(
        "--depth-dir-name",
        help="Sibling depth panorama directory (default: auto-detect depth/depths variants)",
    )
    parser.add_argument("--require-depth", action="store_true")
    parser.add_argument("--depth-only", action="store_true")
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Skip depth cubemap generation even if a sibling depth directory exists.",
    )
    parser.add_argument("--shape", default="cube")
    parser.add_argument("--fov", type=float, default=95.0)
    parser.add_argument("--res", type=int, default=518)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, help="Process at most this many panoramas.")
    args = parser.parse_args()
    if args.depth_only and args.no_depth:
        parser.error("--depth-only and --no-depth cannot be used together")
    if args.require_depth and args.no_depth:
        parser.error("--require-depth and --no-depth cannot be used together")
    if args.depth_only:
        args.require_depth = True
    main(args.data_root, args.output_root, args.workers, args)

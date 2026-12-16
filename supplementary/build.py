"""Build the offline CVPR supplement. Requires NumPy and Pillow."""

import argparse
import base64
import gzip
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACTS = ROOT / "artifacts"
LIVING = ARTIFACTS / "comparison_slide/3dfront_7743dd76-d1bd-4d7f-b5c5-47e5de858396_LivingRoom-5549_00003_4"
SAGE = ARTIFACTS / "comparison_slide/sage10k_20251225_045307_layout_b6e89346_00001_4"
BANNER = ARTIFACTS / "banner"
BANNER_SAGE = BANNER / "sage10k_20251215_203219_layout_f1f9577d_00008_4/manual_panorama_alignment"
KITCHEN = BANNER / "kitchen_generated_inference/padding20_fp32"
ARGUS = BANNER / "argus_1"
READING = BANNER / "03_reading_and_storage_v2"
DINING = BANNER / "3dfront_5c70ea0d-cb3a-43ca-ab0b-a2498fae8bd5_LivingDiningRoom-1711_00000_4"
ALIGNED_FILLED = "manual_panorama_alignment/mesh_panorama_aligned_taubin30_filled.ply"
FREEPIK = ARTIFACTS / "banner/freepik"
PANORAMAS = ARTIFACTS / "comparison_slide/panoramas_jpg300kb"
SCENES = [
    ("Library", READING / "panorama.png", READING / ALIGNED_FILLED),
    ("3D-FRONT living room", PANORAMAS / (LIVING.name + ".jpg"), LIVING / "test_mesh_taubin30_colored.ply"),
    ("SAGE-10K scene A", PANORAMAS / (SAGE.name + ".jpg"), SAGE / "test_mesh_taubin30_colored.ply"),
    ("SAGE-10K scene B", ROOT / "datasets/sage-10k/panos/20251215_203219_layout_f1f9577d/20251215_203219_layout_f1f9577d_panorama_008.png", BANNER_SAGE / "mesh_panorama_aligned_taubin30.ply"),
    ("Additional panorama", FREEPIK / "panorama.png", FREEPIK / "manual_panorama_alignment/mesh_panorama_aligned_taubin30_repaired.ply"),
    ("Apartment", ARGUS / "panorama.png", ARGUS / "manual_panorama_alignment/render_work/mesh_filled_smoothed.ply"),
    ("3D-FRONT living and dining room", ROOT / "datasets/3dfront/pano/5c70ea0d-cb3a-43ca-ab0b-a2498fae8bd5_LivingDiningRoom-1711_000.png", DINING / ALIGNED_FILLED),
    ("Kitchen", KITCHEN / "panorama.png", KITCHEN / ALIGNED_FILLED),
]
HERO_RENDER = READING / "manual_panorama_alignment/renders_smoothed_filled/view_002/ours.png"
PLY_TYPES = {"double": "<f8", "float": "<f4", "uchar": "u1"}


def read_mesh(path):
    with path.open("rb") as stream:
        assert stream.readline().strip() == b"ply"
        assert stream.readline().strip() == b"format binary_little_endian 1.0"
        fields = []
        counts = {}
        element = None
        for line in stream:
            parts = line.decode("ascii").split()
            if parts == ["end_header"]:
                break
            if parts[0] == "element":
                element = parts[1]
                counts[element] = int(parts[2])
            if parts[0] == "property" and element == "vertex":
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        vertices = np.fromfile(stream, dtype=fields, count=counts["vertex"])
        faces = np.fromfile(stream, dtype=[("count", "u1"), ("indices", "<u4", (3,))], count=counts["face"])
    assert len(faces) == counts["face"] and np.all(faces["count"] == 3)
    xyz = np.column_stack([vertices[axis] for axis in "xyz"]).astype(np.float32)
    rgb = np.column_stack([vertices[channel] for channel in ("red", "green", "blue")])
    return xyz, rgb, faces["indices"]


def camera_pose(path, low, high, size):
    pose = path.with_suffix(".json")
    metadata = json.loads(pose.read_text()) if pose.is_file() else {}
    if "camera_center" not in metadata:
        for directory in (path.parent, path.parent.parent):
            saved_pose = directory / "panorama_pose.json"
            if saved_pose.is_file():
                metadata = json.loads(saved_pose.read_text())
                break
    center = np.asarray(metadata.get("camera_center", [0, 0, 0]), dtype=float)
    x, y, z = np.deg2rad(metadata.get("rotation_xyz_degrees", [0, 0, 0]))
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rotation = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    ) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    # Columns of R are the panorama camera's right, up and back in mesh space.
    return {"center": ((center - (low + high) * 0.5) / size).tolist(),
            "axes": rotation.T.tolist()}


def compress_mesh(path, resolution):
    xyz, rgb, faces = read_mesh(path)
    low = xyz.min(axis=0)
    high = xyz.max(axis=0)
    size = max(high - low)
    assert np.isfinite(size) and size > 0
    xyz = (xyz - low) / size
    cells = np.floor(xyz * resolution).astype(np.int64)
    stride = resolution + 1
    keys = cells[:, 0] + stride * (cells[:, 1] + stride * cells[:, 2])
    _, vertex_map, counts = np.unique(keys, return_inverse=True, return_counts=True)
    centers = np.column_stack([np.bincount(vertex_map, weights=channel) / counts for channel in xyz.T])
    colors = np.column_stack([np.bincount(vertex_map, weights=channel) / counts for channel in rgb.T])
    indices = vertex_map[faces]
    a, b, c = indices.T
    indices = indices[(a != b) & (b != c) & (a != c)]
    _, first = np.unique(np.sort(indices, axis=1), axis=0, return_index=True)
    indices = indices[np.sort(first)]
    used, indices = np.unique(indices, return_inverse=True)
    indices = indices.reshape(-1)
    centers = centers[used] - (0.5 * (high - low) / size)
    positions = np.rint(centers * 65534).astype("<i2")
    colors = np.rint(colors[used]).astype("u1")
    # Delta-code the triangle stream for gzip. Indices are reconstructed by a prefix sum.
    deltas = np.diff(indices, prepend=0).astype("<i4")
    assert len(indices) > 0 and len(indices) % 3 == 0
    payload = struct.pack("<II", len(positions), len(indices)) + positions.tobytes() + colors.tobytes() + deltas.tobytes()
    compressed = gzip.compress(payload, compresslevel=6, mtime=0)
    print(f"{path.name}: {len(faces):,} → {len(indices) // 3:,} triangles, {len(compressed):,} bytes", flush=True)
    return {"payload": base64.b64encode(compressed).decode("ascii"),
            "camera": camera_pose(path, low, high, size)}


def panorama_data(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        # Pad non-2:1 panoramas with black to show the 2:1 ERP inference canvas.
        if image.width != image.height * 2:
            if image.width > image.height * 2:
                canvas_h = (image.width + 1) // 2
                canvas = Image.new("RGB", (image.width, canvas_h), (0, 0, 0))
                canvas.paste(image, (0, 0))
                image = canvas
            else:
                canvas_w = image.height * 2
                canvas = Image.new("RGB", (canvas_w, image.height), (0, 0, 0))
                canvas.paste(image, ((canvas_w - image.width) // 2, 0))
                image = canvas
        image.thumbnail((1600, 800))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_image(path, dimensions):
    with Image.open(path) as image:
        image = image.convert("RGBA")
        image.thumbnail(dimensions)
        buf = io.BytesIO()
        image.save(buf, format="WEBP", quality=88, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_page(data):
    html = (HERE / "template.html").read_text()
    html = html.replace("/*__VIEWER__*/", (HERE / "viewer.js").read_text())
    html = html.replace("/*__MESH_WORKER__*/", (HERE / "mesh-worker.js").read_text())
    for figure, extension, mime in (
        ("method", "webp", "image/webp"),
        ("comparison", "svg", "image/svg+xml"),
    ):
        image = base64.b64encode((HERE / f"{figure}.{extension}").read_bytes()).decode("ascii")
        html = html.replace(f"__{figure.upper()}_FIGURE__", f"data:{mime};base64," + image)
    html = html.replace("__RESULT_TABLES__", (HERE / "result-tables.html").read_text())
    hero_mesh = render_image(HERO_RENDER, (620, 340))
    html = html.replace("__HERO_MESH__", hero_mesh)
    turntable = base64.b64encode((HERE / "hero-turntable.webp").read_bytes()).decode("ascii")
    metadata = []
    meshes = []
    for index, scene in enumerate(data):
        scene_metadata = {key: value for key, value in scene.items() if key != "payload"}
        if scene["label"] == "Library":
            scene_metadata["roof_cut_height"] = 0.082
            scene_metadata["exterior_wall_height"] = 0.151
            scene_metadata["overview_pose"] = {"yaw": 0.016, "pitch": 0.64, "distance": 1.30}
        elif scene["label"] == "Kitchen":
            scene_metadata["roof_cut_height"] = 0.050
            scene_metadata["exterior_wall_height"] = 0.050
        metadata.append(scene_metadata)
        meshes.append(f'<script type="text/plain" id="mesh-data-{index}">{scene["payload"]}</script>')
    deferred = [
        f'<script type="text/plain" id="hero-data">{turntable}</script>',
        "<script>window.__heroReady?.();</script>",
    ] + meshes[1:]
    html = html.replace("__SCENE_DATA__", json.dumps(metadata, separators=(",", ":")))
    html = html.replace("__FIRST_MESH__", meshes[0])
    return html.replace("__DEFERRED_ASSETS__", "\n".join(deferred)).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=200, choices=range(32, 1025), metavar="32–1024")
    parser.add_argument("--max-mb", type=float, default=150, help="ZIP budget in decimal MB")
    args = parser.parse_args()
    data = [
        {"label": label, "panorama": panorama_data(pano), **compress_mesh(mesh, args.resolution)}
        for label, pano, mesh in SCENES
    ]
    html = render_page(data)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("index.html", html)
    if buf.tell() > args.max_mb * 1_000_000:
        parser.error(f"ZIP would be {buf.tell() / 1e6:.2f} MB. Lower --resolution to meet your budget.")
    (HERE / "index.html").write_bytes(html)
    (HERE / "cvpr-supplement.zip").write_bytes(buf.getvalue())
    print(f"HTML {len(html) / 1e6:.2f} MB · ZIP {buf.tell() / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()

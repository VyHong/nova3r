"""Released World Tracing scene model, isolated from other baseline imports."""
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np

from eval.baselines.adapters.single_image import SingleImageAdapter
from eval.baselines.common import erp_unit_rays, load_cameras, load_erp_input, load_scannetpp_valid_mask


def valid_layer_points(pointmap, pixel_mask):
    """Keep all six native XYZ layers, excluding input-invalid/nonfinite/zero XYZ."""
    pointmap = np.asarray(pointmap)
    pixel_mask = np.asarray(pixel_mask, dtype=bool)
    if pointmap.ndim != 4 or pointmap.shape[-1] != 3 or pointmap.shape[1:3] != pixel_mask.shape:
        raise ValueError('Expected [layers,height,width,3] XYZ and matching input pixel mask')
    valid = (pixel_mask[None] & np.isfinite(pointmap).all(-1)
             & np.any(pointmap != 0, axis=-1))
    return pointmap[valid]


def reproject_layer_ranges(pointmap):
    """Place each native point's camera distance on its input panorama ray."""
    height, width = pointmap.shape[1:3]
    ranges = np.linalg.norm(pointmap, axis=-1)
    return ranges[..., None] * erp_unit_rays(height, width)[None]


class WorldTracingAdapter(SingleImageAdapter):
    def __init__(self, repo, python, device, face_order, settings, seed, erp_root=None):
        self.input_projection = settings.get('input_projection', 'cubemap')
        self.erp_root = erp_root
        self.keep_erp_pointmap = settings.get('alignment') == 'lari_first_layer_initialized_camera_erp_chamfer'
        self.reproject_erp = settings.get('erp_output_geometry') == 'native_range_on_spherical_rays_v1'
        self.face_order = face_order
        self.seed = seed
        self.raw_dir = None
        self.drop_zero_points = True
        self.model_name = 'worldtracing'
        self.last_face_pointclouds = {}
        worker = Path(__file__).with_name('world_tracing_worker.py')
        self.process = subprocess.Popen(
            [str(python), '-u', str(worker), '--repo', str(Path(repo).resolve()),
             '--device', device, '--settings', json.dumps(settings)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.runtime_metadata = self._read_reply()
        except Exception:
            self.close()
            raise

    def predict(self, sample):
        erp = getattr(self, 'input_projection', 'cubemap') == 'erp'
        if erp:
            path, extrinsic = load_erp_input(sample, self.erp_root)
            paths, extrinsics, input_ids = [path], [extrinsic], ['erp']
        else:
            paths, _, extrinsics = load_cameras(sample, self.face_order)
            input_ids = self.face_order
        clouds = []
        self.last_face_pointclouds = {}
        self.last_face_pointmaps = {}
        self.last_empty_faces = []
        self.native_face_points = {}
        with tempfile.TemporaryDirectory(prefix='worldtracing_benchmark_') as directory:
            request = dict(paths=[str(path.resolve()) for path in paths], output=directory,
                           seed=self.seed + sample.frame * 6)
            self.process.stdin.write(json.dumps(request)+'\n')
            self.process.stdin.flush()
            outputs = self._read_reply()['outputs']
            if len(outputs) != len(paths):
                raise ValueError('World Tracing worker returned an incomplete face list')
            for face, path, extrinsic, output in zip(input_ids, paths, extrinsics, outputs):
                pointmap = np.load(output, allow_pickle=False, mmap_mode='r')
                if erp and getattr(self, 'reproject_erp', False):
                    pointmap = reproject_layer_ranges(pointmap)
                height, width = pointmap.shape[1:3]
                # Apply input anonymization only after inference, to every layer.
                pixels = load_scannetpp_valid_mask(sample, path, width, height)
                points = valid_layer_points(pointmap, pixels)
                if erp and getattr(self, 'keep_erp_pointmap', False):
                    if width != 2 * height:
                        raise ValueError('World Tracing ERP output must contain the unpadded 2:1 region')
                    # LaRI's shared spherical-ray fit expects [H, W, L, 3]
                    # with the 2:1 content centered in its original square.
                    square = np.full((width, width, pointmap.shape[0], 3), np.nan, dtype=pointmap.dtype)
                    top = (width - height) // 2
                    square[top:top + height] = np.moveaxis(pointmap, 0, 2)
                    self.last_face_pointmaps['erp'] = square
                if not len(points):
                    self.last_empty_faces.append(str(face))
                    continue
                camera_to_world = np.linalg.inv(extrinsic).astype(np.float32)
                world = points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
                cloud = world.astype(np.float32, copy=False)
                clouds.append(cloud)
                if not erp:
                    self.last_face_pointclouds[str(face)] = cloud
                    self.native_face_points[str(face)] = len(cloud)
        if not clouds:
            raise ValueError('World Tracing returned no valid native points')
        return clouds[0] if len(clouds) == 1 else np.concatenate(clouds)

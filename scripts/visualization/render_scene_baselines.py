"""Render saved scene cameras against unchanged baseline exports and smoothed ours."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import open3d as o3d
from baseline_render_sources import full_baseline_source

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scene', type=Path)
parser.add_argument('--views', nargs='+', type=int, default=[1, 2])
parser.add_argument('--blender-python', default='/opt/conda/envs/blender/bin/python')
parser.add_argument('--images-only', action='store_true', help='Keep cameras, logs and manifest in a temporary directory')
parser.add_argument('--mesh', type=Path, help='Override smoothed ours mesh')
parser.add_argument('--dense-pager', type=Path, help='Override full-density PaGeR export')
args = parser.parse_args()
scratch = Path(tempfile.mkdtemp(prefix='scene_baseline_renders_')) if args.images_only else None
scene = args.scene.resolve()
renderer = Path(__file__).with_name('render_saved_mesh_view.py').resolve()
mesh = args.mesh.resolve() if args.mesh else scene/'test_mesh_taubin30.ply'
assert mesh.is_file(), 'Prepare ours with 30 Taubin iterations first'
gt = next((scene/'ground_truth').glob('*/ground_truth.json'))
world_to_geometry = np.asarray(json.loads(gt.read_text())['world_to_geometry'])
# Verify the saved rigid transform against both existing GT exports.
a = np.asarray(o3d.io.read_triangle_mesh(str(gt.parent/'gt_mesh.ply')).vertices)
b = np.asarray(o3d.io.read_triangle_mesh(str(gt.parent/'gt_mesh_camera.ply')).vertices)
assert a.shape == b.shape and np.max(np.abs(a @ world_to_geometry[:3,:3].T + world_to_geometry[:3,3] - b)) < 1e-4
methods = {'ours':mesh, 'ground_truth':gt.parent/'gt_mesh_camera.ply'}
for name in ('lari', 'nova3r', 'pager', 'volfill', 'genrecon'):
    if name in ('lari', 'pager', 'volfill'):
        override = args.dense_pager if name == 'pager' else None
        methods[name] = full_baseline_source(scene, name, override)
        continue
    files = list((scene/name/'predictions').glob('*pred*.ply'))
    assert len(files) == 1, (name, files)
    methods[name] = files[0]
vertices = np.asarray(o3d.io.read_triangle_mesh(str(mesh)).vertices)
output = scene/'renders_taubin30_baselines'
output.mkdir(exist_ok=True)
manifest = dict(state='running', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                baseline_preprocessing=False, point_radius=0.01, jobs={})
if (output/'manifest.json').exists():
    previous = json.loads((output/'manifest.json').read_text())
    manifest['jobs'] = previous.get('jobs', {})
    manifest['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()

def save():
    p=(scratch or output)/'manifest.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(manifest,indent=2)+'\n');t.replace(p)
for number in args.views:
    view_path = scene/f'view_{number:03d}.json'
    view = json.loads(view_path.read_text())
    matrix = np.asarray(view['mesh_matrix_world'])
    transformed = vertices @ matrix[:3,:3].T + matrix[:3,3]
    bounds = [transformed.min(0).tolist(), transformed.max(0).tolist()]
    folder = output/f'view_{number:03d}'
    folder.mkdir(exist_ok=True)
    for method, path in methods.items():
        key=f'view_{number:03d}/{method}'
        payload = dict(view, mesh_path=str(path), lighting_bounds_world=bounds)
        if method not in ('ours', 'ground_truth'):
            payload['mesh_matrix_world'] = (matrix @ world_to_geometry).tolist()
        metadata_folder = scratch/f'view_{number:03d}' if scratch else folder
        metadata_folder.mkdir(parents=True,exist_ok=True)
        camera = metadata_folder/f'{method}.camera.json'
        camera.write_text(json.dumps(payload,indent=2)+'\n')
        target = folder/f'{method}.png'
        command = [args.blender_python,str(renderer),str(camera),'--mesh',str(path),'--output',str(target),
                   '--device','CPU','--near-clip','0.2','--point-radius','0.01']
        if args.images_only:
            command.append('--images-only')
        if view.get('ceiling_cut',{}).get('enabled',False):
            command.append('--transparent')
        before = path.stat()
        manifest['jobs'][key] = dict(state='running',source=str(path),output=str(target),command=command)
        save()
        with (metadata_folder/f'{method}.log').open('w') as log:
            code = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
        after = path.stat()
        unchanged = (before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns)
        job = manifest['jobs'][key]
        job.update(state='complete' if code==0 and target.is_file() and unchanged else 'failed',returncode=code,source_unchanged=unchanged)
        save()
        print(key,job['state'],flush=True)
manifest['state'] = 'complete' if all(j['state']=='complete' for j in manifest['jobs'].values()) else 'failed'
save()
if manifest['state']!='complete':sys.exit(1)

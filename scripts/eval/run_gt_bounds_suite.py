#!/usr/bin/env python3
"""Resumable, metrics-only GT-cropped baseline evaluation on one large GPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.baselines.common import (atomic_json, read_manifest, build_evaluation_summary,
                                   write_evaluation_results)

DATASETS = {
    'scannetpp': dict(folder='scannetpp', cube='updated_final_test_100_prepared_cube_90',
        pose_root='datasets/scannetpp/test_scenes', scene_root='datasets/scannetpp/test_scenes',
        visibility_mesh_root='datasets/scannetpp/test_scenes',
        erp_root='datasets/scannetpp/panos/updated_final_test_100_prepared_erp'),
    'sage10k': dict(folder='sage-10k', cube='final_test_100_prepared_cube_90',
        pose_root='/mnt/projects/theses/vyhong/sage-10k/poses', scene_root='/tmp/datasets/sage-10k/udf_color',
        visibility_mesh_root='/tmp/datasets/sage-10k/panorama-scenes',
        erp_root='/tmp/datasets/sage-10k/panorama-scenes'),
    '3dfront': dict(folder='3dfront', cube='final_test_100_prepared_cube_90',
        pose_root='/tmp/datasets/3dfront/panorama_scenes', scene_root='/tmp/datasets/3dfront/udf_color',
        visibility_mesh_root='/tmp/datasets/3dfront/panorama_scenes',
        erp_root='/tmp/datasets/3dfront/panorama_scenes'),
}


def dataset_options(dataset, overrides):
    spec = DATASETS[dataset]
    options = {key: str(ROOT / value) for key, value in spec.items() if key.endswith('_root')}
    options['split_list'] = str(ROOT / 'data' / spec['folder'] / 'final_test_list.json')
    options['cubemap_root'] = str(ROOT / 'datasets' / spec['folder'] / 'cubemaps' / spec['cube'])
    options.update(overrides)
    return options


def read_rows(path):
    return json.loads(path.read_text()) if path.exists() else []


def merge_results(folder, shards, entries, model, padding):
    by_key = {}
    for shard in range(shards):
        for row in read_rows(folder / f'shard_{shard:02d}' / 'results.json'):
            if row['sample'] in by_key:
                raise RuntimeError('Duplicate sample across shards: ' + row['sample'])
            by_key[row['sample']] = row
    rows = [by_key[f'{scene} {frame:05d}'] for scene, frame in entries
            if f'{scene} {frame:05d}' in by_key]
    summary = build_evaluation_summary(rows, model=model, thresholds=[.1, .05, .02],
        alignment_iterations=300, alignment_lr=.1,
        metadata=dict(expected=len(entries), gt_bounds_padding=padding,
                      protocol='oriented_gt_vertices_post_alignment_v1'))
    write_evaluation_results(rows, summary, folder)
    return summary['successful']


def terminate(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['pager', 'volfill', 'nova3r', 'lari', 'worldtracing'],
                   default=['pager', 'volfill', 'nova3r', 'lari'])
    p.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    p.add_argument('--projection', choices=['cubemap', 'erp'], default='cubemap',
                   help='PaGeR always uses native ERP; others default to existing cubemap protocol')
    p.add_argument('--output', type=Path, default=ROOT / 'eval_results/baselines/gt_bounds05_suite')
    p.add_argument('--paths', type=Path, help='JSON: dataset -> runner path options, e.g. scene_root')
    p.add_argument('--parallel', type=int, default=2, help='Maximum concurrent model processes on the H200')
    p.add_argument('--shards', type=int, default=2, help='Persistent workers per model/dataset, queued globally')
    p.add_argument('--attempts', type=int, default=3, help='Bounded attempts per shard per invocation')
    p.add_argument('--stall-minutes', type=float, default=30, help='Restart if no sample checkpoint for this long')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int, help='Smoke-test first N manifest entries')
    p.add_argument('--padding', type=float, default=.05)
    p.add_argument('--worldtracing-checkpoint', default='hf://haoz19/scene-model-6layer-840')
    p.add_argument('--dry-run', action='store_true', help='Print commands without touching outputs or requiring CUDA')
    args = p.parse_args()
    if 'worldtracing' in args.models and args.projection != 'cubemap':
        p.error('World Tracing requires native cubemap inputs')
    if min(args.parallel, args.shards, args.attempts) < 1 or args.stall_minutes <= 0:
        p.error('parallel, shards, attempts and stall-minutes must be positive')
    if not 0 <= args.padding < float('inf') or (args.limit is not None and args.limit < 1):
        p.error('Require finite nonnegative padding and positive limit')
    if len(set(args.models)) != len(args.models) or len(set(args.datasets)) != len(args.datasets):
        p.error('Duplicate models/datasets are not allowed')
    overrides = json.loads(args.paths.read_text()) if args.paths else {}
    jobs, groups = [], []
    for model in args.models:
        for dataset in args.datasets:
            options = dataset_options(dataset, overrides.get(dataset, {}))
            entries = read_manifest(Path(options['split_list']), dataset)
            if args.limit is not None:
                entries = entries[:args.limit]
            if not entries or len(set(entries)) != len(entries):
                raise ValueError(f'{dataset}: require a nonempty manifest with unique entries')
            folder = args.output.resolve() / model / dataset
            groups.append((folder, entries, model))
            for shard in range(min(args.shards, len(entries))):
                n_shards = min(args.shards, len(entries))
                output = folder / f'shard_{shard:02d}'
                projection = 'erp' if model == 'pager' else args.projection
                command = [sys.executable, '-u', '-m', 'eval.baselines.run', '--model', model,
                    '--dataset-layout', dataset, '--input-projection', projection,
                    '--device', args.device, '--visibility-metrics', '--resume',
                    '--gt-bounds-padding', str(args.padding), '--eval-points', '100000',
                    '--fscore-thresholds', '0.1', '0.05', '0.02', '--alignment-iterations', '300',
                    '--alignment-lr', '0.1', '--cubemap-fov', '90',
                    '--shard-index', str(shard), '--num-shards', str(n_shards), '--output-dir', str(output)]
                for key, value in options.items():
                    command += ['--' + key.replace('_', '-'), str(value)]
                if args.limit is not None:
                    command += ['--limit', str(args.limit)]
                if model == 'nova3r':
                    command += (['--nova3r-num-views', '1'] if projection == 'erp'
                                else ['--nova3r-independent-faces'])
                if model == 'lari':
                    command += ['--lari-alignment', 'initialized-chamfer']
                if model == 'worldtracing':
                    command += ['--worldtracing-checkpoint', args.worldtracing_checkpoint]
                jobs.append(dict(command=command, output=output, expected=len(entries[shard::n_shards]),
                                 attempts=0, state='queued'))
    if args.dry_run:
        for job in jobs:
            print(json.dumps(job['command']))
        return 0
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run this script inside the H200 environment')
    print('GPU:', torch.cuda.get_device_name(torch.device(args.device)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Bind resume to manifests, commands, adapter code and evaluator code.
        source_files = [ROOT / 'eval/baselines/run.py', ROOT / 'eval/baselines/common.py', Path(__file__)]
        source_files += sorted((ROOT / 'eval/baselines/adapters').glob('*.py'))
        source_hash = hashlib.sha256(b''.join(path.read_bytes() for path in source_files)).hexdigest()
        protocol = dict(commands=[job['command'] for job in jobs], entries=[g[1] for g in groups],
                        source_sha256=source_hash)
        if 'worldtracing' in args.models:
            revision = subprocess.check_output(
                ['git', '-C', str(ROOT/'third_party/world-tracing'), 'rev-parse', 'HEAD'], text=True).strip()
            protocol['worldtracing_source_revision'] = revision
        # JSON roundtrip canonicalizes manifest tuples to lists.
        protocol = json.loads(json.dumps(protocol))
        config_path = args.output / 'protocol.json'
        if config_path.exists() and json.loads(config_path.read_text()) != protocol:
            raise RuntimeError('Existing suite protocol differs. Use a new --output directory.')
        atomic_json(config_path, protocol)
        env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                   NOVA3R_CHAMFER_CUDA='1', PYTHONUNBUFFERED='1', MAX_JOBS='2')
        env.setdefault('HF_HOME', str(ROOT / 'checkpoints/hf_baselines'))
        stopping = False
        def stop(signum, frame):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        active = []
        try:
            while True:
                for job in jobs:
                    rows = read_rows(job['output'] / 'results.json')
                    job['successful'] = sum(row.get('status') == 'ok' for row in rows)
                    if job['successful'] == job['expected'] and job['state'] != 'running':
                        job['state'] = 'complete'
                for job, child, log in active[:]:
                    checkpoint = job['output'] / 'results.json'
                    stamp = checkpoint.stat().st_mtime_ns if checkpoint.exists() else None
                    if stamp != job.get('checkpoint_stamp'):
                        job['checkpoint_stamp'] = stamp
                        job['progress_time'] = time.monotonic()
                    stalled = time.monotonic() - job['progress_time'] > args.stall_minutes * 60
                    if stopping or stalled:
                        terminate(child)
                        job['last_failure'] = 'interrupted' if stopping else 'checkpoint timeout'
                    if child.poll() is not None:
                        log.close()
                        active.remove((job, child, log))
                        job['last_exit_code'] = child.returncode
                        if 'out of memory' in (job['output'] / 'worker.log').read_text(errors='replace').lower():
                            args.parallel = 1
                            job['memory_backoff'] = 'Reduced suite concurrency to one process'
                        job['state'] = ('complete' if job['successful'] == job['expected'] else
                                        'exhausted' if job['attempts'] >= args.attempts else 'queued')
                if not stopping:
                    for job in jobs:
                        if len(active) >= args.parallel:
                            break
                        if job['state'] != 'queued':
                            continue
                        job['output'].mkdir(parents=True, exist_ok=True)
                        log = (job['output'] / 'worker.log').open('a')
                        child = subprocess.Popen(job['command'], cwd=ROOT, env=env,
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                        job.update(state='running', attempts=job['attempts'] + 1,
                                   progress_time=time.monotonic(), pid=child.pid)
                        active.append((job, child, log))
                for folder, entries, model in groups:
                    merge_results(folder, min(args.shards, len(entries)), entries, model, args.padding)
                columns = ['visible_cd', 'visible_apd_0.1', 'visible_apd_0.05', 'visible_apd_0.02',
                           'occluded_cd', 'occluded_apd_0.1', 'occluded_apd_0.05', 'occluded_apd_0.02',
                           'complete_cd', 'f_score_0.1_full', 'f_score_0.05_full', 'f_score_0.02_full']
                lines = ['CD in cm; coverage and F-score in %. Partial rows may cover different inputs.', '',
                         '| Dataset | Method | Completed | ' + ' | '.join(columns) + ' |',
                         '| ' + ' | '.join(['---'] * (3 + len(columns))) + ' |']
                for folder, entries, model in groups:
                    summary = json.loads((folder / 'summary.json').read_text())
                    values = ['—' if summary.get(key) is None else f'{summary[key]*100:.2f}' for key in columns]
                    lines.append('| ' + ' | '.join([folder.name, model,
                        f"{summary['successful']}/{len(entries)}", *values]) + ' |')
                (args.output / 'comparison.md').write_text('\n'.join(lines) + '\n')
                state = 'stopped_resumable' if stopping else 'running' if active else (
                    'complete' if all(job['state'] == 'complete' for job in jobs) else 'incomplete')
                atomic_json(args.output / 'status.json', dict(state=state, updated_unix=time.time(),
                    jobs=[{key: str(value) if isinstance(value, Path) else value
                           for key, value in job.items()} for job in jobs]))
                if stopping or not active:
                    return 0 if state == 'complete' else 1
                time.sleep(5)
        finally:
            for _, child, log in active:
                terminate(child)
                log.close()


if __name__ == '__main__':
    sys.exit(main())

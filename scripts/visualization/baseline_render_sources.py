"""Select full baseline render geometry, without sampled-export fallbacks."""
import hashlib
import json
from pathlib import Path


def full_baseline_source(base: Path, method: str, override: Path | None = None) -> Path:
    if method not in ('lari', 'pager', 'volfill'):
        raise ValueError(f'Full-source policy is not defined for {method}')
    folder, filename = (('dense', 'pred_aligned_dense.ply') if method == 'pager'
                        else ('dense_saved_alignment', 'pred_aligned_full.ply'))
    source = override.resolve() if override else base / method / folder / filename
    provenance = source.parent / 'provenance.json'
    if not source.is_file() or not provenance.is_file():
        raise FileNotFoundError(f'{method}: full native export and provenance required: {source}; '
                                'see docs/runbooks/BASELINE_RENDERING.md')
    record = json.loads(provenance.read_text())
    if record.get('subsampling') is not False or record.get('exported_points', 0) <= 0:
        raise ValueError(f'{method}: source is not a verified uncapped export: {provenance}')
    if method == 'pager' and record['exported_points'] != record['valid_points']:
        raise ValueError(f'PaGeR export omits valid points: {provenance}')
    alignment_path = record.get('alignment_source')
    if record.get('alignment_sha256') and alignment_path:
        if hashlib.sha256(Path(alignment_path).read_bytes()).hexdigest() != record['alignment_sha256']:
            raise ValueError(f'{method}: saved alignment changed; regenerate full export: {source}')
    if source.suffix.lower() == '.ply':
        with source.open('rb') as stream:
            vertices = None
            for _ in range(100):
                line = stream.readline().decode('ascii').strip()
                if line.startswith('element vertex '):
                    vertices = int(line.split()[-1])
                if line == 'end_header':
                    break
        if vertices != record['exported_points']:
            raise ValueError(f'{method}: PLY count differs from provenance: {source}')
    return source

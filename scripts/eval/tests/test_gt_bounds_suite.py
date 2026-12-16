"""Exercise retry, atomic resume and aggregation without loading a model or GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.eval import run_gt_bounds_suite as suite
from eval.baselines.common import atomic_json


class SuiteTests(unittest.TestCase):
    def test_failed_attempt_retries_and_completed_resume_does_not_launch(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'split.json'
            manifest.write_text(json.dumps(['scene 00001', 'scene 00002']))
            paths = root / 'paths.json'
            paths.write_text(json.dumps({'scannetpp': {'split_list': str(manifest)}}))
            calls = []
            class Child:
                pid = 123456789
                def __init__(self, command, **kwargs):
                    calls.append(command)
                    output = Path(command[command.index('--output-dir') + 1])
                    rows = []
                    for frame in (1, 2):
                        row = dict(sample=f'scene {frame:05d}', status='ok',
                                   chamfer_forward=.01, chamfer_backward=.02, chamfer_mean=.015,
                                   complete_cd=.015)
                        for threshold in (.1, .05, .02):
                            row[f'f_score_{threshold}_full'] = .9
                        rows.append(row)
                    if len(calls) == 1:
                        rows[1] = dict(sample='scene 00002', status='error', error='simulated crash')
                    atomic_json(output / 'results.json', rows)
                def poll(self):
                    return self.returncode
                @property
                def returncode(self):
                    return 0
            argv = ['suite', '--models', 'pager', '--datasets', 'scannetpp', '--shards', '1',
                    '--output', str(root / 'out'), '--paths', str(paths)]
            with patch('sys.argv', argv), patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'get_device_name', return_value='mock H200'), \
                 patch.object(suite.subprocess, 'Popen', Child), patch.object(suite.time, 'sleep'):
                self.assertEqual(suite.main(), 0)
                self.assertEqual(len(calls), 2)
                self.assertEqual(suite.main(), 0)
                self.assertEqual(len(calls), 2)
            summary = json.loads((root / 'out/pager/scannetpp/summary.json').read_text())
            self.assertEqual(summary['successful'], 2)
            self.assertEqual(summary['expected'], 2)
            self.assertTrue((root / 'out/comparison.md').is_file())


if __name__ == '__main__':
    unittest.main()

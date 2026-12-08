from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest

from pose_diagnostics.evaluate import score
from pose_diagnostics.evaluation_demo import prepare
from pose_diagnostics.evaluation_io import dump, file_hash, load_cases, load_tools, read_json
from pose_diagnostics.experiment import freeze, run, validate_configuration, verify_frozen

ROOT = Path(__file__).resolve().parents[1]
TOOLS_FILE = Path(os.environ.get('DASE7506_TOOLS_FILE', ROOT / 'pose_diagnostics/tools.py'))


@unittest.skipUnless(TOOLS_FILE.is_file(), 'Real tools source required')
class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = prepare(ROOT / 'examples/case-01.json', self.root / 'data')
        self.frozen = self.root / 'freeze.json'

    def freeze(self):
        return freeze(self.data / 'config.json', self.data / 'manifest.json', TOOLS_FILE, self.frozen)

    def test_four_modes_run_without_reference_file_and_replay_all_evidence(self):
        self.freeze()
        reference = self.data / 'references.jsonl'
        hidden = self.data / 'labels-not-available-to-inference.jsonl'
        reference.rename(hidden)
        try:
            result = run(self.frozen, self.root / 'predictions')
        finally:
            hidden.rename(reference)
        self.assertTrue(result['completed'])
        paths = {m: self.root / 'predictions' / (m + '.jsonl') for m in ('rule', 'fixed', 'active', 'active_single')}
        report = score(reference, paths, manifest_path=self.data / 'manifest.json', tools=load_tools(TOOLS_FILE))
        self.assertTrue(report['summary']['valid_run'])
        self.assertEqual(report['summary']['denominator'], 8)
        self.assertTrue(report['failures'])
        self.assertTrue(all(e['status'] == 'match' for e in report['evidence']))
        self.assertTrue(all(p['comparable'] for p in report['summary']['paired'].values()))
        # Independently join saved verdicts to labels; failed cases stay in the count.
        import json
        truth = {json.loads(line)['case_id']: json.loads(line)['label'] for line in reference.read_text().splitlines()}
        for method, path in paths.items():
            saved = [json.loads(line) for line in path.read_text().splitlines()]
            manual_correct = sum(p['verdict'] == truth[p['case_id']] for p in saved)
            self.assertEqual(report['summary']['methods'][method]['correct'], manual_correct)

    def test_modified_case_fails_hash_verification(self):
        self.freeze()
        path = next((self.data / 'cases').glob('*.json'))
        case = read_json(path)
        case['streams']['left'][0]['time_s'] = 99
        dump(path, case)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            verify_frozen(self.frozen)

    def test_modified_config_fails_freeze_verification(self):
        self.freeze()
        config = read_json(self.data / 'config.json')
        config['rule']['max_step_px'] = 10
        dump(self.data / 'config.json', config)
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            verify_frozen(self.frozen)

    def test_mock_cannot_be_used_for_formal_results(self):
        config = read_json(self.data / 'config.json')
        config['purpose'] = 'formal'
        with self.assertRaisesRegex(ValueError, 'real local open-weight'):
            validate_configuration(config, read_json(self.data / 'manifest.json'))

    def test_inference_schema_rejects_reference_label(self):
        manifest = read_json(self.data / 'manifest.json')
        entry = manifest['cases'][0]
        path = self.data / entry['path']
        case = read_json(path)
        case['label'] = 'normal'
        dump(path, case)
        entry['sha256'] = file_hash(path)
        dump(self.data / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'Unexpected fields'):
            load_cases(self.data / 'manifest.json')

    def test_fixture_generation_is_reproducible(self):
        second = prepare(ROOT / 'examples/case-01.json', self.root / 'second')
        self.assertEqual(read_json(self.data / 'manifest.json'), read_json(second / 'manifest.json'))
        self.assertEqual(file_hash(self.data / 'references.jsonl'), file_hash(second / 'references.jsonl'))

    def test_controller_failure_preserves_actual_attempt_count(self):
        bad_tools = self.root / 'bad_tools.py'
        bad_tools.write_text("def summarize(case):\n    return {}\ndef run_check(case, name, params):\n    return {'status': 'ok', 'measurements': {}}\n", encoding='utf-8')
        freeze(self.data / 'config.json', self.data / 'manifest.json', bad_tools, self.frozen)
        # Warmup would intentionally fail, so test the failure path with warmup disabled.
        config = read_json(self.data / 'config.json')
        config['warmup'] = False
        dump(self.data / 'config.json', config)
        second_freeze = self.root / 'failure-freeze.json'
        freeze(self.data / 'config.json', self.data / 'manifest.json', bad_tools, second_freeze)
        run(second_freeze, self.root / 'failed-predictions')
        import json
        rows = [json.loads(line) for line in (self.root / 'failed-predictions/rule.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row['tool_calls'] == len(row['trace']) == 2 for row in rows))
        self.assertTrue(all(row['run_errors'] for row in rows))


if __name__ == '__main__':
    unittest.main()

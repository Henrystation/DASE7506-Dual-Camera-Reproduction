from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from pose_diagnostics.evaluate import references, save_report, score
from pose_diagnostics.evaluation_io import LABELS, dump, file_hash, write_jsonl


def prediction(case_id, label, method='rule'):
    return {'case_id': case_id, 'method': method, 'verdict': label, 'ranked_hypotheses': [label],
            'evidence_ids': ['check_1'], 'trace': [{'id': 'check_1', 'name': 'scan_frame_offset', 'params': {},
                                                  'result': {'status': 'ok', 'measurements': {'zero_error_px': 0.0}}}],
            'tool_calls': 1, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'elapsed_ms': 10,
            'input_sha256': 'same-input', 'summary_sha256': 'same-summary', 'tools_sha256': 'same-tools',
            'budget': 2, 'freeze_sha256': 'same-freeze', 'model_signature': 'same-model'}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.refs = [{'case_id': f'c{i}', 'label': label, 'source_clip_id': f's{i}', 'rig_id': 'r', 'injection': {}}
                     for i, label in enumerate(LABELS)]
        self.reference = self.root / 'refs.jsonl'
        write_jsonl(self.reference, self.refs)

    def predictions(self, method, rows):
        path = self.root / (method + '.jsonl')
        write_jsonl(path, rows)
        return path

    def test_missing_duplicate_malformed_remain_in_denominator(self):
        rows = [prediction('c0', 'normal'), prediction('c1', 'sync_offset'), prediction('c1', 'sync_offset')]
        path = self.predictions('rule', rows)
        with path.open('a', encoding='utf-8') as handle:
            handle.write('{broken\n')
        result = score(self.reference, {'rule': path})
        stats = result['summary']['methods']['rule']
        self.assertEqual(stats['n'], 4)
        self.assertEqual(stats['accuracy'], 0.25)
        self.assertEqual(stats['issue_counts']['duplicate_prediction'], 1)
        self.assertEqual(stats['issue_counts']['missing_prediction'], 2)
        self.assertEqual(result['issues'][0]['issue'], 'unparseable_output')
        self.assertEqual(len(result['failures']), 3)

    def test_over_budget_and_false_counters_are_not_accepted(self):
        rows = [prediction(r['case_id'], r['label']) for r in self.refs]
        rows[0]['trace'] *= 3
        rows[0]['tool_calls'] = 1
        rows[1]['evidence_ids'] = ['invented']
        result = score(self.reference, {'rule': self.predictions('rule', rows)})
        self.assertEqual(result['summary']['methods']['rule']['accuracy'], 0.5)
        self.assertIn('over_budget', result['per_case'][0]['issues'])
        self.assertIn('tool_count_mismatch', result['per_case'][0]['issues'])
        self.assertIn('invalid_evidence_reference', result['per_case'][1]['issues'])

    def test_abstention_is_not_a_normal_false_positive(self):
        refs = deepcopy(self.refs)
        refs[1]['label'] = 'normal'
        write_jsonl(self.reference, refs)
        rows = [prediction('c0', 'insufficient_evidence'), prediction('c1', 'keypoint_fault'),
                prediction('c2', 'calibration_mismatch'), prediction('c3', 'keypoint_fault')]
        stats = score(self.reference, {'rule': self.predictions('rule', rows)})['summary']['methods']['rule']
        self.assertEqual(stats['accuracy'], 0.5)
        self.assertEqual(stats['normal_false_positive_rate'], 0.5)
        self.assertEqual(stats['abstention_rate'], 0.25)
        self.assertEqual(stats['normal_abstention_count'], 1)

    def test_paired_newly_correct_regressed_and_model_identity(self):
        left = [prediction(r['case_id'], r['label'], 'fixed') for r in self.refs]
        right = [prediction(r['case_id'], r['label'], 'active') for r in self.refs]
        left[1]['verdict'] = left[1]['ranked_hypotheses'][0] = 'normal'
        right[0]['verdict'] = right[0]['ranked_hypotheses'][0] = 'sync_offset'
        right[3]['model_signature'] = 'different-model'
        result = score(self.reference, {'fixed': self.predictions('fixed', left), 'active': self.predictions('active', right)})
        pair = result['summary']['paired']['fixed->active']
        self.assertEqual(pair['newly_correct'], 1)
        self.assertEqual(pair['regressed'], 1)
        self.assertFalse(pair['comparable'])
        self.assertIn({'case_id': 'c3', 'field': 'model_signature'}, pair['comparability_issues'])

    def test_duplicate_reference_fails_instead_of_changing_denominator(self):
        write_jsonl(self.reference, self.refs + [self.refs[0]])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            references(self.reference)

    def test_nonfinite_and_nonobject_prediction_lines_are_reported(self):
        path = self.root / 'bad.jsonl'
        path.write_text('null\n{"case_id":"c0","elapsed_ms":NaN}\n', encoding='utf-8')
        result = score(self.reference, {'rule': path})
        self.assertEqual(len(result['issues']), 2)
        self.assertEqual(result['summary']['methods']['rule']['accuracy'], 0)

    def test_forged_evidence_is_recomputed(self):
        class Tools:
            @staticmethod
            def run_check(case, name, params):
                return {'status': 'ok', 'measurements': {'zero_error_px': 3.0}}
        entries = []
        for ref in self.refs:
            case = {'schema_version': 1, 'case_id': ref['case_id'], 'cameras': {}, 'streams': {}}
            file = self.root / (ref['case_id'] + '.json')
            dump(file, case)
            entries.append({'case_id': ref['case_id'], 'path': file.name, 'sha256': file_hash(file)})
        manifest = self.root / 'manifest.json'
        dump(manifest, {'cases': entries})
        rows = [prediction(r['case_id'], r['label']) for r in self.refs]
        for row in rows:
            row.pop('input_sha256')
        result = score(self.reference, {'rule': self.predictions('rule', rows)}, manifest_path=manifest, tools=Tools())
        self.assertEqual(result['summary']['methods']['rule']['accuracy'], 0)
        self.assertEqual(len(result['evidence']), 4)
        self.assertTrue(all(e['status'] == 'mismatch' for e in result['evidence']))

    def test_unknown_case_and_csv_independent_recount(self):
        rows = [prediction(r['case_id'], r['label']) for r in self.refs]
        rows.append(prediction('not-in-reference', 'normal'))
        result = score(self.reference, {'rule': self.predictions('rule', rows)})
        self.assertEqual(result['summary']['methods']['rule']['n'], 4)
        self.assertEqual(result['issues'][0]['issue'], 'unknown_case_id')
        save_report(self.root / 'report', result)
        import csv
        with (self.root / 'report/per_case.csv').open(encoding='utf-8-sig', newline='') as handle:
            saved = list(csv.DictReader(handle))
        self.assertEqual(sum(r['correct'] == 'True' for r in saved) / len(saved), 1.0)


if __name__ == '__main__':
    unittest.main()

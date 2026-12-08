from copy import deepcopy
import unittest

from pose_diagnostics.baselines import run_model, run_rule
from pose_diagnostics.evaluation_demo import MOCK_IDENTITY, configured_mock_identity, make_model

CASE = {'schema_version': 1, 'case_id': 'c', 'cameras': {}, 'streams': {}}


class Tools:
    def __init__(self, fail=False, insufficient=False, cameras=None):
        self.calls = []
        self.fail, self.insufficient = fail, insufficient
        self.cameras = cameras or {}

    def summarize(self, case):
        case['injected'] = True
        return {'observed': 15}

    def run_check(self, case, name, params):
        self.calls.append((name, params))
        case['injected'] = True
        if self.fail:
            raise RuntimeError('fixture failure')
        measurements = {'cameras': self.cameras} if name == 'inspect_keypoints' else {
            'zero_error_px': 0.0, 'best_error_px': 0.0, 'best_shift_frames': 0}
        return {'status': 'insufficient_data' if self.insufficient else 'ok', 'measurements': measurements}


class Model:
    def __init__(self, outputs):
        self.outputs, self.requests = iter(outputs), []

    def generate(self, request):
        self.requests.append(deepcopy(request))
        return {'output': next(self.outputs), 'input_tokens': 10, 'output_tokens': 4}


def submit(label='normal', evidence=None):
    return {'action': 'submit', 'verdict': label, 'ranked_hypotheses': [label],
            'evidence_ids': ['check_1', 'check_2'] if evidence is None else evidence}


class BaselineTests(unittest.TestCase):
    def test_all_mock_modes_use_frozen_keypoint_thresholds_and_preserve_v1(self):
        order = [{'name': 'scan_frame_offset', 'params': {'max_shift_frames': 3}},
                 {'name': 'inspect_keypoints', 'params': {'camera': 'both'}}]
        # Include the absolute boundary and a large step that fails the relative test.
        examples = [
            ('v2', 25, 28, 2, 'keypoint_fault'), ('v2', 30, 28, 2, 'normal'),
            ('v2', 25, 25, 2, 'normal'), ('v2', 25, 28, 5, 'normal'),
            ('v1', 25, 28, 2, 'normal'),
        ]
        for revision, threshold, step, usual, expected in examples:
            rule = {'max_step_px': threshold}
            identity = MOCK_IDENTITY if revision == 'v1' else configured_mock_identity(rule)
            model = make_model({'model_identity': identity, 'rule': rule})
            cameras = {'right': {'joints': {'left_knee': {'max_step_px': step, 'median_step_px': usual}}}}
            for mode in ('fixed', 'active', 'active_single'):
                with self.subTest(revision=revision, threshold=threshold, step=step, median=usual, mode=mode):
                    result = run_model(CASE, Tools(cameras=cameras), model, mode, order)
                    self.assertEqual(result['verdict'], expected)
                    self.assertFalse(result['run_errors'])
                    self.assertLessEqual(result['tool_calls'], 2)
                    if expected == 'keypoint_fault':
                        quality = next(check for check in result['trace'] if check['name'] == 'inspect_keypoints')
                        self.assertIn(quality['id'], result['evidence_ids'])

    def test_mock_identity_must_match_its_frozen_keypoint_thresholds(self):
        identity = configured_mock_identity({'max_step_px': 40})
        with self.assertRaisesRegex(ValueError, 'keypoint thresholds'):
            make_model({'model_identity': identity, 'rule': {'max_step_px': 25}})

    def test_rule_uses_real_budget_and_does_not_mutate_input(self):
        original = deepcopy(CASE)
        tools = Tools()
        result = run_rule(CASE, tools)
        self.assertEqual(CASE, original)
        self.assertEqual(result['verdict'], 'normal')
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['model_calls'], 0)
        self.assertEqual([x[0] for x in tools.calls], ['inspect_keypoints', 'scan_frame_offset'])

    def test_failed_checks_consume_budget_and_are_preserved(self):
        result = run_rule(CASE, Tools(fail=True))
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['verdict'], 'insufficient_evidence')
        self.assertTrue(all(e['result']['status'] == 'error' for e in result['trace']))

    def test_insufficient_data_abstains(self):
        self.assertEqual(run_rule(CASE, Tools(insufficient=True))['verdict'], 'insufficient_evidence')

    def test_fixed_order_and_same_adapter_consumes_both_results(self):
        tools = Tools()
        model = Model([submit()])
        result = run_model(CASE, tools, model, 'fixed')
        self.assertEqual([x[0] for x in tools.calls], ['scan_frame_offset', 'check_calibration'])
        self.assertEqual(len(model.requests[0]['trace']), 2)
        self.assertEqual(model.requests[0]['allowed_actions'], ['submit'])
        self.assertEqual(result['input_tokens'], 10)
        self.assertEqual(result['model_calls'], 1)

    def test_active_receives_feedback_and_cannot_execute_third_check(self):
        check = {'action': 'check', 'name': 'scan_frame_offset', 'params': {}, 'ranked_hypotheses': ['sync_offset', 'normal']}
        model = Model([check, check, check])
        tools = Tools()
        result = run_model(CASE, tools, model, 'active')
        self.assertEqual(len(tools.calls), 2)
        self.assertEqual(len(model.requests[1]['trace']), 1)
        self.assertEqual(model.requests[2]['allowed_actions'], ['submit'])
        self.assertEqual(result['model_calls'], 3)
        self.assertEqual(result['output_tokens'], 12)
        self.assertIn('invalid_model_action', result['run_errors'])

    def test_invalid_tool_attempt_is_counted(self):
        model = Model([{'action': 'check', 'name': 'bad-tool', 'params': {}, 'ranked_hypotheses': ['normal']}, submit('insufficient_evidence', ['check_1'])])
        result = run_model(CASE, Tools(), model, 'active')
        self.assertEqual(result['tool_calls'], 1)
        self.assertEqual(result['trace'][0]['result']['status'], 'error')

    def test_malformed_model_response_keeps_raw_output(self):
        model = Model(['not JSON'])
        result = run_model(CASE, Tools(), model, 'fixed')
        self.assertEqual(result['model_trace'][0]['response']['output'], 'not JSON')
        self.assertIn('model_output_error', result['run_errors'])

    def test_bogus_citation_abstains_and_keeps_bad_submission(self):
        result = run_model(CASE, Tools(), Model([submit(evidence=['check_99'])]), 'fixed')
        self.assertEqual(result['verdict'], 'insufficient_evidence')
        self.assertIn('invalid_model_submission', result['run_errors'])

    def test_missing_usage_is_unknown_not_synthetic_zero(self):
        class MissingUsage:
            def generate(self, request):
                return {'output': submit()}
        result = run_model(CASE, Tools(), MissingUsage(), 'fixed')
        self.assertIsNone(result['input_tokens'])
        self.assertIsNone(result['output_tokens'])
        self.assertIn('missing_or_invalid_input_tokens', result['run_errors'])

    def test_nonjson_adapter_output_keeps_completed_checks(self):
        class BrokenAdapter:
            def generate(self, request):
                return {'output': object()}
        result = run_model(CASE, Tools(), BrokenAdapter(), 'fixed')
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['model_calls'], 1)
        self.assertIn('raw_response_repr', result['model_trace'][0])
        self.assertEqual(result['verdict'], 'insufficient_evidence')

    def test_active_single_limits_hypotheses(self):
        decision = submit('insufficient_evidence', [])
        decision['ranked_hypotheses'].append('normal')
        model = Model([decision])
        result = run_model(CASE, Tools(), model, 'active_single')
        self.assertEqual(model.requests[0]['hypothesis_limit'], 1)
        self.assertIn('invalid_model_submission', result['run_errors'])

    def test_invalid_budget_and_unknown_threshold_are_rejected(self):
        with self.assertRaises(ValueError):
            run_rule(CASE, Tools(), budget=3)
        with self.assertRaises(ValueError):
            run_rule(CASE, Tools(), {'typo': 3})


if __name__ == '__main__':
    unittest.main()

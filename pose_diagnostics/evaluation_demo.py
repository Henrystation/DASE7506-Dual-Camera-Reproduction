"""Integration fixtures and an explicitly non-LLM adapter, never formal data."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

from .baselines import DEFAULT_ORDER, DEFAULT_RULE, keypoint_anomalies, rule_settings
from .evaluation_io import ABSTAIN, dump, file_hash, read_json, write_jsonl

MOCK_IDENTITY = {
    'model_id': 'integration-only-rule-based-stand-in', 'revision': 'fixture-v1',
    'quantization': 'none', 'backend': 'python-mock', 'device': 'cpu',
    'generation': {'max_new_tokens': 256, 'temperature': 0.0, 'seed': 7506},
    'is_mock': True, 'is_local': True,
}


def configured_mock_identity(settings):
    """Include the effective keypoint thresholds in the fixture-v2 signature."""
    rule = rule_settings(settings)
    keys = ('min_valid_fraction', 'min_mean_confidence', 'max_step_px', 'max_step_ratio')
    return {**deepcopy(MOCK_IDENTITY), 'revision': 'fixture-v2',
            'keypoint_thresholds': {key: rule[key] for key in keys}}


class MockModel:
    """A deterministic integration double. It is not evidence of LLM performance."""
    def __init__(self, config):
        identity = config['model_identity']
        if identity == MOCK_IDENTITY:
            # The published fixture-v1 explicitly used the original thresholds.
            self.keypoint_thresholds = DEFAULT_RULE.copy()
        else:
            expected = configured_mock_identity(config.get('rule'))
            if identity != expected:
                raise ValueError('Mock identity does not match the frozen fixture revision and keypoint thresholds')
            self.keypoint_thresholds = expected['keypoint_thresholds']
        self.metadata = deepcopy(identity)

    def generate(self, request):
        trace = request['trace']
        ids = [entry['id'] for entry in trace]
        force = request['allowed_actions'] == ['submit']
        verdict = None
        if not trace and not force:
            decision = {'action': 'check', 'name': 'inspect_keypoints', 'params': {'camera': 'both'}}
        else:
            quality = next((t['result'] for t in trace if t['name'] == 'inspect_keypoints'), None)
            scan = next((t['result'] for t in trace if t['name'] == 'scan_frame_offset'), None)
            if quality and quality['status'] == 'ok' and keypoint_anomalies(quality['measurements'], self.keypoint_thresholds):
                verdict = 'keypoint_fault'
            elif scan and scan['status'] == 'ok':
                m = scan['measurements']
                gain = m['zero_error_px'] - m['best_error_px']
                if m['best_shift_frames'] != 0 and m['best_error_px'] <= 2 and gain >= 1:
                    verdict = 'sync_offset'
                elif m['best_error_px'] > 2:
                    verdict = 'calibration_mismatch'
                elif m['best_shift_frames'] == 0:
                    verdict = 'normal'
                else:
                    verdict = ABSTAIN
            elif scan or force:
                verdict = ABSTAIN
            else:
                decision = {'action': 'check', 'name': 'scan_frame_offset', 'params': {'max_shift_frames': 3}}
            if verdict is not None:
                decision = {'action': 'submit', 'verdict': verdict, 'ranked_hypotheses': [verdict],
                            'evidence_ids': ids, 'reason': 'Deterministic mock adapter; not a language-model result'}
        if decision['action'] == 'check':
            candidates = ['keypoint_fault', 'sync_offset'] if not trace else ['sync_offset', 'calibration_mismatch']
            decision['ranked_hypotheses'] = candidates[:request['hypothesis_limit']]
            decision['reason'] = 'Mock checks keypoint quality before using temporal/geometric residuals'
        return {'output': json.dumps(decision), 'input_tokens': 0, 'output_tokens': 0,
                'usage_note': 'No tokenizer or model was invoked; mock calls consume zero model tokens'}

    def resource_usage(self):
        return {'peak_gpu_memory_mb': 0, 'measurement': 'Mock performs CPU Python operations only; no GPU/model allocated'}


def make_model(config):
    return MockModel(config)


def prepare(example_path, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Fixture output must be new or empty')
    base = read_json(example_path)
    variants = [
        ('normal', {}), ('normal', {'repeat': 2}),
        ('sync_offset', {'right_delay_frames': 2}), ('sync_offset', {'right_delay_frames': -2}),
        ('calibration_mismatch', {'right_t_y_added_m': 0.2}),
        ('calibration_mismatch', {'right_t_y_added_m': -0.1}),
        ('keypoint_fault', {'kind': 'spike', 'camera': 'right', 'joint': 'left_knee', 'dy_px': 80}),
        ('keypoint_fault', {'kind': 'constant_drift', 'camera': 'right', 'joint': 'left_knee', 'dy_px': 45}),
    ]
    random.Random(7506).shuffle(variants)
    entries, refs = [], []
    for i, (label, injection) in enumerate(variants, 1):
        case = deepcopy(base)
        case_id = f'fixture-{i:03d}'
        case['case_id'] = case_id
        if label == 'normal' and injection:
            # A second normal observation sequence, derived from the SAME source group.
            for frames in case['streams'].values():
                for frame in frames:
                    for observation in frame['keypoints'].values():
                        observation['xy_px'][1] += 3
        elif label == 'sync_offset':
            shift = injection['right_delay_frames']
            original = deepcopy(case['streams']['right'])
            for j, frame in enumerate(case['streams']['right']):
                frame['keypoints'] = deepcopy(original[max(0, min(len(original) - 1, j - shift))]['keypoints'])
        elif label == 'calibration_mismatch':
            case['cameras']['right']['t_m'][1] += injection['right_t_y_added_m']
        elif label == 'keypoint_fault':
            if injection['kind'] == 'spike':
                observation = case['streams']['right'][7]['keypoints']['left_knee']
                observation['xy_px'][1] += 80
                observation['confidence'] = 0.25
                case['streams']['right'][11]['keypoints']['left_knee'] = None
            else:
                for frame in case['streams']['right']:
                    frame['keypoints']['left_knee']['xy_px'][1] += 45
        file = output / 'cases' / f'{case_id}.json'
        dump(file, case)
        entries.append({'case_id': case_id, 'path': f'cases/{case_id}.json', 'sha256': file_hash(file)})
        refs.append({'case_id': case_id, 'source_clip_id': 'shared-example-01', 'rig_id': 'example-rig',
                     'label': label, 'injection': injection})
    dump(output / 'manifest.json', {'schema_version': 1, 'kind': 'integration_fixture', 'status': 'fixture',
                                   'split': 'development', 'data_version': 'example-derived-integration-v1',
                                   'seed': 7506, 'cases': entries,
                                   'limitation': 'All eight cases derive from one supplied clean trajectory and one rig; no held-out test claims.'})
    write_jsonl(output / 'references.jsonl', refs)
    dump(output / 'config.json', {'purpose': 'integration', 'budget': 2,
                                 'methods': ['rule', 'fixed', 'active', 'active_single'],
                                 'model_adapter': 'pose_diagnostics.evaluation_demo:make_model',
                                 'model_identity': MOCK_IDENTITY, 'warmup': True,
                                 'rule': DEFAULT_RULE, 'fixed_order': DEFAULT_ORDER,
                                 'selection_status': 'Provisional fixture defaults; not selected on the data team development release.'})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', default='examples/case-01.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(prepare(args.example, args.out))


if __name__ == '__main__':
    main()

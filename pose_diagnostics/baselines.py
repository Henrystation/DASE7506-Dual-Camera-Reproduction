"""Rule policy and shared, budgeted controllers for model comparisons.

The model adapter supplies generate(request), returning output plus actual
input_tokens/output_tokens. This module never reads reference labels.
"""
from copy import deepcopy
import json
import math
import time

from .evaluation_io import ABSTAIN, CHECKS, LABELS, VERDICTS, loads, object_hash

DEFAULT_RULE = {
    'min_valid_fraction': 0.85,
    'min_mean_confidence': 0.5,
    'max_step_px': 40.0,
    'max_step_ratio': 6.0,
    'epipolar_error_px': 2.0,
    'sync_improvement_px': 1.0,
    'sync_improvement_fraction': 0.5,
    'max_shift_frames': 3,
}
DEFAULT_ORDER = [
    {'name': 'scan_frame_offset', 'params': {'max_shift_frames': 3}},
    {'name': 'check_calibration', 'params': {'window': 'all'}},
]


def validate_check(name, params):
    if name not in CHECKS or not isinstance(params, dict):
        raise ValueError('Invalid check name or parameters')
    if name == 'scan_frame_offset':
        limit = params.get('max_shift_frames', 3)
        if set(params) - {'max_shift_frames'} or type(limit) is not int or not 0 <= limit <= 30:
            raise ValueError('max_shift_frames must be an integer in [0, 30]')
    elif name == 'check_calibration':
        if set(params) - {'window'} or params.get('window', 'all') not in ('all', 'first_half', 'second_half'):
            raise ValueError('Invalid calibration window')
    elif set(params) - {'camera'} or params.get('camera', 'both') not in ('both', 'left', 'right'):
        raise ValueError('Invalid camera')


def rule_settings(settings=None):
    settings = settings or {}
    if set(settings) - set(DEFAULT_RULE):
        raise ValueError('Unknown rule setting')
    cfg = {**DEFAULT_RULE, **settings}
    for key, value in cfg.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid threshold {key}')
    for key in ('min_valid_fraction', 'min_mean_confidence', 'sync_improvement_fraction'):
        if cfg[key] > 1:
            raise ValueError(f'{key} must be in [0, 1]')
    validate_check('scan_frame_offset', {'max_shift_frames': cfg['max_shift_frames']})
    return cfg


class Session:
    def __init__(self, case, tools, method, budget=2):
        if type(budget) is not int or not 0 <= budget <= 2:
            raise ValueError('The protocol allows at most two checks')
        self.case, self.tools, self.method, self.budget = deepcopy(case), tools, method, budget
        self.started = time.perf_counter()
        self.summary = tools.summarize(deepcopy(self.case))
        object_hash(self.summary)
        self.trace, self.model_trace, self.errors = [], [], []
        self.input_tokens, self.output_tokens = 0, 0

    def check(self, name, params):
        if len(self.trace) >= self.budget:
            raise ValueError('Tool budget exhausted')
        item = {'id': f'check_{len(self.trace) + 1}', 'name': name, 'params': deepcopy(params)}
        self.trace.append(item)  # Attempts, including bad parameters and exceptions, consume budget.
        started = time.perf_counter()
        try:
            validate_check(name, params)
            result = self.tools.run_check(deepcopy(self.case), name, deepcopy(params))
            if not isinstance(result, dict) or result.get('status') not in ('ok', 'insufficient_data') or not isinstance(result.get('measurements'), dict):
                raise ValueError('Malformed tool result')
            object_hash(result)  # Reject NaN and non-JSON payloads at the boundary.
            item['result'] = result
        except Exception as exc:
            item['result'] = {'status': 'error', 'measurements': {}, 'error': f'{type(exc).__name__}: {exc}'}
        item['elapsed_ms'] = (time.perf_counter() - started) * 1000
        return item

    def ask(self, model, force_submit=False):
        request = {
            'schema_version': 1, 'summary': deepcopy(self.summary),
            'trace': deepcopy(self.trace), 'labels': list(LABELS),
            'remaining_checks': self.budget - len(self.trace),
            'allowed_actions': ['submit'] if force_submit else ['check', 'submit'],
            'allowed_checks': list(CHECKS),
            'hypothesis_limit': 1 if self.method == 'active_single' else 2,
            'instruction': 'Return JSON: action=check with name, params, ranked_hypotheses and a brief reason, or action=submit with verdict, ranked_hypotheses and evidence_ids. Compare up to two candidate causes (one when hypothesis_limit=1), updating their ranking from each check result. Use only the supplied observations and checks. Cite check IDs. Use insufficient_evidence when unresolved.',
        }
        record = {'request': request}
        self.model_trace.append(record)
        started = time.perf_counter()
        try:
            response = model.generate(deepcopy(request))
            if not isinstance(response, dict):
                raise ValueError('Adapter response must be a dictionary')
            try:
                record['response'] = json.loads(json.dumps(response, allow_nan=False))
            except (TypeError, ValueError):
                record['raw_response_repr'] = repr(response)
                raise ValueError('Adapter response is not finite JSON')
            for key in ('input_tokens', 'output_tokens'):
                count = response.get(key)
                if type(count) is not int or count < 0:
                    setattr(self, key, None)
                    self.errors.append(f'missing_or_invalid_{key}')
                elif getattr(self, key) is not None:
                    setattr(self, key, getattr(self, key) + count)
            decision = response.get('output')
            if isinstance(decision, str):
                decision = loads(decision)
            if not isinstance(decision, dict):
                raise ValueError('Model output must be a JSON object')
            object_hash(decision)
            return decision
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            self.errors.append('model_output_error')
            # If generation failed, token consumption is unknown, never invented as zero.
            if 'response' not in record:
                self.input_tokens = self.output_tokens = None
            return None
        finally:
            record['elapsed_ms'] = (time.perf_counter() - started) * 1000

    def finish(self, verdict=ABSTAIN, evidence=None, ranking=None, reason=''):
        return {
            'case_id': self.case['case_id'], 'method': self.method, 'verdict': verdict,
            'ranked_hypotheses': ranking if ranking is not None else [verdict],
            'evidence_ids': evidence or [], 'reason': reason,
            'trace': self.trace, 'model_trace': self.model_trace,
            'tool_calls': len(self.trace), 'model_calls': len(self.model_trace),
            'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens,
            'elapsed_ms': (time.perf_counter() - self.started) * 1000,
            'summary': self.summary, 'summary_sha256': object_hash(self.summary),
            'input_sha256': object_hash(self.case), 'budget': self.budget,
            'run_errors': self.errors,
        }


def keypoint_anomalies(measurements, cfg):
    anomalies = []
    for camera, stream in measurements.get('cameras', {}).items():
        for joint, stats in stream.get('joints', {}).items():
            valid, confidence = stats.get('valid_fraction'), stats.get('mean_confidence')
            step, usual = stats.get('max_step_px'), stats.get('median_step_px')
            if ((valid is not None and valid < cfg['min_valid_fraction'])
                    or (confidence is not None and confidence < cfg['min_mean_confidence'])
                    or (step is not None and usual is not None and step > cfg['max_step_px']
                        and step > cfg['max_step_ratio'] * max(usual, 1.0))):
                anomalies.append(f'{camera}.{joint}')
    return anomalies


def run_rule(case, tools, settings=None, budget=2, session=None):
    cfg = rule_settings(settings)
    run = session if session is not None else Session(case, tools, 'rule', budget)
    if budget < 1:
        return run.finish(reason='No checks available')
    quality = run.check('inspect_keypoints', {'camera': 'both'})
    if quality['result']['status'] == 'ok':
        bad = keypoint_anomalies(quality['result']['measurements'], cfg)
        if bad:
            return run.finish('keypoint_fault', [quality['id']], reason='Threshold violations: ' + ', '.join(bad))
    if budget < 2:
        return run.finish(evidence=[quality['id']], reason='Insufficient budget for temporal/geometric evidence')
    scan = run.check('scan_frame_offset', {'max_shift_frames': cfg['max_shift_frames']})
    evidence = [quality['id'], scan['id']]
    if quality['result']['status'] != 'ok' or scan['result']['status'] != 'ok':
        return run.finish(evidence=evidence, reason='Check failed or could not disambiguate observations')
    m = scan['result']['measurements']
    zero, best, shift = m['zero_error_px'], m['best_error_px'], m['best_shift_frames']
    gain = zero - best
    if shift != 0 and best <= cfg['epipolar_error_px'] and gain >= cfg['sync_improvement_px'] and gain / max(zero, 1e-12) >= cfg['sync_improvement_fraction']:
        return run.finish('sync_offset', evidence, reason=f'Offset {shift:+d} improves residual from {zero:.6g} to {best:.6g} px')
    if best > cfg['epipolar_error_px']:
        return run.finish('calibration_mismatch', evidence, reason=f'Residual remains {best:.6g} px after offset search')
    if shift == 0 and zero <= cfg['epipolar_error_px']:
        return run.finish('normal', evidence, reason='Keypoint checks and zero-offset geometry pass the frozen thresholds')
    return run.finish(evidence=evidence, reason='No rule has sufficient evidence')


def run_model(case, tools, model, mode='fixed', fixed_order=None, budget=2, session=None):
    if mode not in ('fixed', 'active', 'active_single'):
        raise ValueError('Unknown model mode')
    order = deepcopy(DEFAULT_ORDER if fixed_order is None else fixed_order)
    if len(order) != 2:
        raise ValueError('Fixed order must contain exactly two checks')
    for entry in order:
        validate_check(entry['name'], entry['params'])
    run = session if session is not None else Session(case, tools, mode, budget)
    if mode == 'fixed':
        for entry in order[:budget]:
            run.check(entry['name'], entry['params'])
    for _ in range(budget + 1):
        force = mode == 'fixed' or len(run.trace) >= budget
        decision = run.ask(model, force_submit=force)
        if decision is None:
            return run.finish(reason='Unparseable model output; see model_trace')
        action = decision.get('action')
        if action == 'submit':
            verdict, evidence = decision.get('verdict'), decision.get('evidence_ids')
            ranking = decision.get('ranked_hypotheses')
            ids = {item['id'] for item in run.trace}
            valid = (verdict in VERDICTS and isinstance(evidence, list)
                     and all(isinstance(x, str) and x in ids for x in evidence)
                     and len(set(evidence)) == len(evidence)
                     and isinstance(ranking, list) and bool(ranking)
                     and all(isinstance(x, str) and x in VERDICTS for x in ranking)
                     and ranking[0] == verdict and len(set(ranking)) == len(ranking)
                     and (mode != 'active_single' or len(ranking) == 1)
                     and (verdict == ABSTAIN or bool(evidence)))
            if valid:
                return run.finish(verdict, evidence, ranking, decision.get('reason', ''))
            run.errors.append('invalid_model_submission')
            return run.finish(reason='Invalid verdict, ranking or evidence references; see model_trace')
        if action == 'check' and not force:
            ranking = decision.get('ranked_hypotheses')
            limit = 1 if mode == 'active_single' else 2
            if (not isinstance(ranking, list) or not 1 <= len(ranking) <= limit
                    or any(not isinstance(x, str) or x not in LABELS for x in ranking)
                    or len(set(ranking)) != len(ranking)):
                run.errors.append('invalid_model_hypotheses')
                return run.finish(reason='Every check decision must retain the allowed candidate ranking')
            run.check(decision.get('name'), decision.get('params', {}))
            continue
        run.errors.append('invalid_model_action')
        return run.finish(reason='Model requested an unavailable action; see model_trace')
    return run.finish(reason='Decision loop exhausted')

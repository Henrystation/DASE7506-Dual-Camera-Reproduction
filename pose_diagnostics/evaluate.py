"""Independent scoring: references are joined only after predictions exist."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median

from .baselines import validate_check
from .evaluation_io import (ABSTAIN, LABELS, METHODS, VERDICTS, dump, file_hash,
                            load_cases, load_tools, loads, nonnegative_number,
                            object_hash, read_json, write_jsonl)


def read_lines(path):
    rows, errors = [], []
    with Path(path).open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = loads(line)
                if not isinstance(row, dict):
                    raise ValueError('Expected a JSON object')
                rows.append((line_number, row))
            except (ValueError, TypeError) as exc:
                errors.append({'line': line_number, 'issue': 'unparseable_output', 'detail': str(exc), 'raw': line.rstrip('\n')})
    return rows, errors


def references(path):
    rows, errors = read_lines(path)
    if errors:
        raise ValueError(f'Unparseable reference rows: {errors}')
    result = {}
    for line, row in rows:
        case_id = row.get('case_id')
        if not isinstance(case_id, str) or not case_id or case_id in result:
            raise ValueError(f'Invalid/duplicate reference case_id at line {line}')
        if row.get('label') not in LABELS:
            raise ValueError(f'Invalid reference label at line {line}')
        for key in ('source_clip_id', 'rig_id'):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f'Missing {key} at reference line {line}')
        result[case_id] = row
    if not result:
        raise ValueError('Empty reference set')
    return result


def first_difference(expected, actual, path='$'):
    if type(expected) in (int, float) and type(actual) in (int, float):
        return None if math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-8) else path
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            return path + '.keys'
        for key in expected:
            difference = first_difference(expected[key], actual[key], path + '.' + key)
            if difference:
                return difference
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return path + '.length'
        for i, (left, right) in enumerate(zip(expected, actual)):
            difference = first_difference(left, right, f'{path}[{i}]')
            if difference:
                return difference
        return None
    return None if expected == actual else path


def validate_prediction(prediction, method, budget):
    issues = []
    if prediction.get('method') != method:
        issues.append('method_mismatch')
    verdict = prediction.get('verdict')
    if verdict not in VERDICTS:
        issues.append('invalid_verdict')
    ranking = prediction.get('ranked_hypotheses')
    if (not isinstance(ranking, list) or not ranking
            or any(not isinstance(x, str) or x not in VERDICTS for x in ranking)):
        issues.append('invalid_hypotheses')
    elif ranking[0] != verdict or len(set(ranking)) != len(ranking) or (method == 'active_single' and len(ranking) > 1):
        issues.append('invalid_hypotheses')
    trace = prediction.get('trace')
    if not isinstance(trace, list):
        issues.append('invalid_trace')
        trace = []
    ids = {}
    for entry in trace:
        if not isinstance(entry, dict) or not isinstance(entry.get('id'), str) or not entry['id']:
            issues.append('invalid_trace_entry')
            continue
        if entry['id'] in ids:
            issues.append('duplicate_evidence_id')
        ids[entry['id']] = entry
        try:
            validate_check(entry.get('name'), entry.get('params'))
        except (TypeError, ValueError):
            issues.append('invalid_check')
        result = entry.get('result')
        if not isinstance(result, dict) or result.get('status') not in ('ok', 'insufficient_data', 'error') or not isinstance(result.get('measurements'), dict):
            issues.append('invalid_check_result')
        elif result['status'] == 'error':
            issues.append('tool_error')
    calls = prediction.get('tool_calls')
    if type(calls) is not int or calls < 0 or calls != len(trace):
        issues.append('tool_count_mismatch')
    if len(trace) > budget or (type(calls) is int and calls > budget):
        issues.append('over_budget')
    evidence = prediction.get('evidence_ids')
    if not isinstance(evidence, list) or any(not isinstance(x, str) or x not in ids for x in evidence):
        issues.append('invalid_evidence_reference')
    else:
        if len(set(evidence)) != len(evidence):
            issues.append('duplicate_evidence_reference')
        if verdict != ABSTAIN and not evidence:
            issues.append('missing_evidence')
        for key in evidence:
            result = ids[key].get('result')
            if verdict != ABSTAIN and (not isinstance(result, dict) or result.get('status') != 'ok'):
                issues.append('unusable_evidence')
    for key in ('model_calls', 'input_tokens', 'output_tokens'):
        value = prediction.get(key)
        if type(value) is not int or value < 0:
            issues.append('invalid_' + key)
        elif method == 'rule' and value != 0:
            issues.append('rule_model_usage')
    if 'model_trace' in prediction:
        mt = prediction['model_trace']
        if not isinstance(mt, list) or len(mt) != prediction.get('model_calls'):
            issues.append('model_count_mismatch')
    if not nonnegative_number(prediction.get('elapsed_ms')):
        issues.append('invalid_elapsed_ms')
    if prediction.get('run_errors'):
        issues.append('run_error')
    metadata = prediction.get('model_metadata')
    if method != 'rule' and metadata is not None:
        if not isinstance(metadata, dict) or object_hash(metadata) != prediction.get('model_signature'):
            issues.append('model_metadata_mismatch')
    return sorted(set(issues)), ids


def score(reference_path, prediction_paths, budget=2, manifest_path=None,
          tools=None, development_references=None, formal=False,
          freeze_path=None, run_manifest_path=None):
    if type(budget) is not int or not 0 <= budget <= 2:
        raise ValueError('Invalid protocol budget')
    refs = references(reference_path)
    if not prediction_paths or any(name not in METHODS for name in prediction_paths):
        raise ValueError('At least one known method is required')
    manifest, cases = load_cases(manifest_path) if manifest_path else ({}, {})
    if manifest_path and set(cases) != set(refs):
        raise ValueError('Manifest and reference case IDs differ')
    if tools is not None and not manifest_path:
        raise ValueError('Evidence replay requires the observation manifest')
    audit = {'performed': False}
    formal_artifacts = None
    if development_references:
        dev = references(development_references)
        sources = {r['source_clip_id'] for r in dev.values()} & {r['source_clip_id'] for r in refs.values()}
        dev_rigs = {r['rig_id'] for r in dev.values()}
        unseen_rigs = sorted({r['rig_id'] for r in refs.values()} - dev_rigs)
        audit = {'performed': True, 'source_overlap': sorted(sources), 'unseen_test_rigs': unseen_rigs,
                 'case_id_overlap': sorted(set(dev) & set(refs))}
    if formal:
        counts = Counter(r['label'] for r in refs.values())
        if not manifest_path or manifest.get('status') != 'frozen' or manifest.get('split') != 'test' or manifest.get('kind') != 'synthetic_benchmark':
            raise ValueError('Formal scoring requires a frozen synthetic test manifest')
        if any(not 10 <= counts[label] <= 20 for label in LABELS):
            raise ValueError('Formal test must contain 10-20 cases per class')
        if not audit['performed'] or audit['source_overlap'] or audit['case_id_overlap'] or not audit['unseen_test_rigs']:
            raise ValueError('Formal split audit failed: source groups must be disjoint and test must include an unseen rig')
        if set(prediction_paths) != {'rule', 'fixed', 'active'} or tools is None:
            raise ValueError('Formal scoring requires three main methods and evidence replay')
        if not freeze_path or not run_manifest_path:
            raise ValueError('Formal scoring requires --freeze and --run-manifest provenance')
        from .experiment import validate_configuration
        frozen, run_record = read_json(freeze_path), read_json(run_manifest_path)
        validate_configuration(frozen['configuration'], manifest)
        if frozen.get('purpose') != 'formal' or not frozen.get('code', {}).get('commit') or frozen['code'].get('dirty') is not False:
            raise ValueError('Formal freeze must identify a clean code commit')
        if frozen['manifest']['sha256'] != file_hash(manifest_path) or frozen['tools_sha256'] != file_hash(tools.__file__):
            raise ValueError('Formal data/tools do not match frozen artifacts')
        if (run_record.get('completed') is not True or run_record.get('purpose') != 'formal'
                or run_record.get('freeze_sha256') != file_hash(freeze_path)
                or run_record.get('model_metadata') != frozen['configuration']['model_identity']
                or not nonnegative_number(run_record.get('model_startup_ms'))
                or not nonnegative_number(run_record.get('warmup_elapsed_ms'))
                or not nonnegative_number(run_record.get('model_resources', {}).get('peak_gpu_memory_mb'))):
            raise ValueError('Formal model run did not complete with frozen identity, warmup and resource measurements')
        for method, path in prediction_paths.items():
            if run_record.get('prediction_sha256', {}).get(method) != file_hash(path):
                raise ValueError('Predictions differ from the completed formal run')
        formal_artifacts = {'freeze_sha256': file_hash(freeze_path), 'run_manifest_sha256': file_hash(run_manifest_path),
                            'model_signature': object_hash(frozen['configuration']['model_identity'])}

    all_rows, file_issues, evidence_rows, failures = [], [], [], []
    predictions_by_method, replay_cache = {}, {}
    for method, path in prediction_paths.items():
        parsed, errors = read_lines(path)
        file_issues.extend({'method': method, **e} for e in errors)
        grouped = defaultdict(list)
        for line, pred in parsed:
            case_id = pred.get('case_id')
            if not isinstance(case_id, str) or case_id not in refs:
                file_issues.append({'method': method, 'line': line, 'issue': 'unknown_case_id', 'prediction': pred})
            else:
                grouped[case_id].append((line, pred))
        predictions_by_method[method] = {}
        for case_id, ref in refs.items():
            matches = grouped.get(case_id, [])
            pred = matches[0][1] if len(matches) == 1 else None
            issues, ids = [], {}
            if not matches:
                issues.append('missing_prediction')
            elif len(matches) > 1:
                issues.append('duplicate_prediction')
            else:
                issues, ids = validate_prediction(pred, method, budget)
                predictions_by_method[method][case_id] = pred
                if formal_artifacts:
                    if pred.get('purpose') != 'formal' or pred.get('freeze_sha256') != formal_artifacts['freeze_sha256']:
                        issues.append('formal_provenance_mismatch')
                    if method != 'rule' and pred.get('model_signature') != formal_artifacts['model_signature']:
                        issues.append('formal_model_mismatch')
            if pred is not None and tools is not None:
                case = cases[case_id][1]
                if pred.get('input_sha256') is not None and pred['input_sha256'] != object_hash(case):
                    issues.append('input_hash_mismatch')
                for evidence_id in pred.get('evidence_ids', []) if isinstance(pred.get('evidence_ids'), list) else []:
                    if not isinstance(evidence_id, str) or evidence_id not in ids:
                        continue
                    entry = ids[evidence_id]
                    replay = {'method': method, 'case_id': case_id, 'evidence_id': evidence_id}
                    try:
                        validate_check(entry.get('name'), entry.get('params'))
                        cache_key = (case_id, entry['name'], object_hash(entry['params']))
                        if cache_key not in replay_cache:
                            replay_cache[cache_key] = tools.run_check(deepcopy(case), entry['name'], deepcopy(entry['params']))
                        actual = replay_cache[cache_key]
                        difference = first_difference(entry.get('result'), actual)
                        replay.update({'status': 'match' if difference is None else 'mismatch', 'difference': difference,
                                       'recorded': entry.get('result'), 'recomputed': actual})
                        if difference:
                            issues.append('evidence_replay_mismatch')
                    except Exception as exc:
                        replay.update({'status': 'error', 'detail': f'{type(exc).__name__}: {exc}'})
                        issues.append('evidence_replay_error')
                    evidence_rows.append(replay)
            verdict = pred.get('verdict') if pred else None
            if not isinstance(verdict, str):
                verdict = None
            trace = pred.get('trace') if pred else None
            issues = sorted(set(issues))
            row = {
                'case_id': case_id, 'method': method, 'label': ref['label'], 'verdict': verdict,
                'source_clip_id': ref['source_clip_id'], 'rig_id': ref['rig_id'],
                'correct': not issues and verdict == ref['label'],
                'label_match': verdict == ref['label'], 'abstained': verdict == ABSTAIN,
                'false_positive': ref['label'] == 'normal' and verdict in LABELS[1:],
                'valid': not issues, 'issues': issues,
                'tool_calls': len(trace) if isinstance(trace, list) else None,
                **{k: pred.get(k) if pred else None for k in ('model_calls', 'input_tokens', 'output_tokens', 'elapsed_ms')},
            }
            all_rows.append(row)
            if not row['correct']:
                failures.append({'case_id': case_id, 'method': method, 'reference': ref, 'assessment': row,
                                 'prediction_rows': [{'line': line, 'prediction': value} for line, value in matches]})

    summary = {'denominator': len(refs), 'budget': budget, 'formal': formal,
               'rates_are_fractions': True, 'evidence_replay_performed': tools is not None,
               'split_audit': audit, 'methods': {}, 'paired': {}, 'file_issue_count': len(file_issues),
               'formal_artifacts': formal_artifacts,
               'sources': {'references_sha256': file_hash(reference_path),
                           'prediction_sha256': {m: file_hash(p) for m, p in prediction_paths.items()},
                           'manifest_sha256': file_hash(manifest_path) if manifest_path else None}}
    indexed = {}
    for method in prediction_paths:
        rows = [r for r in all_rows if r['method'] == method]
        indexed[method] = {r['case_id']: r for r in rows}
        normals = [r for r in rows if r['label'] == 'normal']
        elapsed = sorted(r['elapsed_ms'] for r in rows if nonnegative_number(r['elapsed_ms']))
        classes = {}
        for label in LABELS:
            selected = [r for r in rows if r['label'] == label]
            classes[label] = {'n': len(selected), 'correct': sum(r['correct'] for r in selected),
                              'accuracy': sum(r['correct'] for r in selected) / len(selected) if selected else None}
        stats = {'n': len(rows), 'correct': sum(r['correct'] for r in rows),
                 'accuracy': sum(r['correct'] for r in rows) / len(rows), 'per_class': classes,
                 'normal_false_positive_count': sum(r['false_positive'] for r in normals),
                 'normal_false_positive_rate': sum(r['false_positive'] for r in normals) / len(normals) if normals else None,
                 'abstention_count': sum(r['abstained'] for r in rows),
                 'abstention_rate': sum(r['abstained'] for r in rows) / len(rows),
                 'normal_abstention_count': sum(r['abstained'] for r in normals),
                 'invalid_count': sum(not r['valid'] for r in rows),
                 'issue_counts': dict(Counter(issue for r in rows for issue in r['issues'])),
                 'elapsed_ms': {'observed_n': len(elapsed), 'mean': mean(elapsed) if elapsed else None,
                                'median': median(elapsed) if elapsed else None,
                                'p95_nearest_rank': elapsed[math.ceil(0.95 * len(elapsed)) - 1] if elapsed else None}}
        for key in ('tool_calls', 'model_calls', 'input_tokens', 'output_tokens'):
            values = [r[key] for r in rows if type(r[key]) is int and r[key] >= 0]
            stats[key] = {'observed_n': len(values), 'total': sum(values), 'mean': mean(values) if values else None}
        summary['methods'][method] = stats
    for baseline, candidate in combinations(prediction_paths, 2):
        changed = {'newly_correct': [], 'regressed': [], 'both_correct': [], 'both_wrong': []}
        mismatch = []
        for case_id in refs:
            left, right = indexed[baseline][case_id]['correct'], indexed[candidate][case_id]['correct']
            category = 'both_correct' if left and right else 'regressed' if left else 'newly_correct' if right else 'both_wrong'
            changed[category].append(case_id)
            a, b = predictions_by_method[baseline].get(case_id), predictions_by_method[candidate].get(case_id)
            if not a or not b:
                mismatch.append({'case_id': case_id, 'field': 'missing_or_duplicate_prediction'})
                continue
            fields = ['input_sha256', 'summary_sha256', 'tools_sha256', 'budget', 'freeze_sha256']
            if baseline != 'rule' and candidate != 'rule':
                fields.append('model_signature')
            for field in fields:
                if a.get(field) is None or b.get(field) is None or a[field] != b[field]:
                    mismatch.append({'case_id': case_id, 'field': field})
        summary['paired'][f'{baseline}->{candidate}'] = {
            'n': len(refs), **{k: len(v) for k, v in changed.items()}, 'case_ids': changed,
            'comparable': not mismatch, 'comparability_issues': mismatch,
        }
    summary['valid_run'] = not file_issues and all(r['valid'] for r in all_rows) and all(p['comparable'] for p in summary['paired'].values())
    if formal:
        mock = any(not isinstance(p.get('model_metadata'), dict) or p['model_metadata'].get('is_mock', True)
                   for method, predictions in predictions_by_method.items() if method != 'rule' for p in predictions.values())
        summary['valid_run'] = summary['valid_run'] and not mock
        summary['mock_model_detected'] = mock
    return {'summary': summary, 'per_case': all_rows, 'issues': file_issues, 'evidence': evidence_rows, 'failures': failures}


def save_report(out, report):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'summary.json', report['summary'])
    for name in ('per_case', 'issues', 'evidence', 'failures'):
        write_jsonl(out / (name + '.jsonl'), report[name])
    with (out / 'per_case.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report['per_case'][0]))
        writer.writeheader()
        for row in report['per_case']:
            writer.writerow({**row, 'issues': ';'.join(row['issues'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', required=True)
    parser.add_argument('--predictions', action='append', required=True, metavar='METHOD=JSONL')
    parser.add_argument('--out', required=True)
    parser.add_argument('--budget', type=int, default=2)
    parser.add_argument('--manifest')
    parser.add_argument('--tools-file')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--development-references')
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--freeze')
    parser.add_argument('--run-manifest')
    args = parser.parse_args()
    predictions = {}
    for item in args.predictions:
        method, separator, path = item.partition('=')
        if not separator or method in predictions:
            parser.error('Use each METHOD=JSONL exactly once')
        predictions[method] = path
    try:
        report = score(args.references, predictions, args.budget, args.manifest,
                       load_tools(args.tools_file) if args.replay else None,
                       args.development_references, args.formal, args.freeze, args.run_manifest)
        save_report(args.out, report)
    except (ValueError, OSError, KeyError) as exc:
        dump(Path(args.out) / 'evaluation_error.json', {'error': f'{type(exc).__name__}: {exc}'})
        parser.exit(2, f'{exc}\n')
    print(json.dumps({'summary': str(Path(args.out) / 'summary.json'), 'valid_run': report['summary']['valid_run']}))
    if not report['summary']['valid_run']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

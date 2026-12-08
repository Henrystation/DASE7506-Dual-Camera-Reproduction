"""Freeze an evaluation configuration and run predictions without references."""
import argparse
from copy import deepcopy
import datetime
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from .baselines import DEFAULT_ORDER, Session, rule_settings, run_model, run_rule, validate_check
from .evaluation_io import (ABSTAIN, METHODS, dump, file_hash, load_cases, load_tools,
                            object_hash, read_json)


def adapter_factory(name):
    module_name, separator, attribute = name.partition(':')
    if not separator:
        raise ValueError('Model adapter must use module:factory notation')
    module = importlib.import_module(module_name)
    return getattr(module, attribute), Path(module.__file__).resolve()


def relative(path, directory):
    return os.path.relpath(Path(path).resolve(), Path(directory).resolve()).replace('\\', '/')


def git_info():
    root = Path(__file__).resolve().parent.parent
    def git(*args):
        result = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    try:
        return {'commit': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
                'dirty': bool(git('status', '--porcelain'))}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'branch': None, 'dirty': None}


def validate_configuration(config, manifest):
    if config.get('budget') != 2 or type(config.get('budget')) is not int:
        raise ValueError('All comparison methods must use the protocol budget of 2')
    methods = config.get('methods')
    if not isinstance(methods, list) or not methods or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods):
        raise ValueError('Invalid method list')
    if 'active_single' in methods and manifest.get('split') not in ('development', 'validation'):
        raise ValueError('active_single is restricted to development/validation')
    rule_settings(config.get('rule'))
    order = config.get('fixed_order', DEFAULT_ORDER)
    if not isinstance(order, list) or len(order) != 2:
        raise ValueError('Exactly two fixed checks are required')
    for entry in order:
        validate_check(entry['name'], entry['params'])
    identity = config.get('model_identity', {})
    required = ('model_id', 'revision', 'quantization', 'backend', 'device', 'generation', 'is_mock', 'is_local')
    if any(k not in identity for k in required):
        raise ValueError('Incomplete model identity/generation settings')
    generation = identity['generation']
    if (not isinstance(generation, dict) or type(generation.get('max_new_tokens')) is not int
            or generation['max_new_tokens'] <= 0 or 'seed' not in generation or 'temperature' not in generation):
        raise ValueError('Generation must pin max_new_tokens, seed and temperature')
    purpose = config.get('purpose')
    if purpose not in ('integration', 'formal'):
        raise ValueError('purpose must be integration or formal')
    if purpose == 'formal':
        if identity['is_mock'] is not False or identity['is_local'] is not True:
            raise ValueError('Formal experiments require a real local open-weight model; mocks are forbidden')
        if identity['revision'] in ('main', 'master', 'latest', '') or not config.get('weight_files'):
            raise ValueError('Formal experiments require a pinned weight revision and weight file hashes')
        if set(methods) != {'rule', 'fixed', 'active'}:
            raise ValueError('Formal test requires rule, fixed and active')
        if manifest.get('status') != 'frozen' or manifest.get('kind') != 'synthetic_benchmark' or manifest.get('split') != 'test' or not manifest.get('data_version'):
            raise ValueError('Formal experiments require the data team frozen synthetic test manifest')
        if not 40 <= len(manifest.get('cases', [])) <= 80:
            raise ValueError('Formal test requires 40-80 cases; class counts are checked independently during scoring')
        if not config.get('development_selection_file'):
            raise ValueError('Formal experiments require the frozen development selection record')


def freeze(config_path, manifest_path, tools_file, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to replace frozen configuration: {output}')
    config_path = Path(config_path).resolve()
    config, (manifest, cases) = read_json(config_path), load_cases(manifest_path)
    validate_configuration(config, manifest)
    factory, adapter_file = adapter_factory(config['model_adapter'])
    tools = load_tools(tools_file)
    tools_path = Path(tools.__file__).resolve()
    provenance = git_info()
    if config['purpose'] == 'formal' and (not provenance['commit'] or provenance['dirty']):
        raise ValueError('Commit the experiment code before freezing a formal run')
    dependency_paths = set(Path(__file__).resolve().parent.glob('*.py')) | {adapter_file, tools_path}
    dependencies = [{'path': relative(path, output.parent), 'sha256': file_hash(path)} for path in sorted(dependency_paths)]
    weights = []
    for entry in config.get('weight_files', []):
        path = (config_path.parent / entry['path']).resolve()
        if file_hash(path) != entry['sha256']:
            raise ValueError('Weight file checksum mismatch')
        weights.append({'path': relative(path, output.parent), 'sha256': entry['sha256']})
    selection_record = None
    if config.get('development_selection_file'):
        path = (config_path.parent / config['development_selection_file']).resolve()
        selected = read_json(path)
        if selected.get('split') not in ('development', 'validation') or selected.get('rule') != rule_settings(config.get('rule')) or selected.get('fixed_order') != config.get('fixed_order', DEFAULT_ORDER):
            raise ValueError('Development selection does not match the frozen rules/order')
        if not selected.get('data_version') or not selected.get('selection_evidence'):
            raise ValueError('Development selection requires data version and selection evidence')
        selection_record = {'path': relative(path, output.parent), 'sha256': file_hash(path)}
    frozen = {
        'schema_version': 1, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'purpose': config['purpose'], 'code': provenance, 'configuration': config,
        'config_file': {'path': relative(config_path, output.parent), 'sha256': file_hash(config_path)},
        'manifest': {'path': relative(manifest_path, output.parent), 'sha256': file_hash(manifest_path)},
        'tools_file': relative(tools_path, output.parent), 'tools_sha256': file_hash(tools_path),
        'dependencies': dependencies, 'weight_files': weights, 'development_selection': selection_record,
        'case_ids': list(cases), 'model_signature': object_hash(config['model_identity']),
    }
    dump(output, frozen)
    return frozen


def verify_frozen(path):
    path = Path(path).resolve()
    frozen = read_json(path)
    if frozen.get('schema_version') != 1:
        raise ValueError('Unknown freeze schema')
    records = [frozen['config_file'], frozen['manifest'], *frozen['dependencies'], *frozen['weight_files']]
    if frozen.get('development_selection'):
        records.append(frozen['development_selection'])
    for entry in records:
        file = (path.parent / entry['path']).resolve()
        if file_hash(file) != entry['sha256']:
            raise ValueError(f'Frozen artifact changed: {file}')
    if read_json(path.parent / frozen['config_file']['path']) != frozen['configuration']:
        raise ValueError('Embedded configuration differs from frozen source')
    manifest_path = (path.parent / frozen['manifest']['path']).resolve()
    manifest, cases = load_cases(manifest_path)
    validate_configuration(frozen['configuration'], manifest)
    if list(cases) != frozen['case_ids'] or frozen['purpose'] != frozen['configuration']['purpose']:
        raise ValueError('Freeze manifest/configuration mismatch')
    if object_hash(frozen['configuration']['model_identity']) != frozen['model_signature']:
        raise ValueError('Frozen model identity mismatch')
    tools_path = (path.parent / frozen['tools_file']).resolve()
    if file_hash(tools_path) != frozen['tools_sha256']:
        raise ValueError('Tools changed after freeze')
    if frozen['purpose'] == 'formal':
        current = git_info()
        if current['commit'] != frozen['code']['commit'] or current['dirty']:
            raise ValueError('Formal run requires the frozen clean code commit')
    return frozen, cases, tools_path


def run(freeze_path, output):
    frozen, cases, tools_path = verify_frozen(freeze_path)
    config, output = frozen['configuration'], Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Run output must be new or empty; prior predictions are preserved')
    output.mkdir(parents=True, exist_ok=True)
    tools = load_tools(tools_path)
    factory, _ = adapter_factory(config['model_adapter'])
    started = time.perf_counter()
    model = factory(deepcopy(config))
    startup_ms = (time.perf_counter() - started) * 1000
    if model.metadata != config['model_identity']:
        raise ValueError('Loaded model metadata differs from the frozen identity')
    model_signature = object_hash(model.metadata)
    metadata = {'purpose': config['purpose'], 'freeze_sha256': file_hash(freeze_path),
                'code': frozen['code'], 'tools_sha256': frozen['tools_sha256'],
                'model_metadata': deepcopy(model.metadata), 'model_startup_ms': startup_ms,
                'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                'processor': platform.processor(), 'logical_cpus': os.cpu_count()},
                'latency_definition': 'per-case controller wall time, including summary/checks/model calls; excludes model load, warmup and JSONL writes',
                'methods': config['methods'], 'case_count': len(cases), 'completed': False}
    dump(output / 'run_manifest.json', metadata)
    first = next(iter(cases.values()))[1]
    if config.get('warmup', True):
        warmup = run_model(first, tools, model, 'fixed', config.get('fixed_order'), config['budget'])
        dump(output / 'warmup.json', warmup)
        metadata['warmup_elapsed_ms'] = warmup['elapsed_ms']
        if warmup['run_errors']:
            raise ValueError('Model warmup failed; see warmup.json')
    else:
        metadata['warmup_elapsed_ms'] = None
        if config['purpose'] == 'formal':
            raise ValueError('Formal runs require model warmup')
    handles = {}
    try:
        for method in config['methods']:
            handles[method] = (output / f'{method}.jsonl').open('x', encoding='utf-8', newline='\n')
        for case_id, (_, case) in cases.items():
            for method in config['methods']:
                case_started = time.perf_counter()
                session = None
                try:
                    if object_hash(model.metadata) != model_signature:
                        raise ValueError('Model identity changed during the experiment')
                    session = Session(case, tools, method, config['budget'])
                    if method == 'rule':
                        prediction = run_rule(case, tools, config.get('rule'), config['budget'], session=session)
                    else:
                        prediction = run_model(case, tools, model, method, config.get('fixed_order'), config['budget'], session=session)
                    json.dumps(prediction, allow_nan=False)
                except Exception as exc:
                    if session is not None:
                        session.errors.append(f'{type(exc).__name__}: {exc}')
                        prediction = session.finish(reason='Controller failure; partial attempts preserved')
                    else:
                        prediction = {'case_id': case_id, 'method': method, 'verdict': ABSTAIN,
                                      'ranked_hypotheses': [ABSTAIN], 'evidence_ids': [], 'trace': [],
                                      'tool_calls': 0, 'model_calls': None, 'input_tokens': None, 'output_tokens': None,
                                      'elapsed_ms': (time.perf_counter() - case_started) * 1000,
                                      'run_errors': [f'{type(exc).__name__}: {exc}'], 'budget': config['budget'],
                                      'input_sha256': object_hash(case)}
                prediction.update({'purpose': config['purpose'], 'freeze_sha256': metadata['freeze_sha256'],
                                   'tools_sha256': frozen['tools_sha256'],
                                   'model_signature': model_signature if method != 'rule' else None,
                                   'model_metadata': deepcopy(model.metadata) if method != 'rule' else None})
                handles[method].write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + '\n')
                handles[method].flush()
        resources = model.resource_usage() if hasattr(model, 'resource_usage') else {'peak_gpu_memory_mb': None, 'measurement': 'not_reported_by_adapter'}
        metadata['model_resources'] = resources
        metadata['completed'] = True
        from .evaluation_io import nonnegative_number
        if config['purpose'] == 'formal' and not nonnegative_number(resources.get('peak_gpu_memory_mb')):
            metadata['completed'] = False
            raise ValueError('Formal model adapter must report measured peak GPU memory (0 for CPU backend)')
    finally:
        for handle in handles.values():
            handle.close()
        metadata['prediction_sha256'] = {method: file_hash(output / f'{method}.jsonl') for method in handles}
        dump(output / 'run_manifest.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze_parser = sub.add_parser('freeze')
    freeze_parser.add_argument('--config', required=True)
    freeze_parser.add_argument('--manifest', required=True)
    freeze_parser.add_argument('--tools-file')
    freeze_parser.add_argument('--out', required=True)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--freeze', required=True)
    run_parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'freeze':
            freeze(args.config, args.manifest, args.tools_file, args.out)
        else:
            run(args.freeze, args.out)
    except (ValueError, OSError, KeyError, ImportError, AttributeError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')
    print(json.dumps({'command': args.command, 'output': str(Path(args.out).resolve())}))


if __name__ == '__main__':
    main()

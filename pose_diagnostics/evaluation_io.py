"""Small, standard-library helpers shared by the evaluation entry points."""
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path

LABELS = ('normal', 'sync_offset', 'calibration_mismatch', 'keypoint_fault')
ABSTAIN = 'insufficient_evidence'
VERDICTS = LABELS + (ABSTAIN,)
METHODS = ('rule', 'fixed', 'active', 'active_single')
CHECKS = ('scan_frame_offset', 'check_calibration', 'inspect_keypoints')


def reject_constant(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def loads(text):
    return json.loads(text, parse_constant=reject_constant)


def read_json(path):
    return loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def nonnegative_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def load_tools(path=None):
    if path is None:
        return importlib.import_module('pose_diagnostics.tools')
    spec = importlib.util.spec_from_file_location('evaluation_tools_provider', Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('summarize', 'run_check'):
        if not callable(getattr(module, name, None)):
            raise ValueError(f'Tools provider lacks {name}')
    return module


def load_cases(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    entries = manifest.get('cases')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest must contain a nonempty cases list')
    found = {}
    for entry in entries:
        case_id = entry.get('case_id')
        if not isinstance(case_id, str) or not case_id or case_id in found:
            raise ValueError(f'Invalid/duplicate manifest case_id: {case_id!r}')
        path = (manifest_path.parent / entry['path']).resolve()
        if not isinstance(entry.get('sha256'), str) or file_hash(path) != entry['sha256']:
            raise ValueError(f'Case hash mismatch: {case_id}')
        case = read_json(path)
        if case.get('case_id') != case_id or case.get('schema_version') != 1:
            raise ValueError(f'Invalid case identity/schema: {case_id}')
        # The inference entry point only accepts the observation schema.
        if set(case) != {'schema_version', 'case_id', 'cameras', 'streams'}:
            raise ValueError(f'Unexpected fields in inference input: {case_id}')
        found[case_id] = (path, case)
    return manifest, found

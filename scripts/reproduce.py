"""Replay the evidence cited by one saved, offline diagnosis."""

import argparse
import copy
import hashlib
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"normal", "sync_offset", "calibration_mismatch", "keypoint_fault"}
MISSING = object()


def finite_json(value):
    raise ValueError(f"non-finite JSON number: {value}")


def records(path):
    """Read protocol JSONL, also allowing one pretty-printed JSON object."""
    content = path.read_text(encoding="utf-8-sig")
    try:
        single = json.loads(content, parse_constant=finite_json)
    except json.JSONDecodeError:
        for line_no, line in enumerate(content.splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line, parse_constant=finite_json)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                yield row
    else:
        if not isinstance(single, dict):
            raise ValueError(f"{path}: expected a JSON object or JSONL records")
        yield single


def select_record(path, case_id, method=None):
    rows = [r for r in records(path) if r.get("case_id") == case_id
            and (method is None or r.get("method") == method)]
    if len(rows) != 1:
        raise ValueError(f"{path}: {len(rows)} rows for {case_id!r}, method={method!r}; "
                         "select one method and check for missing or duplicate rows")
    return rows[0]


def file_identity(path):
    return {"path": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_case(path):
    raw = path.read_bytes()
    case = json.loads(raw.decode("utf-8-sig"), parse_constant=finite_json)
    if not isinstance(case, dict) or not isinstance(case.get("case_id"), str) or not case["case_id"]:
        raise ValueError("case is missing its case_id")
    return case, {"path": path.as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}


def verify_sources(pred, case, input_file_sha256=None, tools_sha256=None, config_sha256=None):
    """Check every digest recorded by the predictor, using its original serialization."""
    canonical = json.dumps(case, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    sources = {
        "input": {"input_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                  "input_file_sha256": input_file_sha256},
        "tools": {"tools_sha256": tools_sha256},
        "configuration": {"configuration_sha256": config_sha256, "freeze_sha256": config_sha256},
    }
    checks, unrecorded = {}, []
    for source, fields in sources.items():
        recorded = [key for key in fields if pred.get(key) is not None]
        if not recorded:
            unrecorded.append(source)
        for key in recorded:
            expected, actual = pred[key], fields[key]
            if (not isinstance(expected, str) or len(expected) != 64
                    or any(c not in "0123456789abcdefABCDEF" for c in expected)):
                status = "mismatch"
            elif actual is None:
                status = "unavailable"
            else:
                status = "match" if expected.lower() == actual else "mismatch"
            checks[key] = {"expected": expected, "actual": actual, "status": status}
    statuses = {item["status"] for item in checks.values()}
    if "mismatch" in statuses:
        status = "mismatch"
    elif "unavailable" in statuses:
        status = "unavailable"
    else:
        status = "unverified" if unrecorded else "verified"
    return {"status": status, "checks": checks, "unrecorded": unrecorded}


def git_output(directory, *args):
    try:
        proc = subprocess.run(["git", "-C", str(directory), *args],
                              capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout.strip()


def file_state(root, path):
    status = git_output(root, "status", "--porcelain", "--ignored", "--", path)
    if status is None:
        return "unknown"
    if status.startswith(("??", "!!")):
        return "untracked"
    return "modified" if status else "clean"


def differences(saved, replayed, atol, rtol, path="$"):
    """Compare JSON structurally. A missing key, a null and a bool stay distinct."""
    if isinstance(saved, dict) and isinstance(replayed, dict):
        for key in sorted(saved.keys() | replayed.keys()):
            yield from differences(saved.get(key, MISSING), replayed.get(key, MISSING),
                                   atol, rtol, f"{path}.{key}")
        return
    if isinstance(saved, list) and isinstance(replayed, list):
        for i in range(max(len(saved), len(replayed))):
            a = saved[i] if i < len(saved) else MISSING
            b = replayed[i] if i < len(replayed) else MISSING
            yield from differences(a, b, atol, rtol, f"{path}[{i}]")
        return
    if type(saved) in (float, int) and type(replayed) in (float, int):
        equal = (saved == replayed if type(saved) is type(replayed) is int
                 else math.isclose(saved, replayed, abs_tol=atol, rel_tol=rtol))
    else:
        equal = type(saved) is type(replayed) and saved == replayed
    if not equal:
        change = {"path": path}
        if saved is not MISSING:
            change["saved"] = saved
        if replayed is not MISSING:
            change["replayed"] = replayed
        yield change


def audit(case, pred, run_check, atol, rtol, *, provenance=None):
    if provenance is None:
        provenance = verify_sources(pred, case)
    report = {"case_id": case["case_id"], "method": pred.get("method"), "verdict": pred.get("verdict"),
              "evidence_ids": pred.get("evidence_ids"), "tool_calls": pred.get("tool_calls"),
              "provenance": provenance}
    if provenance["status"] == "mismatch":
        return {**report, "outcome": "source_mismatch", "measurement_outcome": "not_run",
                "issues": ["source digest mismatch"], "checks": []}
    issues, checks = [], []
    trace, citations = pred.get("trace"), pred.get("evidence_ids")
    if not isinstance(trace, list) or not isinstance(citations, list):
        raise ValueError("trace and evidence_ids must be lists")
    calls = pred.get("tool_calls")
    if type(calls) is not int or calls != len(trace):
        issues.append(f"tool_calls={calls!r}, trace contains {len(trace)} entries")
    if len(trace) > 2 or (type(calls) is int and calls > 2):
        issues.append("two-check budget exceeded")
    if not isinstance(pred.get("method"), str) or not pred["method"]:
        issues.append("missing method")
    if not isinstance(pred.get("verdict"), str) or pred["verdict"] not in LABELS | {"insufficient_evidence"}:
        issues.append("unknown or missing verdict")
    by_id = {}
    for step in trace:
        step_id = step.get("id") if isinstance(step, dict) else None
        if not isinstance(step_id, str) or not step_id:
            issues.append("trace entry without a valid id")
        elif step_id in by_id:
            issues.append(f"ambiguous trace id: {step_id}")
            by_id[step_id] = None
        else:
            by_id[step_id] = step
    seen = set()
    for key in citations:
        if not isinstance(key, str) or not key:
            issues.append("invalid evidence id")
        elif key in seen:
            issues.append(f"duplicate evidence id: {key}")
        elif by_id.get(key) is None:
            issues.append(f"unresolvable evidence id: {key}")
        else:
            seen.add(key)
    # Keep execution order from the trace even when the verdict lists citations
    # in a different order. Each input is isolated from mutation by a tool.
    for key, step in by_id.items():
        if key not in seen:
            continue
        name, params, saved = step.get("name"), step.get("params"), step.get("result")
        check = {"id": key, "name": name, "params": params, "saved": saved}
        checks.append(check)
        if not isinstance(name, str) or not isinstance(params, dict):
            check.update(outcome="invalid_record", error="invalid tool name or parameters")
            continue
        try:
            result = run_check(copy.deepcopy(case), name, copy.deepcopy(params))
            # Normalise JSON-compatible results (e.g. tuples) exactly as a saved
            # trace would, and reject non-finite readings before comparison.
            result = json.loads(json.dumps(result, allow_nan=False))
            if not valid_result(result):
                raise ValueError("tool returned an invalid status or measurements")
        except Exception as exc:  # Preserve errors per cited check in the audit.
            check.update(outcome="tool_error", error=f"{type(exc).__name__}: {exc}")
            continue
        check["replayed"] = result
        if not valid_result(saved):
            check.update(outcome="invalid_record", error="saved result lacks a protocol status or measurements")
            continue
        delta = list(differences({k: saved[k] for k in ("status", "measurements")},
                                 {k: result[k] for k in ("status", "measurements")},
                                 atol, rtol))
        check.update(outcome="different" if delta else "match", differences=delta)
    outcome = "match"
    if issues or any(c["outcome"] != "match" for c in checks):
        outcome = "failed"
    elif not checks:
        outcome = "no_evidence"
    report.update(trace_length=len(trace), measurement_outcome=outcome, checks=checks, issues=issues)
    if provenance["status"] == "unavailable":
        outcome = "source_unavailable"
    elif outcome == "match" and provenance["status"] == "unverified":
        outcome = "match_unverified"
        report["message"] = "测量一致，来源未核验"
    return {**report, "outcome": outcome}


def valid_result(value):
    return (isinstance(value, dict) and value.get("status") in ("ok", "insufficient_data")
            and isinstance(value.get("measurements"), dict))


def load_tool(tool_root=None):
    root = (tool_root or ROOT).resolve()
    if not (root / "pose_diagnostics" / "tools.py").is_file():
        raise ValueError(f"missing {root / 'pose_diagnostics' / 'tools.py'}; "
                         "use --tool-root with the pinned tools checkout")
    sys.path.insert(0, str(root))
    from pose_diagnostics.tools import run_check
    return run_check, root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--method", help="required if more than one prediction matches")
    parser.add_argument("--references", type=Path, help="optional labels for post-hoc scoring")
    parser.add_argument("--config", type=Path, help="original configuration or freeze file hashed by the predictor")
    parser.add_argument("--tool-root", type=Path, help="checkout containing pose_diagnostics/tools.py")
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if not all(math.isfinite(n) and n >= 0 for n in (args.atol, args.rtol)):
            raise ValueError("tolerances must be nonnegative and finite")
        case, case_file = read_case(args.case)
        pred = select_record(args.predictions, case["case_id"], args.method)
        root = (args.tool_root or ROOT).resolve()
        tool_file = root / "pose_diagnostics" / "tools.py"
        identity = file_identity(tool_file)
        identity["path"] = tool_file.relative_to(root).as_posix()
        config = file_identity(args.config) if args.config else None
        provenance = verify_sources(pred, case, case_file["sha256"], identity["sha256"],
                                    config["sha256"] if config else None)
        run_check = None
        if provenance["status"] != "mismatch":
            run_check, _ = load_tool(root)
            if Path(inspect.getfile(run_check)).resolve() != tool_file.resolve():
                raise ValueError("loaded run_check does not come from the specified tools.py")
        report = audit(case, pred, run_check, args.atol, args.rtol, provenance=provenance)
        report.update(backend="pose_diagnostics.tools.run_check", tool_revision=git_output(root, "rev-parse", "HEAD"),
                      tool_source=identity, tool_file_state=file_state(root, identity["path"]),
                      auditor_revision=git_output(ROOT, "rev-parse", "HEAD"),
                      auditor_file_state=file_state(ROOT, "scripts/reproduce.py"), atol=args.atol, rtol=args.rtol,
                      case=case_file, predictions=file_identity(args.predictions))
        if config:
            report["config"] = config
        if args.references:
            ref = select_record(args.references, case["case_id"])
            if ref.get("label") not in LABELS:
                raise ValueError("unknown or missing reference label")
            report.update(reference=ref["label"], correct=pred.get("verdict") == ref["label"],
                          references=file_identity(args.references))
        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8", newline="\n")
        else:
            print(rendered, end="")
        if report.get("message"):
            print(report["message"], file=sys.stderr)
        for key, check in provenance["checks"].items():
            if check["status"] != "match":
                print(f"reproduce: {key} {check['status']}: expected {check['expected']}, "
                      f"actual {check['actual']}", file=sys.stderr)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"reproduce: {exc}\n")
    return 0 if report["outcome"] in ("match", "match_unverified") else 1


if __name__ == "__main__":
    raise SystemExit(main())

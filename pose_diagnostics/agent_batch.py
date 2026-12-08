"""Run shared-model comparisons on an observation-only manifest, without labels."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time

from .agent import (ABSTAIN, DEFAULT_ORDER, file_hash, json_text, load_tools,
                    object_hash, read_json, run_agent, validate_case)
from .local_model import create_model
from .evidence import CONTROLLER_VERSION, settings


def load_cases(path):
    path = Path(path).resolve()
    manifest = read_json(path)
    if manifest.get("schema_version") != 1 or not manifest.get("data_version"):
        raise ValueError("Manifest requires schema_version=1 and data_version")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("Manifest requires cases")
    cases, ids = [], set()
    for entry in manifest["cases"]:
        if set(entry) != {"case_id", "path", "sha256"}:
            raise ValueError("Manifest case entries may only contain ID, path and checksum")
        case_path = (path.parent / entry["path"]).resolve()
        if not case_path.is_relative_to(path.parent):
            raise ValueError("Case path escapes the manifest directory")
        if file_hash(case_path) != entry["sha256"]:
            raise ValueError(f"Input checksum mismatch: {case_path}")
        case = read_json(case_path)
        validate_case(case)
        if case["case_id"] != entry["case_id"] or case["case_id"] in ids:
            raise ValueError("Duplicate or mismatched case_id")
        ids.add(case["case_id"])
        cases.append((entry, case))
    return manifest, cases


def dump(path, value):
    Path(path).write_text(json_text(value) + "\n", encoding="utf-8", newline="\n")


def git_info():
    root = Path(__file__).resolve().parent.parent
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_batch(manifest_path, model_config, tools_file, out, modes=("active", "fixed", "active_single"),
              budget=2, fixed_order=None):
    if len(set(modes)) != len(modes) or not modes or any(m not in ("active", "fixed", "active_single") for m in modes):
        raise ValueError("Invalid or duplicate modes")
    if type(budget) is not int or not 0 <= budget <= 2:
        raise ValueError("budget must be an integer in [0, 2]")
    manifest, cases = load_cases(manifest_path)
    if "active_single" in modes and manifest.get("split") not in ("development", "validation"):
        raise ValueError("active_single is restricted to development/validation")
    tools = load_tools(tools_file)
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    config = "mock" if model_config == "mock" else read_json(model_config)
    source_paths = [Path(__file__), *(Path(__file__).with_name(n) for n in ("agent.py", "local_model.py", "evidence.py"))]
    frozen = {"created_utc": datetime.now(timezone.utc).isoformat(), "code": git_info(),
              "source_sha256": {p.name: file_hash(p) for p in source_paths},
              "tools_sha256": file_hash(tools.__file__), "manifest_sha256": file_hash(manifest_path),
              "data_version": manifest["data_version"], "split": manifest.get("split"),
              "case_ids": [case["case_id"] for _, case in cases], "model_config": config,
              "modes": list(modes), "budget": budget, "fixed_order": fixed_order or DEFAULT_ORDER,
              "controller_version": CONTROLLER_VERSION,
              "controller_settings": settings(config.get("controller_settings") if isinstance(config, dict) else None),
              "purpose": "development_integration", "references_read": False}
    dump(out / "configuration.json", frozen)
    manifest_record = {"completed": False, "case_count": len(cases), "modes": list(modes),
                       "configuration_sha256": file_hash(out / "configuration.json"), "completed_predictions": 0}
    dump(out / "run_manifest.json", manifest_record)
    handles = {}
    model = None
    try:
        tick = time.perf_counter()
        model = create_model(config, log_dir=out / "runtime")
        manifest_record["adapter_startup_ms"] = (time.perf_counter() - tick) * 1000
        manifest_record["model_metadata"] = deepcopy(model.metadata)
        manifest_record["warmup"] = model.warmup()
        for mode in modes:
            handles[mode] = (out / f"{mode}.jsonl").open("x", encoding="utf-8", newline="\n")
        for entry, case in cases:
            for mode in modes:
                tick = time.perf_counter()
                try:
                    prediction = run_agent(case, model, tools, mode, budget, fixed_order)
                except Exception as exc:
                    # Retain every input in the denominator on summary/input failures.
                    prediction = {"case_id": case["case_id"], "method": mode, "verdict": ABSTAIN,
                                  "ranked_hypotheses": [ABSTAIN], "evidence_ids": [], "trace": [], "model_trace": [],
                                  "tool_calls": 0, "model_calls": 0, "input_tokens": None, "output_tokens": None,
                                  "elapsed_ms": (time.perf_counter() - tick) * 1000, "budget": budget,
                                  "run_errors": [f"{type(exc).__name__}: {exc}"], "input_sha256": object_hash(case),
                                  "model_metadata": deepcopy(model.metadata)}
                prediction.update({"input_file_sha256": entry["sha256"], "data_version": manifest["data_version"],
                                   "tools_sha256": frozen["tools_sha256"],
                                   "model_signature": object_hash(model.metadata), "purpose": "integration",
                                   "configuration_sha256": manifest_record["configuration_sha256"],
                                   "freeze_sha256": manifest_record["configuration_sha256"]})
                handles[mode].write(json_text(prediction) + "\n")
                handles[mode].flush()
                manifest_record["completed_predictions"] += 1
                dump(out / "run_manifest.json", manifest_record)
                print(json_text({"case_id": case["case_id"], "method": mode, "verdict": prediction["verdict"],
                                 "tool_calls": prediction["tool_calls"], "elapsed_ms": prediction["elapsed_ms"],
                                 "run_errors": prediction["run_errors"]}), flush=True)
        manifest_record["completed"] = True
    except BaseException as exc:
        manifest_record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for handle in handles.values():
            handle.close()
        if model is not None:
            manifest_record["model_resources"] = model.resource_usage()
            model.close()
        manifest_record["prediction_sha256"] = {mode: file_hash(out / f"{mode}.jsonl") for mode in handles}
        dump(out / "run_manifest.json", manifest_record)
    return manifest_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tools-file")
    parser.add_argument("--modes", nargs="+", default=["active", "fixed", "active_single"])
    parser.add_argument("--budget", type=int, choices=range(3), default=2)
    parser.add_argument("--fixed-order", help="JSON file containing exactly two check entries")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        run_batch(args.manifest, args.model, args.tools_file, args.out, args.modes, args.budget,
                  read_json(args.fixed_order) if args.fixed_order else None)
    except (ValueError, OSError, ImportError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()

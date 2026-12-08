"""Verify the archived holdout results or run a new frozen local inference."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pose_diagnostics import evaluate, experiment
from pose_diagnostics.evaluation_bridge import install
from pose_diagnostics.evaluation_io import (
    dump, file_hash, load_cases, load_tools, object_hash, read_json, write_jsonl,
)

METHODS = ("rule", "fixed", "active")
MANIFEST = ROOT / "data/test/observations/manifest.json"
REFERENCES = ROOT / "data/test/scoring/references.jsonl"
DEVELOPMENT = (ROOT / "data/development/references.jsonl",
               ROOT / "data/development-extra/references.jsonl")
ARCHIVE = ROOT / "evidence/formal"
TOOLS = ROOT / "pose_diagnostics/tools.py"
CONFIG = ROOT / "config/formal.json"
SELECTION = ROOT / "config/selection.json"
WINDOWS_SERVER_SHA256 = "a41e1f09439d7ccdd5f43acd53aa410eedadf17961765fb11a145242759a8167"
WEIGHT_NAME = "Qwen3.5-9B-Q4_K_M.gguf"
WEIGHT_SIZE = 5_627_044_256
EXPECTED_ACCURACY = {"rule": 34, "fixed": 32, "active": 34}
EXPECTED_REPLAYS = 224


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    records, issues = evaluate.read_lines(path)
    require(not issues, f"Invalid JSONL in {path.name}")
    return [row for _, row in records]


def verify_frozen_source():
    for relative, expected in read_json(ROOT / "config/original-source-sha256.json").items():
        require(file_hash(ROOT / relative) == expected, f"Frozen code checksum mismatch: {relative}")


def verify_manifest():
    inventory = read_json(ROOT / "evidence/sha256.json")
    require(inventory.get("schema_version") == 1, "Unknown package inventory version")
    index = inventory["sha256"]
    required = {
        *(p.relative_to(ROOT).as_posix() for p in (*DEVELOPMENT, MANIFEST, REFERENCES)),
        "evidence/formal/provenance.json", "evidence/formal/scores/summary.json",
        "evidence/formal/scores/evidence.jsonl",
        *(f"evidence/formal/predictions/{method}.jsonl" for method in METHODS),
    }
    require(required.issubset(index), "Package inventory omits required replay inputs")
    for relative, expected in index.items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT) and relative.startswith(("data/", "evidence/")),
                f"Unsafe package inventory path: {relative}")
        require(file_hash(path) == expected, f"Package checksum mismatch: {relative}")
    verify_frozen_source()
    return len(index)


def outputs(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), "Use a new or empty output directory")
    return destination


def development_references(path):
    rows = [record for original in DEVELOPMENT for record in jsonl(original)]
    require(len(rows) == 16 and len({row["case_id"] for row in rows}) == 16,
            "Expected two development sets with 16 distinct rows")
    write_jsonl(path, rows)
    return path


def paired_checks(predictions):
    def steps(row):
        return [(entry["name"], entry["params"]) for entry in row["trace"]]

    counts = Counter()
    for case_id, row in predictions["fixed"].items():
        fixed, active = steps(row), steps(predictions["active"][case_id])
        if len(fixed) == len(active) == 2:
            counts["both_ran_two"] += 1
            counts["same_second" if fixed[1] == active[1] else "different_second"] += 1
        elif len(fixed) == 2 and len(active) == 1 and active[0] == fixed[0]:
            counts["one_check_with_same_first_as_fixed"] += 1
    return dict(sorted(counts.items()))


def verify_archive(prediction_paths, provenance, archived):
    original = provenance["original_run"]
    config = read_json(CONFIG)
    require(provenance.get("schema_version") == 1, "Unknown portable provenance version")
    require(original["code"].get("dirty") is False and original["code"].get("commit"),
            "The archived run must identify a clean frozen code commit")
    require(original["controller"]["entry"] == config["controller"],
            "The archived controller differs from the formal configuration")
    metadata = original["model_metadata"]
    require(metadata == config["model_identity"] and object_hash(metadata) == original["model_signature"],
            "Archived model identity differs from the formal configuration")
    for name in ("methods", "budget", "rule", "fixed_order", "controller_settings"):
        require(provenance["configuration"][name] == config[name],
                f"Archived protocol differs for {name}")
    require(file_hash(TOOLS) == original["tools_sha256"], "Archived tool identity mismatch")
    require(archived["formal"] and archived["denominator"] == 40 and archived["evidence_replay_performed"],
            "Expected the archived 40-case formal assessment with evidence replay")
    artifacts = archived["formal_artifacts"]
    require(all(artifacts[key] == original[key] for key in
                ("freeze_sha256", "run_manifest_sha256", "model_signature")),
            "Portable provenance differs from the original formal assessment")
    require(archived["sources"]["manifest_sha256"] == file_hash(MANIFEST)
            and archived["sources"]["references_sha256"] == file_hash(REFERENCES),
            "Archived formal data hashes differ")
    manifest, cases = load_cases(MANIFEST)
    experiment.validate_configuration(config, manifest)
    require(original["completed"] is True and original["purpose"] == "formal"
            and original["case_count"] == 40 and archived["mock_model_detected"] is False,
            "The archived model run did not finish as a real 40-case formal run")
    require(original["source_dependencies_sha256"] == read_json(ROOT / "config/original-source-sha256.json")
            and original["development_selection_sha256"] == file_hash(SELECTION),
            "Portable provenance differs from the frozen code and development selection")
    references = evaluate.references(REFERENCES)
    require(set(references) == set(cases) and Counter(r["label"] for r in references.values()) ==
            {label: 10 for label in evaluate.LABELS}, "Formal split coverage or balance differs")
    predictions = {}
    for method, path in prediction_paths.items():
        require(file_hash(path) == original["prediction_sha256"][method] ==
                archived["sources"]["prediction_sha256"][method],
                f"Archived prediction hash mismatch: {method}")
        rows = jsonl(path)
        indexed = {row["case_id"]: row for row in rows}
        require(len(rows) == len(indexed) == 40 and set(indexed) == set(cases),
                f"Incomplete or duplicate archived predictions: {method}")
        for case_id, row in indexed.items():
            path, case = cases[case_id]
            require(row.get("purpose") == "formal" and row.get("method") == method
                    and row.get("freeze_sha256") == original["freeze_sha256"]
                    and row.get("tools_sha256") == original["tools_sha256"]
                    and row.get("input_sha256") == object_hash(case),
                    f"Prediction provenance mismatch: {method}/{case_id}")
            if "input_file_sha256" in row:
                require(row["input_file_sha256"] == file_hash(path),
                        f"Prediction input file hash mismatch: {method}/{case_id}")
            if method != "rule":
                require(row.get("model_metadata") == metadata and row.get("model_signature") ==
                        original["model_signature"], f"Unexpected model identity: {method}/{case_id}")
        predictions[method] = indexed
    return predictions


def check_recomputed(scored, archived, archived_evidence):
    summary = scored["summary"]
    for key in ("denominator", "budget", "valid_run", "file_issue_count", "split_audit",
                "methods", "paired", "evidence_replay_performed"):
        require(summary.get(key) == archived.get(key), f"Recomputed formal summary differs for {key}")
    require(not summary["split_audit"]["source_overlap"] and
            not summary["split_audit"]["case_id_overlap"] and summary["split_audit"]["unseen_test_rigs"],
            "Holdout split is not disjoint or lacks an unseen camera rig")
    evidence = scored["evidence"]
    require(len(evidence) == len(archived_evidence) == EXPECTED_REPLAYS,
            "Incorrect number of recomputed evidence references")
    for replayed, saved in zip(evidence, archived_evidence):
        key = (replayed["method"], replayed["case_id"], replayed["evidence_id"])
        require(key == (saved["method"], saved["case_id"], saved["evidence_id"]),
                "Mismatched evidence reference")
        require(replayed["status"] == saved["status"] == "match"
                and evaluate.first_difference(replayed["recorded"], saved["recorded"]) is None
                and evaluate.first_difference(replayed["recomputed"], saved["recomputed"]) is None,
                f"Evidence replay differs: {key}")
    require({method: stats["correct"] for method, stats in summary["methods"].items()} ==
            EXPECTED_ACCURACY, "Recomputed accuracy differs from the published result")


def replay(destination):
    verified_files = verify_manifest()
    archived = read_json(ARCHIVE / "scores/summary.json")
    provenance = read_json(ARCHIVE / "provenance.json")
    paths = {method: ARCHIVE / "predictions" / f"{method}.jsonl" for method in METHODS}
    predictions = verify_archive(paths, provenance, archived)
    out = outputs(destination)
    dev = development_references(out / "development-references.jsonl")
    require(file_hash(dev) == provenance["datasets"]["development_reference_union"]["sha256"],
            "Combined development reference hash differs from the original formal scoring")
    scored = evaluate.score(REFERENCES, paths, budget=2, manifest_path=MANIFEST,
                            tools=load_tools(), development_references=dev)
    check_recomputed(scored, archived, jsonl(ARCHIVE / "scores/evidence.jsonl"))
    if (ARCHIVE / "scores/per_case.jsonl").is_file():
        require(scored["per_case"] == jsonl(ARCHIVE / "scores/per_case.jsonl"),
                "Recomputed per-case scores differ from the archived rows")
    behavior = paired_checks(predictions)
    require(behavior == {"both_ran_two": 34, "same_second": 34,
                         "one_check_with_same_first_as_fixed": 6},
            "Recomputed check-choice comparison differs from the published result")
    evaluate.save_report(out / "scores", scored)
    record = {
        "recomputation_passed": True,
        "verified_release_files": verified_files,
        "archived_formal": archived["formal"],
        "archived_valid_run": archived["valid_run"],
        "correct": EXPECTED_ACCURACY,
        "denominator_per_method": archived["denominator"],
        "fixed_to_active": {key: archive_value for key, archive_value in archived["paired"]["fixed->active"].items()
                            if key in ("newly_correct", "regressed", "both_correct", "both_wrong")},
        "paired_check_behavior": behavior,
        "matched_evidence": EXPECTED_REPLAYS,
        "score_scope": "Offline recomputation from the original predictions and verified public provenance",
    }
    dump(out / "verification.json", record)
    print(f"Reproduced rule 34/40, fixed 32/40, active 34/40; {EXPECTED_REPLAYS} evidence matches.")
    return record


def verify_weight(path, expected):
    require(path.stat().st_size == WEIGHT_SIZE, "Incorrect GGUF file size")
    require(file_hash(path) == expected, "GGUF SHA-256 differs from the pinned checkpoint")


def download_model(destination, verify_only):
    config = read_json(CONFIG)
    expected = config["local_model"]["model_sha256"]
    if not destination.exists() and not verify_only:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        metadata = config["model_identity"]
        url = f"https://huggingface.co/{metadata['model_id']}/resolve/{metadata['revision']}/{WEIGHT_NAME}"
        with urlopen(Request(url, headers={"User-Agent": "DualCameraDiagnosticsReproduction/1.0"}), timeout=120) as response:
            with temporary.open("xb") as handle:
                shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
        verify_weight(temporary, expected)
        temporary.rename(destination)
    else:
        verify_weight(destination, expected)
    print(f"Verified pinned GGUF ({WEIGHT_SIZE} bytes; SHA-256 {expected}).")


def portable_relative(path, directory):
    path, directory = Path(path).resolve(), Path(directory).resolve()
    if path.drive.casefold() != directory.drive.casefold():
        return path.as_posix()
    return Path(os.path.relpath(path, directory)).as_posix()


def infer(destination, weight_path, server_path, cpu, backend_variant):
    # Only model/inference settings and frozen observations are read before predictions.
    config = read_json(CONFIG)
    model = config["local_model"]
    model_path, server_path = weight_path.resolve(), server_path.resolve()
    verify_weight(model_path, model["model_sha256"])
    if not cpu and not backend_variant:
        require(file_hash(server_path) == WINDOWS_SERVER_SHA256,
                "Backend file differs from the original Windows CUDA executable; see --allow-backend-variant")
    verify_frozen_source()
    out = outputs(destination)
    model.update(model_file=str(model_path), server_exe=str(server_path), log_dir=str(out / "runtime"))
    if cpu:
        config["model_identity"]["device"] = "cpu"
        model["n_gpu_layers"] = 0
    config["weight_files"][0]["path"] = str(model_path)
    config["development_selection_file"] = str(SELECTION)
    config_path, freeze_path = out / "configuration.json", out / "freeze.json"
    dump(config_path, config)
    experiment.relative = portable_relative
    install(experiment)
    experiment.freeze(config_path, MANIFEST, TOOLS, freeze_path)
    experiment.run(freeze_path, out / "predictions")

    dev = development_references(out / "development-references.jsonl")
    paths = {method: out / "predictions" / f"{method}.jsonl" for method in METHODS}
    scored = evaluate.score(REFERENCES, paths, budget=2, manifest_path=MANIFEST,
                            tools=load_tools(), development_references=dev, formal=True,
                            freeze_path=freeze_path, run_manifest_path=out / "predictions/run_manifest.json")
    evaluate.save_report(out / "scores", scored)
    for method, stats in scored["summary"]["methods"].items():
        print(f"{method}: {stats['correct']}/{stats['n']}")
    print(f"New formal run, valid_run={scored['summary']['valid_run']}; "
          f"output: {out / 'scores'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("replay", help="Recompute the archived results without a model")
    archive.add_argument("--out", required=True, type=Path)
    download = commands.add_parser("prepare-model", help="Download or verify the pinned GGUF")
    download.add_argument("--model", type=Path, default=ROOT / "models" / WEIGHT_NAME)
    download.add_argument("--verify-only", action="store_true")
    real = commands.add_parser("infer", help="Run a separate formal experiment using the local model")
    real.add_argument("--model", type=Path, default=ROOT / "models" / WEIGHT_NAME)
    real.add_argument("--server-exe", type=Path, required=True)
    real.add_argument("--out", required=True, type=Path)
    real.add_argument("--cpu", action="store_true")
    real.add_argument("--allow-backend-variant", action="store_true",
                      help="Allow a different binary build of the pinned b8185 backend")
    args = parser.parse_args()
    try:
        if args.command == "replay":
            replay(args.out)
        elif args.command == "prepare-model":
            download_model(args.model, args.verify_only)
        else:
            infer(args.out, args.model, args.server_exe, args.cpu, args.allow_backend_variant)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"reproduce_public: {exc}\n")


if __name__ == "__main__":
    main()

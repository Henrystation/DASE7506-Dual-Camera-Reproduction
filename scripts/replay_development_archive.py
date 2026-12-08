"""Re-score both development sets from the original final-model outputs."""

import hashlib
import json
from pathlib import Path

from pose_diagnostics.evaluate import score
from pose_diagnostics.evaluation_io import load_tools


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "development_archive"
    checksums = json.loads((archive / "sha256.json").read_text(encoding="utf-8"))
    for relative, expected in checksums.items():
        if hashlib.sha256((archive / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived prediction hash mismatch: {relative}")

    tools = load_tools(root / "pose_diagnostics" / "tools.py")
    methods = ("fixed", "active", "active_single")
    results = {}
    for name, source in (("primary", "development"), ("extra", "development-extra")):
        dataset = root / "data" / source
        report = score(
            dataset / "references.jsonl",
            {method: archive / name / f"{method}.jsonl" for method in methods},
            budget=2,
            manifest_path=dataset / "manifest.json",
            tools=tools,
        )
        summary = report["summary"]
        checks = report["evidence"]
        if not summary["valid_run"] or summary["denominator"] != 8:
            raise ValueError(f"Development scoring failed: {name}")
        if any(summary["methods"][method]["correct"] != 8 for method in methods):
            raise ValueError(f"Development scores differ from the report: {name}")
        if len(checks) != 44 or any(check["status"] != "match" for check in checks):
            raise ValueError(f"Development evidence differs from the report: {name}")
        results[name] = {"methods": summary["methods"], "matching_citations": len(checks)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

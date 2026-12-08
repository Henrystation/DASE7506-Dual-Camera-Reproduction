"""Explicit shared-controller overlay for the pinned evaluation-team runner.

No team files are modified. New freezes include the overlay and its dependencies;
legacy freezes must use the explicitly selected legacy CLI route. On team merge,
baselines.run_model can delegate to agent.run_model and this overlay is unnecessary.
"""
from pathlib import Path

from .agent import file_hash, object_hash, run_model
from .agent_batch import git_info
from .evidence import CONTROLLER_VERSION

CONTROLLER_ID = "pose_diagnostics.agent:run_model"


def dependency_files():
    package = Path(__file__).resolve().parent
    return sorted([*package.glob("*.py"), package.parent / "scripts/team_cli.py"])


def install(experiment):
    original_freeze, original_verify = experiment.freeze, experiment.verify_frozen
    experiment.run_model = run_model
    experiment.git_info = git_info

    def freeze(config_path, manifest_path, tools_file, output):
        config = experiment.read_json(config_path)
        if config.get("controller") != CONTROLLER_ID:
            raise ValueError("Unified runs require config.controller=" + CONTROLLER_ID)
        frozen = original_freeze(config_path, manifest_path, tools_file, output)
        output = Path(output).resolve()
        records = {entry["path"]: entry for entry in frozen["dependencies"]}
        for path in dependency_files():
            relative = experiment.relative(path, output.parent)
            records[relative] = {"path": relative, "sha256": file_hash(path)}
        frozen["dependencies"] = [records[k] for k in sorted(records)]
        frozen["controller"] = {"entry": CONTROLLER_ID, "version": CONTROLLER_VERSION,
                                "dependencies_sha256": object_hash(frozen["dependencies"])}
        experiment.dump(output, frozen)
        return frozen

    def verify(path):
        frozen, cases, tools_path = original_verify(path)
        record = frozen.get("controller", {})
        if record.get("entry") != CONTROLLER_ID or record.get("version") != CONTROLLER_VERSION:
            raise ValueError("Legacy freeze: create a new unified freeze, or explicitly use --legacy-controller")
        records = frozen["dependencies"]
        if object_hash(records) != record.get("dependencies_sha256"):
            raise ValueError("Unified controller dependency index changed")
        included = {(Path(path).resolve().parent / entry["path"]).resolve() for entry in records}
        if not set(dependency_files()).issubset(included):
            raise ValueError("Frozen dependency list omits unified controller files")
        if frozen["configuration"].get("controller") != CONTROLLER_ID:
            raise ValueError("Frozen configuration declares a different controller")
        return frozen, cases, tools_path

    experiment.freeze, experiment.verify_frozen = freeze, verify

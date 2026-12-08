"""Use pinned scoring modules with an explicit, frozen shared model controller.

Default experiment runs use agent.run_model, identical to agent_batch. Select
--legacy-controller only when reproducing historical evaluation-controller runs.
"""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import pose_diagnostics

evaluation = root / ".integration/evaluation/pose_diagnostics"
if not evaluation.is_dir():
    raise SystemExit("Run scripts/setup_integration.ps1 first")
pose_diagnostics.__path__.append(str(evaluation))
if len(sys.argv) < 2 or sys.argv[1] not in ("evaluate", "experiment"):
    raise SystemExit("Usage: python scripts/team_cli.py {evaluate|experiment} ...")
module = sys.argv.pop(1)
legacy = "--legacy-controller" in sys.argv
if legacy:
    sys.argv.remove("--legacy-controller")
if module == "experiment" and not legacy:
    from pose_diagnostics import experiment
    from pose_diagnostics.evaluation_bridge import install
    install(experiment)
    experiment.main()
else:
    runpy.run_module("pose_diagnostics." + module, run_name="__main__")

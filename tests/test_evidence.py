from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from pose_diagnostics.agent import (ABSTAIN, build_request, load_tools, read_json,
                                    run_agent, run_model)
from pose_diagnostics.evidence import (may_submit, settings, submission_issue,
                                       summarize_evidence)
from pose_diagnostics.local_model import MockModel, ResourceSampler

ROOT = Path(__file__).resolve().parents[1]
CASE = read_json(ROOT / "examples/case-01.json")


def scan(zero=12.0, best=11.9, shift=2, cid="check_1"):
    return {"id": cid, "name": "scan_frame_offset", "params": {"max_shift_frames": 3},
            "elapsed_ms": 3.14159, "result": {"status": "ok", "measurements": {
                "zero_error_px": zero, "best_error_px": best, "best_shift_frames": shift}}}


def quality(valid=1.0, step=2.0, median=1.0, cid="check_2"):
    return {"id": cid, "name": "inspect_keypoints", "params": {"camera": "both"},
            "elapsed_ms": 0.1234, "result": {"status": "ok", "measurements": {"cameras": {
                side: {"frame_count": 60, "joints": {"left_knee": {
                    "valid_fraction": valid if side == "left" else 1.0,
                    "mean_confidence": 1.0, "max_step_px": step,
                    "median_step_px": median, "missing_count": 0,
                    "missing_frame_indices": [3, 4, 5] if valid < 1 else []}}}
                for side in ("left", "right")}}}}


class Scripted:
    metadata = MockModel.metadata

    def __init__(self, decisions):
        self.decisions, self.requests = iter(decisions), []

    def generate(self, request):
        self.requests.append(deepcopy(request))
        return {"output": next(self.decisions), "input_tokens": 11, "output_tokens": 7}


def check(name):
    return {"action": "check", "name": name, "params": {},
            "ranked_hypotheses": ["normal"], "reason": "Compare actual measurements"}


def submit(verdict, ids):
    return {"action": "submit", "verdict": verdict, "evidence_ids": ids,
            "ranked_hypotheses": [verdict], "reason": "Use cited measurements"}


class Tools:
    def __init__(self, entries):
        self.entries = iter(entries)

    def summarize(self, case):
        return {"frame_count": 60}

    def run_check(self, case, name, params):
        item = next(self.entries)
        if item["name"] != name:
            raise ValueError("Unexpected check")
        return deepcopy(item["result"])


class EvidenceTests(unittest.TestCase):
    def facts(self, trace):
        return summarize_evidence(trace, settings())

    def test_small_improvement_does_not_support_temporal_fault(self):
        for zero, best in ((12.0, 11.9), (21.0, 20.99), (9.9175, 9.8084)):
            facts = self.facts([scan(zero, best), quality()])
            self.assertIsNotNone(submission_issue("sync_offset", facts))
            self.assertIsNone(submission_issue("calibration_mismatch", facts))

    def test_virtual_correction_does_not_make_original_normal(self):
        facts = self.facts([scan(3.0, 0.00001, 2), quality()])
        self.assertIsNone(submission_issue("sync_offset", facts))
        self.assertIsNotNone(submission_issue("normal", facts))
        self.assertFalse(facts["temporal"][0]["input_was_modified"])

    def test_zero_error_cannot_hide_missing_keypoints(self):
        facts = self.facts([scan(0.00001, 0.00001, 0), quality(valid=0.7)])
        self.assertIsNotNone(submission_issue("normal", facts))
        self.assertIsNone(submission_issue("keypoint_fault", facts))
        self.assertEqual(facts["keypoint_anomalies"][0]["longest_missing_run"], 3)

    def test_jump_requires_absolute_and_relative_support(self):
        for step, median, flagged in ((29.0, 1.5, True), (29.0, 15.0, False), (12.0, 1.0, False)):
            facts = self.facts([quality(step=step, median=median)])
            self.assertEqual(bool(facts["keypoint_anomalies"]), flagged)

    def test_missing_quality_statistics_do_not_establish_normality(self):
        facts = self.facts([scan(0.01, 0.01, 0)])
        self.assertIsNotNone(submission_issue("normal", facts))
        self.assertFalse(may_submit([scan()], self.facts([scan()]), settings(), 1))

    def test_first_action_and_unresolved_second_action_require_checks(self):
        for limit in (1, 2):
            first = build_request({}, [], 2, limit, [], settings())
            self.assertEqual(first["allowed_actions"], ["check"])
            second = build_request({}, [scan()], 1, limit, [], settings())
            self.assertEqual(second["allowed_actions"], ["check"])
        clear = build_request({}, [scan(4, 0.001, -2)], 1, 2, [], settings())
        self.assertIn("submit", clear["allowed_actions"])

    def test_request_excludes_incidental_timing(self):
        first = scan()
        second = deepcopy(first)
        second["elapsed_ms"] = 99999
        self.assertEqual(build_request({}, [first], 1, 2, [], settings()),
                         build_request({}, [second], 1, 2, [], settings()))
        self.assertNotIn("elapsed_ms", build_request({}, [first], 1, 2, [], settings())["trace"][0])

    def test_failed_quality_does_not_count_as_clean_quality(self):
        q = quality()
        q["result"]["status"] = "insufficient_data"
        self.assertEqual(self.facts([q])["keypoint_cameras_measured"], [])

    def test_partial_or_unknown_quality_cannot_establish_normality(self):
        for change in ("one_camera", "missing_confidence"):
            q = quality()
            if change == "one_camera":
                del q["result"]["measurements"]["cameras"]["right"]
            else:
                q["result"]["measurements"]["cameras"]["right"]["joints"]["left_knee"]["mean_confidence"] = None
            self.assertIsNotNone(submission_issue("normal", self.facts([scan(0.1, 0.1, 0), q])))

    def test_unsupported_terminal_diagnosis_is_abstained_not_relabelled(self):
        model = Scripted([check("scan_frame_offset"), check("inspect_keypoints"),
                          submit("sync_offset", ["check_1", "check_2"]), submit("sync_offset", ["check_1", "check_2"])])
        result = run_agent(CASE, model, Tools([scan(), quality()]))
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["model_calls"], 4)
        self.assertEqual(result["verdict"], ABSTAIN)
        self.assertEqual(result["guard_events"][0]["proposed_verdict"], "sync_offset")
        self.assertEqual(result["run_errors"], [])

    def test_normal_diagnosis_must_cite_both_required_checks(self):
        model = Scripted([check("scan_frame_offset"), check("inspect_keypoints"),
                          submit("normal", ["check_1"]), submit("normal", ["check_1"])])
        result = run_agent(CASE, model, Tools([scan(0.01, 0.01, 0), quality()]))
        self.assertEqual(result["verdict"], ABSTAIN)

    def test_one_submission_review_consumes_no_additional_tool_budget(self):
        model = Scripted([check("scan_frame_offset"), check("inspect_keypoints"),
                          submit("normal", ["check_1", "check_2"]),
                          submit("calibration_mismatch", ["check_1", "check_2"])])
        result = run_agent(CASE, model, Tools([scan(), quality()]))
        self.assertEqual(result["verdict"], "calibration_mismatch")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["model_calls"], 4)
        self.assertIn("submission_feedback", model.requests[-1])
        self.assertEqual(model.requests[-1]["submission_feedback"]["rejected_verdict"], "normal")
        self.assertNotIn("correct_label", model.requests[-1]["submission_feedback"])

    def test_both_entry_points_build_identical_requests(self):
        decisions = [check("scan_frame_offset"), check("inspect_keypoints"), submit("calibration_mismatch", ["check_1", "check_2"])]
        a, b = Scripted(decisions), Scripted(decisions)
        left = run_agent(CASE, a, Tools([scan(), quality()]))
        right = run_model(CASE, Tools([scan(), quality()]), b, mode="active")
        self.assertEqual(a.requests, b.requests)
        for field in ("verdict", "controller_signature", "tool_calls", "model_calls"):
            self.assertEqual(left[field], right[field])
        self.assertEqual(left["verdict"], "calibration_mismatch")

    def test_initial_abstention_cannot_bypass_checks(self):
        result = run_agent(CASE, Scripted([submit(ABSTAIN, [])]), Tools([]), mode="active_single")
        self.assertEqual(result["model_trace"][0]["request"]["allowed_actions"], ["check"])
        self.assertTrue(result["run_errors"])

    def test_settings_are_validated(self):
        for cfg in ({"semantic_guard": 1}, {"epipolar_error_px": float("nan")},
                    {"min_valid_fraction": 1.1}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                settings(cfg)

    def test_localized_counter_stderr_does_not_crash_resource_sampling(self):
        sampler = ResourceSampler.__new__(ResourceSampler)
        sampler.pid, sampler.peak_rss, sampler.peak_gpu = 1, None, None
        sampler.devices, sampler.gpu_measurement = [], "test"
        sampler.stop_event = threading.Event()
        actual_run = subprocess.run

        def counter(_command, **kwargs):
            sampler.stop_event.set()  # One real decoding iteration, without a GPU dependency.
            return actual_run([sys.executable, "-c",
                               "import sys;sys.stdout.write('0');sys.stderr.buffer.write(bytes([184,215]))"], **kwargs)

        with patch("pose_diagnostics.local_model._rss_bytes", return_value=None), \
             patch("pose_diagnostics.local_model.subprocess.run", side_effect=counter):
            sampler._run()
        self.assertTrue(sampler.stop_event.is_set())


@unittest.skipUnless((ROOT / "pose_diagnostics/experiment.py").is_file() or
                     (ROOT / ".integration/evaluation/pose_diagnostics").is_dir(),
                     "Pinned team evaluator required")
class BridgeTests(unittest.TestCase):
    def test_unified_freeze_hashes_all_controller_dependencies(self):
        import pose_diagnostics
        path = str(ROOT / ".integration/evaluation/pose_diagnostics")
        if Path(path).is_dir() and path not in pose_diagnostics.__path__:
            pose_diagnostics.__path__.append(path)
        experiment = importlib.import_module("pose_diagnostics.experiment")
        from pose_diagnostics.evaluation_bridge import CONTROLLER_ID, dependency_files, install
        original = {key: getattr(experiment, key) for key in ("freeze", "verify_frozen", "run_model", "git_info")}
        try:
            install(experiment)
            self.assertIs(experiment.run_model, run_model)
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                cfg = read_json(ROOT / "configs/evaluation-integration.json")
                cfg["weight_files"] = []  # This test never loads or evaluates an LLM.
                config = folder / "config.json"
                config.write_text(json.dumps(cfg), encoding="utf8")
                frozen = folder / "freeze.json"
                manifest = Path(os.environ.get("DASE7506_DEV_MANIFEST", ROOT / ".integration/data/data/development/manifest.json"))
                toolfile = Path(os.environ.get("DASE7506_TOOLS_FILE", ROOT / ".integration/tools/pose_diagnostics/tools.py"))
                experiment.freeze(config, manifest, toolfile, frozen)
                record, _, _ = experiment.verify_frozen(frozen)
                self.assertEqual(record["controller"]["entry"], CONTROLLER_ID)
                included = {(folder / item["path"]).resolve() for item in record["dependencies"]}
                self.assertTrue(set(dependency_files()).issubset(included))
                record.pop("controller")
                frozen.write_text(json.dumps(record), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "Legacy freeze"):
                    experiment.verify_frozen(frozen)
        finally:
            for key, value in original.items():
                setattr(experiment, key, value)

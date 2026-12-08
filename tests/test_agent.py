from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from pose_diagnostics.agent import ABSTAIN, load_tools, read_json, run_agent, validate_case
from pose_diagnostics.agent_batch import run_batch
from pose_diagnostics.local_model import LocalModel, MockModel, decision_schema, factory
from unittest.mock import patch
from functools import partial

# These existing tests isolate protocol/budget behavior from the new semantic
# guard. The evidence guard and unified entry points are tested separately.
protocol_run_agent = run_agent
run_agent = partial(protocol_run_agent, controller_settings={"semantic_guard": False})

ROOT = Path(__file__).resolve().parents[1]
CASE = read_json(ROOT / "examples/case-01.json")
TOOLS_FILE = Path(os.environ.get("DASE7506_TOOLS_FILE", ROOT / "pose_diagnostics/tools.py"))
DEVELOPMENT_MANIFEST = Path(os.environ.get("DASE7506_DEV_MANIFEST", ROOT / "data/development/manifest.json"))


def check(name="scan_frame_offset", params=None, ranking=None):
    return {"action": "check", "name": name, "params": {} if params is None else params,
            "ranked_hypotheses": ranking or ["sync_offset", "calibration_mismatch"], "reason": "Compare candidates"}


def submit(verdict="normal", evidence=None, ranking=None):
    return {"action": "submit", "verdict": verdict, "evidence_ids": ["check_1"] if evidence is None else evidence,
            "ranked_hypotheses": ranking or [verdict], "reason": "Observed check evidence"}


class Scripted:
    metadata = MockModel.metadata

    def __init__(self, decisions):
        self.decisions, self.requests = iter(decisions), []

    def generate(self, request):
        self.requests.append(deepcopy(request))
        decision = next(self.decisions)
        if isinstance(decision, Exception):
            raise decision
        return {"output": decision, "input_tokens": 31, "output_tokens": 17}


class Tools:
    def __init__(self, status="ok", mutate=False):
        self.calls, self.status, self.mutate = [], status, mutate

    def summarize(self, case):
        return {"frames": len(case["streams"]["left"])}

    def run_check(self, case, name, params):
        self.calls.append((name, deepcopy(params)))
        if self.mutate:
            case["streams"]["left"].clear()
            params["injected"] = True
        return {"status": self.status, "measurements": {"probe": 7}}


class AgentTests(unittest.TestCase):
    def test_feedback_changes_action_and_ranking(self):
        class Responsive(Scripted):
            def generate(self, request):
                self.requests.append(deepcopy(request))
                if not request["trace"]:
                    output = check()
                else:
                    self.assert_feedback = request["trace"][0]["result"]["measurements"]["probe"]
                    output = submit("calibration_mismatch", ranking=["calibration_mismatch", "sync_offset"])
                return {"output": output, "input_tokens": 31, "output_tokens": 17}
        model, tools = Responsive([]), Tools()
        result = run_agent(CASE, model, tools)
        self.assertEqual(model.assert_feedback, 7)
        self.assertEqual(result["verdict"], "calibration_mismatch")
        self.assertEqual(result["input_tokens"], 62)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["model_trace"][0]["decision"]["ranked_hypotheses"][0], "sync_offset")
        self.assertEqual(model.requests[1]["previous_hypotheses"][0], "sync_offset")

    def test_hard_two_check_limit(self):
        model, tools = Scripted([check(), check("inspect_keypoints"), check()]), Tools()
        result = run_agent(CASE, model, tools)
        self.assertEqual(len(tools.calls), 2)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(model.requests[-1]["allowed_actions"], ["submit"])
        self.assertEqual(result["verdict"], ABSTAIN)

    def test_invalid_check_charged_and_feedback_recovered(self):
        model, tools = Scripted([check("shell"), check(), submit(evidence=["check_2"])]), Tools()
        result = run_agent(CASE, model, tools)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(model.requests[1]["trace"][0]["result"]["status"], "error")
        self.assertEqual(result["verdict"], "normal")

    def test_bad_parameters_never_dispatch(self):
        for params in ({"max_shift_frames": True}, {"max_shift_frames": 31}, {"extra": 1}, []):
            with self.subTest(params=params):
                tools = Tools()
                result = run_agent(CASE, Scripted([check(params=params), submit(ABSTAIN)]), tools)
                self.assertEqual(result["tool_calls"], 1)
                self.assertEqual(tools.calls, [])
                self.assertEqual(result["trace"][0]["result"]["status"], "error")

    def test_tool_exception_is_feedback(self):
        class Broken(Tools):
            def run_check(self, *args):
                raise RuntimeError("sensor unavailable")
        result = run_agent(CASE, Scripted([check(), submit(ABSTAIN)]), Broken())
        self.assertEqual(result["trace"][0]["result"]["status"], "error")
        self.assertIn("sensor unavailable", result["trace"][0]["result"]["error"])

    def test_insufficient_evidence_not_normal(self):
        result = run_agent(CASE, Scripted([check(), submit()]), Tools("insufficient_data"))
        self.assertEqual(result["verdict"], ABSTAIN)
        result = run_agent(CASE, Scripted([check(), submit(ABSTAIN)]), Tools("insufficient_data"))
        self.assertEqual(result["run_errors"], [])

    def test_invalid_evidence_or_rank_rejected(self):
        for decision in (submit(evidence=["check_9"]), submit(evidence=[]),
                         submit(evidence=["check_1", "check_1"]), submit(ranking=["sync_offset"]),
                         submit(ranking=["normal", "sync_offset", "keypoint_fault"]),
                         submit(verdict="unknown"), submit(evidence=[{}])):
            with self.subTest(decision=decision):
                result = run_agent(CASE, Scripted([check(), decision]), Tools())
                self.assertEqual(result["verdict"], ABSTAIN)
                self.assertTrue(result["run_errors"])

    def test_unknown_action_and_malformed_json(self):
        for decision in ("not JSON", "{\"action\":", ["submit"], {}, {"action": "delete"}):
            with self.subTest(decision=decision):
                result = run_agent(CASE, Scripted([decision]), Tools())
                self.assertEqual(result["verdict"], ABSTAIN)
                self.assertEqual(result["model_calls"], 1)
                self.assertTrue(result["run_errors"])

    def test_broken_backend_preserves_attempt_unknown_usage(self):
        result = run_agent(CASE, Scripted([RuntimeError("backend failed")]), Tools())
        self.assertEqual(result["model_calls"], 1)
        self.assertIsNone(result["input_tokens"])

    def test_fixed_program_chooses_checks_then_shared_model(self):
        tools, model = Tools(), Scripted([submit()])
        result = run_agent(CASE, model, tools, mode="fixed")
        self.assertEqual([name for name, _ in tools.calls], ["scan_frame_offset", "inspect_keypoints"])
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(model.requests[0]["remaining_checks"], 0)

    def test_active_single_limits_every_round(self):
        model = Scripted([check(ranking=["sync_offset"]), submit("sync_offset")])
        result = run_agent(CASE, model, Tools(), mode="active_single")
        self.assertEqual(result["verdict"], "sync_offset")
        self.assertTrue(all(r["hypothesis_limit"] == 1 for r in model.requests))
        bad = run_agent(CASE, Scripted([check()]), Tools(), mode="active_single")
        self.assertEqual(bad["tool_calls"], 0)

    def test_zero_budget_and_early_abstain(self):
        result = run_agent(CASE, Scripted([submit(ABSTAIN, evidence=[])]), Tools(), budget=0)
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["run_errors"], [])
        for budget in (-1, 3, True):
            with self.assertRaises(ValueError):
                run_agent(CASE, MockModel(), Tools(), budget=budget)

    def test_cases_and_params_are_not_mutated(self):
        original = deepcopy(CASE)
        result = run_agent(CASE, Scripted([check(), submit()]), Tools(mutate=True))
        self.assertEqual(CASE, original)
        self.assertEqual(result["trace"][0]["params"], {})

    def test_reference_metadata_rejected(self):
        for key in ("label", "injection", "source_clip_id", "clean_trajectory"):
            case = {**CASE, key: "secret"}
            with self.assertRaises(ValueError):
                validate_case(case)

    def test_missing_and_nonfinite_usage(self):
        class Broken(Scripted):
            def generate(self, request):
                return {"output": submit(ABSTAIN, evidence=[]), "input_tokens": None, "output_tokens": 0}
        result = run_agent(CASE, Broken([]), Tools())
        self.assertIsNone(result["input_tokens"])
        self.assertTrue(result["run_errors"])

    def test_nonobject_adapter_response_is_traced(self):
        class Broken(Scripted):
            def generate(self, request):
                return ["wrong adapter shape"]
        result = run_agent(CASE, Broken([]), Tools())
        self.assertEqual(result["verdict"], ABSTAIN)
        self.assertIsNone(result["input_tokens"])
        self.assertTrue(result["run_errors"])


class AdapterTests(unittest.TestCase):
    def test_schema_requires_fields_and_only_cites_available_successes(self):
        schema = decision_schema(2, ["check", "submit"])
        branches = schema["oneOf"]
        self.assertEqual(len(branches), 4)  # three checks plus evidence-free abstention
        self.assertEqual(branches[-1]["properties"]["verdict"]["enum"], [ABSTAIN])
        self.assertEqual(branches[-1]["properties"]["evidence_ids"]["maxItems"], 0)
        self.assertIn("name", branches[0]["required"])
        self.assertIn("params", branches[0]["required"])
        trace = [{"id": "check_1", "result": {"status": "error"}},
                 {"id": "check_2", "result": {"status": "ok"}}]
        for branch in decision_schema(1, ["submit"], trace)["oneOf"]:
            fields = branch["properties"]
            self.assertIn("verdict", branch["required"])
            self.assertIn("evidence_ids", branch["required"])
            if fields["verdict"]["enum"] != [ABSTAIN]:
                self.assertEqual(fields["evidence_ids"]["items"]["enum"], ["check_2"])
                self.assertEqual(fields["evidence_ids"]["minItems"], 1)

    def test_same_payload_settings_for_all_modes_and_actual_tokens(self):
        cfg = read_json(ROOT / "configs/qwen35-9b-q4-cpu.json")
        model = LocalModel.__new__(LocalModel)
        model.metadata, model.generation = cfg["identity"], cfg["identity"]["generation"]
        payloads = []
        def reply(path, payload):
            payloads.append(payload)
            return {"usage": {"prompt_tokens": 456, "completion_tokens": 73},
                    "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
        model._request = reply
        for mode in ("active", "fixed", "active_single"):
            request = {"hypothesis_limit": 1 if mode == "active_single" else 2, "allowed_actions": ["submit"]}
            result = model.generate(request)
            self.assertEqual((result["input_tokens"], result["output_tokens"]), (456, 73))
        for payload in payloads:
            self.assertEqual(payload["max_tokens"], 256)
            self.assertEqual(payload["seed"], 7506)
            self.assertEqual(payload["temperature"], 0)
            self.assertFalse(payload["cache_prompt"])
            self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])

    def test_missing_backend_usage_is_error(self):
        model = LocalModel.__new__(LocalModel)
        cfg = read_json(ROOT / "configs/qwen35-9b-q4-cpu.json")
        model.metadata, model.generation = cfg["identity"], cfg["identity"]["generation"]
        model._request = lambda *args: {"usage": {}}
        with self.assertRaises(RuntimeError):
            model.generate({"hypothesis_limit": 2, "allowed_actions": ["submit"]})

    def test_factory_accepts_evaluation_contract(self):
        cfg = read_json(ROOT / "configs/qwen35-9b-q4-cpu.json")
        identity = cfg.pop("identity")
        with patch("pose_diagnostics.local_model.create_model") as create:
            factory({"local_model": cfg, "model_identity": identity})
            self.assertEqual(create.call_args.args[0]["identity"], identity)


@unittest.skipUnless(TOOLS_FILE.is_file(), "Real tools source required")
class IntegrationTests(unittest.TestCase):
    def test_real_tool_results_replay_and_case_unchanged(self):
        tools, original = load_tools(TOOLS_FILE), deepcopy(CASE)
        result = run_agent(CASE, MockModel(), tools)
        self.assertEqual(CASE, original)
        self.assertEqual(result["tool_calls"], 2)
        for item in result["trace"]:
            self.assertEqual(item["result"], tools.run_check(CASE, item["name"], item["params"]))

    @unittest.skipUnless(DEVELOPMENT_MANIFEST.is_file(), "Development manifest required")
    def test_batch_eight_cases_no_labels_and_shared_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "predictions"
            result = run_batch(DEVELOPMENT_MANIFEST, "mock", TOOLS_FILE, out)
            self.assertEqual(result["completed_predictions"], 24)
            for mode in ("active", "fixed", "active_single"):
                records = [json.loads(line) for line in (out / f"{mode}.jsonl").read_text().splitlines()]
                self.assertEqual(len(records), 8)
                self.assertTrue(all(r["tool_calls"] <= 2 and not r["run_errors"] for r in records))
                self.assertTrue(all(r["model_metadata"]["is_mock"] for r in records))


if __name__ == "__main__":
    unittest.main()

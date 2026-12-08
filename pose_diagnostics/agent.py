"""Budgeted diagnostic controller; reference labels are never accepted here."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import time

from .evidence import (CONTROLLER_VERSION, may_submit, settings,
                       submission_issue, summarize_evidence)

LABELS = ("normal", "sync_offset", "calibration_mismatch", "keypoint_fault")
ABSTAIN = "insufficient_evidence"
CHECKS = ("scan_frame_offset", "check_calibration", "inspect_keypoints")
DEFAULT_ORDER = (
    {"name": "scan_frame_offset", "params": {"max_shift_frames": 3}},
    {"name": "inspect_keypoints", "params": {"camera": "both"}},
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def object_hash(value):
    # Match evaluation_io.object_hash across team branches, including Unicode.
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tools(path=None):
    if path is None:
        from . import tools
        return tools
    spec = importlib.util.spec_from_file_location("dase7506_external_tools", Path(path).resolve())
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load tools file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "summarize", None)) or not callable(getattr(module, "run_check", None)):
        raise ValueError("Tools must expose summarize(case) and run_check(case, name, params)")
    return module


def validate_check(name, params):
    if not isinstance(name, str) or name not in CHECKS or not isinstance(params, dict):
        raise ValueError("Unsupported check or non-object parameters")
    if name == "scan_frame_offset":
        limit = params.get("max_shift_frames", 3)
        if set(params) - {"max_shift_frames"} or type(limit) is not int or not 0 <= limit <= 30:
            raise ValueError("max_shift_frames must be an integer in [0, 30]")
    elif name == "check_calibration":
        if set(params) - {"window"} or params.get("window", "all") not in ("all", "first_half", "second_half"):
            raise ValueError("Invalid calibration window")
    elif set(params) - {"camera"} or params.get("camera", "both") not in ("both", "left", "right"):
        raise ValueError("Invalid camera")


def validate_case(case):
    """Reject reference metadata rather than silently leaking it to inference."""
    if not isinstance(case, dict) or set(case) != {"schema_version", "case_id", "cameras", "streams"}:
        raise ValueError("Case must contain only protocol observation fields")
    if type(case["schema_version"]) is not int or case["schema_version"] != 1:
        raise ValueError("Expected schema_version=1")
    if not isinstance(case["case_id"], str) or not case["case_id"]:
        raise ValueError("Expected a nonempty case_id")
    for side in ("left", "right"):
        if set(case["cameras"][side]) != {"K", "R", "t_m"}:
            raise ValueError("Camera metadata must contain only K, R, t_m")
        for frame in case["streams"][side]:
            if set(frame) != {"time_s", "keypoints"}:
                raise ValueError("Frame contains non-observation metadata")
            for observation in frame["keypoints"].values():
                if observation is not None and set(observation) != {"xy_px", "confidence"}:
                    raise ValueError("Keypoint contains non-observation metadata")
    json_text(case)


def _ranking(decision, limit, submitting=False):
    ranking = decision.get("ranked_hypotheses")
    allowed = (*LABELS, ABSTAIN) if submitting else LABELS
    if (not isinstance(ranking, list) or not 1 <= len(ranking) <= limit
            or any(not isinstance(x, str) or x not in allowed for x in ranking)
            or len(set(ranking)) != len(ranking)):
        raise ValueError("Invalid candidate ranking")
    return ranking


def build_request(summary, trace, remaining, limit, previous, cfg, fixed=False):
    # Timing is measured and retained in predictions, not fed back as task data.
    observed = [{k: deepcopy(t[k]) for k in ("id", "name", "params", "result")} for t in trace]
    facts = summarize_evidence(observed, cfg)
    force = fixed or remaining <= 0
    actions = ["submit"] if force else (["check", "submit"] if may_submit(observed, facts, cfg, remaining) else ["check"])
    return {
        "schema_version": 1, "controller_version": CONTROLLER_VERSION,
        "summary": deepcopy(summary), "trace": observed, "evidence_summary": facts,
        "labels": list(LABELS), "remaining_checks": remaining,
        "allowed_actions": actions, "allowed_checks": list(CHECKS),
        "hypothesis_limit": limit, "previous_hypotheses": previous[:limit],
        "controller_settings": deepcopy(cfg),
    }


def run_agent(case, model, tools, mode="active", budget=2, fixed_order=None,
              controller_settings=None):
    """One model instance can serve all cases/modes; every request is stateless.

    Invalid check attempts and tool exceptions consume budget. Invalid model
    actions, missing usage or invalid evidence cause a traced abstention.
    """
    if mode not in ("active", "fixed", "active_single"):
        raise ValueError("Unknown mode")
    if type(budget) is not int or not 0 <= budget <= 2:
        raise ValueError("budget must be an integer in [0, 2]")
    validate_case(case)
    cfg = settings(controller_settings if controller_settings is not None else getattr(model, "controller_settings", None))
    case = deepcopy(case)
    order = deepcopy(DEFAULT_ORDER if fixed_order is None else fixed_order)
    if len(order) != 2:
        raise ValueError("fixed_order requires exactly two checks")
    for entry in order:
        validate_check(entry["name"], entry["params"])
    started = time.perf_counter()
    trace, model_trace, errors = [], [], []
    summary = tools.summarize(deepcopy(case))
    json_text(summary)
    input_tokens = output_tokens = 0
    limit = 1 if mode == "active_single" else 2
    previous_ranking = []
    guard_events = []
    submission_feedback = None
    review_used = False
    controller = {"version": CONTROLLER_VERSION, "settings": cfg,
                  "source_sha256": {name: file_hash(Path(__file__).with_name(name))
                                    for name in ("agent.py", "evidence.py")}}

    def check(name, params):
        if len(trace) >= budget:
            raise ValueError("Tool budget exhausted")
        entry = {"id": f"check_{len(trace) + 1}", "name": name, "params": deepcopy(params)}
        trace.append(entry)
        tick = time.perf_counter()
        try:
            validate_check(name, params)
            result = tools.run_check(deepcopy(case), name, deepcopy(params))
            if (not isinstance(result, dict) or result.get("status") not in ("ok", "insufficient_data")
                    or not isinstance(result.get("measurements"), dict)):
                raise ValueError("Malformed tool result")
            json_text(result)
            entry["result"] = deepcopy(result)
        except Exception as exc:
            entry["result"] = {"status": "error", "measurements": {},
                               "error": f"{type(exc).__name__}: {exc}"}
        entry["elapsed_ms"] = (time.perf_counter() - tick) * 1000

    def finish(verdict=ABSTAIN, evidence=None, ranking=None, reason=""):
        return {
            "case_id": case["case_id"], "method": mode, "verdict": verdict,
            "ranked_hypotheses": ranking or [ABSTAIN], "evidence_ids": evidence or [],
            "reason": reason, "trace": trace, "model_trace": model_trace,
            "tool_calls": len(trace), "model_calls": len(model_trace),
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "summary": summary, "summary_sha256": object_hash(summary),
            "input_sha256": object_hash(case), "budget": budget, "run_errors": errors,
            "model_metadata": deepcopy(model.metadata),
            "model_signature": object_hash(model.metadata),
            "controller": deepcopy(controller), "controller_signature": object_hash(controller),
            "guard_events": guard_events, "evidence_summary": summarize_evidence(trace, cfg),
        }

    if mode == "fixed":
        for entry in order[:budget]:
            check(entry["name"], entry["params"])
    # One shared, bounded submission review is allowed after a semantic rejection.
    # It adds a real logged model request, never a tool call or a replacement label.
    for _ in range(budget + 2):
        force = mode == "fixed" or len(trace) >= budget
        request = build_request(summary, trace, budget - len(trace), limit, previous_ranking, cfg, mode == "fixed")
        if submission_feedback is not None:
            request["submission_feedback"] = deepcopy(submission_feedback)
        record = {"request": deepcopy(request)}
        model_trace.append(record)
        tick = time.perf_counter()
        try:
            response = model.generate(deepcopy(request))
            json_text(response)
            if not isinstance(response, dict):
                raise ValueError("Model adapter response must be an object")
            record["response"] = deepcopy(response)
            for key in ("input_tokens", "output_tokens"):
                value = response.get(key)
                if type(value) is not int or value < 0:
                    raise ValueError(f"Missing or invalid {key}")
            input_tokens += response["input_tokens"]
            output_tokens += response["output_tokens"]
            decision = response["output"]
            if isinstance(decision, str):
                decision = json.loads(decision, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(decision, dict):
                raise ValueError("Model must return one JSON object")
            json_text(decision)
            record["decision"] = deepcopy(decision)
            reason = decision.get("reason", "")
            if not isinstance(reason, str):
                raise ValueError("reason must be text")
            if decision.get("action") == "check" and not force:
                previous_ranking = _ranking(decision, limit)
                check(decision.get("name"), decision.get("params", {}))
                continue
            if decision.get("action") != "submit" or "submit" not in request["allowed_actions"]:
                raise ValueError("Unavailable model action")
            ranking = _ranking(decision, limit, submitting=True)
            verdict = decision.get("verdict")
            if not isinstance(verdict, str) or verdict not in (*LABELS, ABSTAIN) or ranking[0] != verdict:
                raise ValueError("Verdict must match the first ranked hypothesis")
            evidence = decision.get("evidence_ids")
            ids = {item["id"]: item for item in trace}
            if (not isinstance(evidence, list) or any(not isinstance(x, str) or x not in ids for x in evidence)
                    or len(set(evidence)) != len(evidence)):
                raise ValueError("Invalid or nonexistent evidence references")
            if verdict != ABSTAIN and (not evidence or any(ids[x]["result"]["status"] != "ok" for x in evidence)):
                raise ValueError("A diagnosis requires successful check evidence")
            issue = submission_issue(verdict, summarize_evidence([ids[x] for x in evidence], cfg)) if cfg["semantic_guard"] else None
            if issue:
                guard_events.append({"event": "unsupported_diagnosis", "proposed_verdict": verdict,
                                     "evidence_ids": evidence, "explanation": issue,
                                     "review_requested": not review_used})
                if not review_used:
                    review_used = True
                    submission_feedback = {"rejected_verdict": verdict, "issue": issue,
                                           "instruction": "Reconsider using actual measurements and cite all required checks. No reference label is provided. Abstain if unresolved."}
                    previous_ranking = ranking[:limit]
                    continue
                return finish(ABSTAIN, evidence, [ABSTAIN], "Unsupported model diagnosis: " + issue)
            return finish(verdict, evidence, ranking, reason)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(record["error"])
            if "response" not in record or any(type(record["response"].get(k)) is not int
                                              or record["response"].get(k) < 0
                                              for k in ("input_tokens", "output_tokens")):
                input_tokens = output_tokens = None
            return finish(reason="Model decision rejected; see model_trace")
        finally:
            record["elapsed_ms"] = (time.perf_counter() - tick) * 1000
    return finish(reason="Decision loop exhausted")


def run_model(case, tools, model, mode="fixed", fixed_order=None, budget=2, session=None):
    """Evaluation-team signature, using the exact same controller as run_agent.

    A supplied empty Session is populated for the evaluator's exception/report
    contract; it never supplies a second model-request or validation path.
    """
    if session is not None and (session.trace or session.model_trace):
        raise ValueError("Unified controller requires a fresh evaluation session")
    prediction = run_agent(case, model, tools, mode, budget, fixed_order)
    if session is not None:
        session.trace, session.model_trace = prediction["trace"], prediction["model_trace"]
        session.errors = prediction["run_errors"]
        session.input_tokens, session.output_tokens = prediction["input_tokens"], prediction["output_tokens"]
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--model", required=True, help="mock or a local model configuration JSON")
    parser.add_argument("--mode", choices=("active", "fixed", "active_single"), default="active")
    parser.add_argument("--budget", type=int, choices=range(3), default=2)
    parser.add_argument("--out", required=True, help="new prediction JSONL file")
    parser.add_argument("--tools-file")
    args = parser.parse_args()
    from .local_model import create_model
    try:
        case, tools = read_json(args.case), load_tools(args.tools_file)
        validate_case(case)
        output = Path(args.out)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        with create_model(args.model, log_dir=output.parent / (output.stem + "-runtime")) as model:
            model.warmup()
            prediction = run_agent(case, model, tools, args.mode, args.budget)
            prediction["input_file_sha256"] = file_hash(args.case)
            prediction["tools_sha256"] = file_hash(tools.__file__)
            prediction["resources"] = model.resource_usage()
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(json_text(prediction) + "\n")
        print(json_text({"out": str(output.resolve()), "verdict": prediction["verdict"],
                         "tool_calls": prediction["tool_calls"], "run_errors": prediction["run_errors"]}))
    except (ValueError, OSError, ImportError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()

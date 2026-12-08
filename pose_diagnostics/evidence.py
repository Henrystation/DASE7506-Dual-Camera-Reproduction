"""Deterministic evidence arithmetic and submission eligibility, never gold labels.

Thresholds inherit the evaluation team's development selection (b80d1aa).
They are configuration, not universal pixel tolerances or learned diagnoses.
The model still chooses checks and its final diagnosis; unsupported diagnoses
become explicit abstentions rather than being replaced by a rule's answer.
"""
from copy import deepcopy
import math

CONTROLLER_VERSION = "evidence-guard-v2"
DEFAULT_SETTINGS = {
    "semantic_guard": True,
    "min_valid_fraction": 0.85,
    "min_mean_confidence": 0.5,
    "max_step_px": 25.0,
    "max_step_ratio": 6.0,
    "epipolar_error_px": 2.0,
    "sync_improvement_px": 1.0,
    "sync_improvement_fraction": 0.5,
}


def settings(overrides=None):
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULT_SETTINGS):
        raise ValueError("Unknown controller setting")
    cfg = DEFAULT_SETTINGS | deepcopy(overrides)
    if type(cfg["semantic_guard"]) is not bool:
        raise ValueError("semantic_guard must be boolean")
    for key, value in cfg.items():
        if key == "semantic_guard":
            continue
        if not number(value) or value < 0:
            raise ValueError("Controller thresholds must be finite and nonnegative")
        if key in ("min_valid_fraction", "min_mean_confidence", "sync_improvement_fraction") and value > 1:
            raise ValueError("Fraction thresholds must lie in [0, 1]")
    return cfg


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def longest_run(indices):
    best = current = 0
    previous = None
    for index in sorted(set(indices)):
        current = current + 1 if previous is not None and index == previous + 1 else 1
        best = max(best, current)
        previous = index
    return best


def summarize_evidence(trace, cfg):
    temporal, quality, geometry = [], [], []
    covered_cameras = set()
    for entry in trace:
        if entry["result"].get("status") != "ok":
            continue
        m, cid = entry["result"]["measurements"], entry["id"]
        if entry["name"] == "scan_frame_offset":
            zero, best, shift = (m.get(k) for k in ("zero_error_px", "best_error_px", "best_shift_frames"))
            if not number(zero) or not number(best) or zero < 0 or best < 0 or type(shift) is not int:
                continue
            improvement = zero - best
            fraction = improvement / zero if zero > 0 else 0.0
            temporal.append({"evidence_id": cid, "zero_error_px": zero, "best_error_px": best,
                             "best_shift_frames": shift, "absolute_improvement_px": improvement,
                             "relative_improvement": fraction,
                             "substantial_improvement": improvement >= cfg["sync_improvement_px"] and fraction >= cfg["sync_improvement_fraction"],
                             "best_residual_within_limit": best <= cfg["epipolar_error_px"],
                             "zero_residual_within_limit": zero <= cfg["epipolar_error_px"],
                             "input_was_modified": False})
        elif entry["name"] == "inspect_keypoints":
            for camera, info in m.get("cameras", {}).items():
                joints = info.get("joints", {})
                complete = bool(joints) and info.get("frame_count", 0) > 0
                for joint, stats in joints.items():
                    valid, confidence = stats.get("valid_fraction"), stats.get("mean_confidence")
                    step, usual = stats.get("max_step_px"), stats.get("median_step_px")
                    complete = complete and number(valid) and number(confidence)
                    ratio = step / usual if number(step) and number(usual) and usual > 0 else None
                    flags = []
                    if number(valid) and valid < cfg["min_valid_fraction"]:
                        flags.append("missing_observations")
                    if number(confidence) and confidence < cfg["min_mean_confidence"]:
                        flags.append("low_confidence")
                    if number(step) and number(usual) and step > cfg["max_step_px"] and step > cfg["max_step_ratio"] * usual:
                        flags.append("abrupt_jump")
                    quality.append({"evidence_id": cid, "camera": camera, "joint": joint,
                                    "valid_fraction": valid, "mean_confidence": confidence,
                                    "max_step_px": step, "median_step_px": usual, "step_ratio": ratio,
                                    "missing_count": stats.get("missing_count"),
                                    "longest_missing_run": longest_run(stats.get("missing_frame_indices", [])),
                                    "flags": flags})
                if complete:
                    covered_cameras.add(camera)
        elif entry["name"] == "check_calibration":
            geometry.append({"evidence_id": cid, "window": m.get("window"),
                             "mean_epipolar_error_px": m.get("mean_epipolar_error_px"),
                             "max_epipolar_error_px": m.get("max_epipolar_error_px")})
    return {"temporal": temporal, "keypoints": quality, "geometry": geometry,
            "keypoint_cameras_measured": sorted(covered_cameras),
            "keypoint_anomalies": [q for q in quality if q["flags"]],
            "note": "ok means measurement success. Offset search does not repair or mutate the original input."}


def submission_issue(verdict, facts):
    """Return why available *cited* evidence cannot support this diagnosis."""
    if verdict == "insufficient_evidence":
        return None
    temporal, anomalies = facts["temporal"], facts["keypoint_anomalies"]
    quality_complete = set(facts["keypoint_cameras_measured"]) == {"left", "right"}
    if verdict == "keypoint_fault":
        return None if anomalies else "No cited keypoint check establishes missing, low-confidence or abruptly displaced joints."
    if verdict == "sync_offset":
        supported = any(t["best_shift_frames"] != 0 and t["substantial_improvement"] and t["best_residual_within_limit"] for t in temporal)
        if anomalies:
            return "Localized keypoint anomalies are unresolved; a temporal diagnosis alone is not established."
        return None if supported else "Nonzero best shift alone is insufficient; require substantial error improvement and a low corrected residual."
    if verdict == "normal":
        if not quality_complete:
            return "Normality requires measured joint quality from both cameras."
        if anomalies:
            return "Measured missing, low-confidence or abruptly displaced joints contradict normality."
        supported = any(t["best_shift_frames"] == 0 and t["zero_residual_within_limit"] for t in temporal)
        return None if supported else "Normality requires a low residual at the original zero-offset pairing, not only after a virtual correction."
    if verdict == "calibration_mismatch":
        if not quality_complete or anomalies:
            return "Inspect both cameras to distinguish persistent geometry error from localized keypoint faults."
        supported = any(not t["best_residual_within_limit"] and not t["substantial_improvement"] for t in temporal)
        return None if supported else "Cited offset search does not establish persistent geometry error after unsuccessful temporal correction."
    return "Unknown diagnosis"


def may_submit(trace, facts, cfg, remaining, fixed=False):
    if fixed or remaining <= 0:
        return True
    if not trace:
        return False
    if not cfg["semantic_guard"]:
        return True
    if all(t["result"]["status"] != "ok" for t in trace):
        return True  # Permit an honest abstention on failed/insufficient measurements.
    return any(submission_issue(v, facts) is None for v in
               ("normal", "sync_offset", "calibration_mismatch", "keypoint_fault"))

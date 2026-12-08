"""Read-only measurements for a dual-camera case."""

import math
from collections import defaultdict
from statistics import median


LOW_CONFIDENCE_THRESHOLD = 0.5


def _points(frame):
    return {
        joint: tuple(observation["xy_px"])
        for joint, observation in frame["keypoints"].items()
        if observation is not None
        and observation["confidence"] > 0
        and all(math.isfinite(value) for value in observation["xy_px"])
    }


def _knee_angle(points, side):
    names = [f"{side}_{joint}" for joint in ("hip", "knee", "ankle")]
    if any(name not in points for name in names):
        return None
    hip, knee, ankle = (points[name] for name in names)
    ax, ay = hip[0] - knee[0], hip[1] - knee[1]
    bx, by = ankle[0] - knee[0], ankle[1] - knee[1]
    if (ax == ay == 0) or (bx == by == 0):
        return None
    return math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


def _summarize_stream(frames):
    times = [frame["time_s"] for frame in frames]
    periods = [later - earlier for earlier, later in zip(times, times[1:]) if later > earlier]
    points = [_points(frame) for frame in frames]
    knee_steps = []
    for side in ("left", "right"):
        angles = [_knee_angle(frame, side) for frame in points]
        knee_steps.extend(
            abs(later - earlier)
            for earlier, later in zip(angles, angles[1:])
            if earlier is not None and later is not None
        )
    return {
        "frame_count": len(frames),
        "duration_s": round(times[-1] - times[0], 6) if times else 0.0,
        "median_fps": round(1 / median(periods), 3) if periods else None,
        "observed_keypoints": sum(len(frame) for frame in points),
        "max_image_knee_step_deg": round(max(knee_steps), 6) if knee_steps else None,
    }


def summarize(case):
    """Describe the observations without using fault labels or temporal matching."""
    return {
        "case_id": case["case_id"],
        "streams": {side: _summarize_stream(case["streams"][side]) for side in ("left", "right")},
    }


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _multiply(a, b):
    columns = tuple(zip(*b, strict=True))
    return tuple(tuple(_dot(row, column) for column in columns) for row in a)


def _cross(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


def _inverse(matrix):
    a, b, c = matrix
    cofactors = _cross(b, c), _cross(c, a), _cross(a, b)
    determinant = _dot(a, cofactors[0])
    if determinant == 0:
        return None
    return tuple(tuple(value / determinant for value in row) for row in zip(*cofactors))


def _fundamental_matrix(cameras):
    left, right = cameras["left"], cameras["right"]
    inv_left, inv_right = _inverse(left["K"]), _inverse(right["K"])
    if inv_left is None or inv_right is None:
        return None
    # Convert the two world-to-camera poses into the left-to-right transform.
    rotation = _multiply(right["R"], tuple(zip(*left["R"], strict=True)))
    translation = tuple(
        value - _dot(row, left["t_m"])
        for value, row in zip(right["t_m"], rotation, strict=True)
    )
    baseline = math.hypot(*translation)
    if baseline <= 1e-12:
        return None
    x, y, z = (value / baseline for value in translation)
    skew = ((0, -z, y), (z, 0, -x), (-y, x, 0))
    return _multiply(tuple(zip(*inv_right)), _multiply(skew, _multiply(rotation, inv_left)))


def _epipolar_error(fundamental, transposed, left, right):
    left = (*left, 1.0)
    right = (*right, 1.0)
    right_line = tuple(_dot(row, left) for row in fundamental)
    left_line = tuple(_dot(row, right) for row in transposed)
    right_norm = math.hypot(*right_line[:2])
    left_norm = math.hypot(*left_line[:2])
    if right_norm == 0 or left_norm == 0:
        return None
    return 0.5 * abs(_dot(right, right_line)) * (1.0 / right_norm + 1.0 / left_norm)


def _shared_errors(left_frames, right_frames, indices, shifts, fundamental):
    right_points = [_points(frame) for frame in right_frames]
    transposed = tuple(zip(*fundamental))
    scores = [[] for _ in shifts]
    frame_pair_count = 0
    for i in indices:
        frame_supported = False
        for joint, left in _points(left_frames[i]).items():
            errors = []
            for shift in shifts:
                right = right_points[i + shift].get(joint)
                error = _epipolar_error(fundamental, transposed, left, right) if right else None
                if error is None:
                    break
                errors.append(error)
            else:
                # Score a joint only if every candidate can use that observation.
                frame_supported = True
                for values, error in zip(scores, errors, strict=True):
                    values.append(error)
        frame_pair_count += frame_supported
    return frame_pair_count, scores


def _scan_frame_offset(case, limit):
    measurements = {
        "max_shift_frames": limit,
        "zero_error_px": None,
        "best_shift_frames": None,
        "best_error_px": None,
        "candidates": [],
    }
    result = {"status": "insufficient_data", "measurements": measurements}
    left, right = case["streams"]["left"], case["streams"]["right"]
    indices = range(limit, min(len(left), len(right) - limit))
    if indices.stop - indices.start < 2:
        measurements["reason"] = "insufficient_frame_overlap"
        return result

    fundamental = _fundamental_matrix(case["cameras"])
    if fundamental is None:
        measurements["reason"] = "degenerate_calibration"
        return result

    shifts = range(-limit, limit + 1)
    frame_pairs, errors = _shared_errors(left, right, indices, shifts, fundamental)
    means = [math.fsum(values) / len(values) if values else None for values in errors]
    measurements["candidates"] = [
        {
            "shift_frames": shift,
            "frame_pair_count": frame_pairs,
            "joint_pair_count": len(values),
            "mean_epipolar_error_px": mean,
        }
        for shift, values, mean in zip(shifts, errors, means, strict=True)
    ]
    measurements["zero_error_px"] = means[limit]
    if frame_pairs < 2:
        measurements["reason"] = "insufficient_keypoint_overlap"
        return result

    best = min(means)
    tied = [
        shift
        for shift, mean in zip(shifts, means, strict=True)
        if math.isclose(mean, best, rel_tol=1e-12, abs_tol=1e-9)
    ]
    if len(tied) > 1:
        measurements["reason"] = "ambiguous_offset"
        measurements["tied_shifts_frames"] = tied
        return result

    measurements["best_shift_frames"] = tied[0]
    measurements["best_error_px"] = best
    result["status"] = "ok"
    return result


def _epipolar_statistics(errors):
    return {
        "joint_pair_count": len(errors),
        "mean_epipolar_error_px": math.fsum(errors) / len(errors) if errors else None,
        "median_epipolar_error_px": median(errors) if errors else None,
        "max_epipolar_error_px": max(errors, default=None),
    }


def _check_calibration(case, window):
    left, right = case["streams"]["left"], case["streams"]["right"]
    pairable = min(len(left), len(right))
    midpoint = pairable // 2
    start = midpoint if window == "second_half" else 0
    stop = midpoint if window == "first_half" else pairable
    measurements = {
        "window": window,
        "unit": "px",
        "frame_index_start": start,
        "frame_index_stop": stop,
        "frame_pair_count": 0,
        **_epipolar_statistics([]),
        "by_joint": {},
    }
    result = {"status": "insufficient_data", "measurements": measurements}
    if start == stop:
        measurements["reason"] = "insufficient_frame_overlap"
        return result

    fundamental = _fundamental_matrix(case["cameras"])
    if fundamental is None:
        measurements["reason"] = "degenerate_calibration"
        return result

    transposed = tuple(zip(*fundamental))
    errors_by_joint = defaultdict(list)
    for i in range(start, stop):
        left_points, right_points = _points(left[i]), _points(right[i])
        frame_supported = False
        for joint in sorted(left_points.keys() & right_points.keys()):
            error = _epipolar_error(fundamental, transposed, left_points[joint], right_points[joint])
            if error is not None:
                errors_by_joint[joint].append(error)
                frame_supported = True
        measurements["frame_pair_count"] += frame_supported

    if not errors_by_joint:
        measurements["reason"] = "insufficient_keypoint_overlap"
        return result

    measurements.update(_epipolar_statistics(
        [error for errors in errors_by_joint.values() for error in errors]
    ))
    measurements["by_joint"] = {
        joint: _epipolar_statistics(errors) for joint, errors in sorted(errors_by_joint.items())
    }
    result["status"] = "ok"
    return result


def _inspect_joint(frames, observations, joint):
    positions = [points.get(joint) for points in observations]
    missing = [i for i, position in enumerate(positions) if position is None]
    confidences = [
        (i, frames[i]["keypoints"][joint]["confidence"])
        for i, position in enumerate(positions)
        if position is not None
    ]
    low = [i for i, confidence in confidences if confidence < LOW_CONFIDENCE_THRESHOLD]
    steps = [
        (math.dist(before, after), i)
        for i, (before, after) in enumerate(zip(positions, positions[1:]), start=1)
        if before is not None and after is not None
    ]
    max_step, peak_index = max(steps, key=lambda item: item[0], default=(None, None))
    return {
        "observed_count": len(confidences),
        "missing_count": len(missing),
        "valid_fraction": len(confidences) / len(frames),
        "mean_confidence": (
            math.fsum(confidence for _, confidence in confidences) / len(confidences)
            if confidences else None
        ),
        "low_confidence_count": len(low),
        "missing_frame_indices": missing,
        "low_confidence_frame_indices": low,
        "step_count": len(steps),
        "median_step_px": median(step for step, _ in steps) if steps else None,
        "max_step_px": max_step,
        "max_step_end_frame_index": peak_index,
        "max_step_end_time_s": frames[peak_index]["time_s"] if peak_index is not None else None,
    }


def _inspect_keypoints(case, camera):
    sides = ("left", "right") if camera == "both" else (camera,)
    measurements = {
        "camera": camera,
        "unit": "px",
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "cameras": {},
    }
    for side in sides:
        frames = case["streams"][side]
        observations = [_points(frame) for frame in frames]
        joints = sorted({joint for frame in frames for joint in frame["keypoints"]})
        measurements["cameras"][side] = {
            "frame_count": len(frames),
            "observed_keypoint_count": sum(len(points) for points in observations),
            "joints": {joint: _inspect_joint(frames, observations, joint) for joint in joints},
        }

    if not any(stream["observed_keypoint_count"] for stream in measurements["cameras"].values()):
        measurements["reason"] = "insufficient_keypoint_observations"
        return {"status": "insufficient_data", "measurements": measurements}
    return {"status": "ok", "measurements": measurements}


def _parameter(params, key, default):
    if not isinstance(params, dict) or params.keys() - {key}:
        raise ValueError(f"Expected only the optional {key} parameter")
    return params.get(key, default)


def run_check(case, name, params):
    """Run a check using only case observations and declared parameters."""
    if name == "scan_frame_offset":
        limit = _parameter(params, "max_shift_frames", 3)
        if type(limit) is not int or limit < 0:
            raise ValueError("max_shift_frames must be a non-negative integer")
        return _scan_frame_offset(case, limit)
    if name == "check_calibration":
        window = _parameter(params, "window", "all")
        if window not in ("all", "first_half", "second_half"):
            raise ValueError("window must be all, first_half, or second_half")
        return _check_calibration(case, window)
    if name == "inspect_keypoints":
        camera = _parameter(params, "camera", "both")
        if camera not in ("both", "left", "right"):
            raise ValueError("camera must be both, left, or right")
        return _inspect_keypoints(case, camera)
    raise ValueError(f"Unsupported check: {name!r}")

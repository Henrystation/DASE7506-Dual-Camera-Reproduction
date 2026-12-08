"""Validate a generated benchmark from its published files, without the generator."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


LABELS = {"normal", "sync_offset", "calibration_mismatch", "keypoint_fault"}
CAMERAS = {"left", "right"}
JOINTS = {"left_hip", "left_knee", "left_ankle"}


class ValidationError(ValueError):
    """Identify the offending case, file or field in a validation failure."""


def require(condition, where, explanation):
    if not condition:
        raise ValidationError(f"{where}: {explanation}")


def parse_json(raw, where):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, where, f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValidationError(f"{where}: invalid JSON number {value}")

    try:
        return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValidationError(f"{where}: {exc}") from exc


def exact_keys(value, expected, where):
    require(isinstance(value, dict), where, "expected a JSON object")
    missing = set(expected) - value.keys()
    extra = value.keys() - set(expected)
    require(not missing and not extra, where,
            f"missing keys {sorted(missing)}, unexpected keys {sorted(extra)}")


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def vector(value, length, where):
    require(isinstance(value, list) and len(value) == length and all(map(numeric, value)),
            where, f"expected {length} finite numbers")


def validate_camera(camera, where):
    exact_keys(camera, {"K", "R", "t_m"}, where)
    for matrix_name in ("K", "R"):
        matrix = camera[matrix_name]
        require(isinstance(matrix, list) and len(matrix) == 3, where, f"invalid {matrix_name} matrix")
        for row in matrix:
            vector(row, 3, f"{where}.{matrix_name}")
    intrinsics, rotation = camera["K"], camera["R"]
    require(intrinsics[0][0] > 0 and intrinsics[1][1] > 0 and intrinsics[1][0] == 0
            and intrinsics[2] == [0, 0, 1],
            where, "invalid pinhole intrinsics")
    for i in range(3):
        for j in range(i + 1):
            dot = sum(a * b for a, b in zip(rotation[i], rotation[j]))
            require(abs(dot - (i == j)) < 1e-5, where, "R is not orthonormal")
    a, b, c = rotation
    det = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    require(abs(det - 1) < 1e-5, where, "R must be a proper world-to-camera rotation")
    vector(camera["t_m"], 3, f"{where}.t_m")


def validate_observation(case, case_id, frame_count, fps):
    exact_keys(case, {"case_id", "schema_version", "streams", "cameras"}, case_id)
    require(type(case["schema_version"]) is int and case["schema_version"] == 1
            and case["case_id"] == case_id, case_id, "incorrect schema_version or case_id")
    for name in ("streams", "cameras"):
        exact_keys(case[name], CAMERAS, f"{case_id}.{name}")
    for side in sorted(CAMERAS):
        validate_camera(case["cameras"][side], f"{case_id}.cameras.{side}")
        stream = case["streams"][side]
        require(isinstance(stream, list) and len(stream) == frame_count,
                case_id, f"{side} must have {frame_count} frames")
        for i, frame in enumerate(stream):
            where = f"{case_id}.{side}[{i}]"
            exact_keys(frame, {"time_s", "keypoints"}, where)
            require(numeric(frame["time_s"]) and abs(frame["time_s"] - i / fps) < 1e-5,
                    where, "timestamp does not match the acquisition clock")
            exact_keys(frame["keypoints"], JOINTS, where)
            for joint, observation in frame["keypoints"].items():
                if observation is None:
                    continue
                exact_keys(observation, {"xy_px", "confidence"}, f"{where}.{joint}")
                vector(observation["xy_px"], 2, f"{where}.{joint}.xy_px")
                confidence = observation["confidence"]
                require(numeric(confidence) and 0 <= confidence <= 1,
                        where, f"invalid confidence for {joint}")
    left_times = [f["time_s"] for f in case["streams"]["left"]]
    right_times = [f["time_s"] for f in case["streams"]["right"]]
    require(left_times == right_times, case_id, "left and right acquisition clocks differ")


def matrix_vector(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def verify_clean_geometry(case):
    """Measure right-image point-to-epipolar-line distance for every clean stereo pair."""
    case_id = case["case_id"]
    left, right = (case["cameras"][side] for side in ("left", "right"))
    left_to_world = list(zip(*left["R"]))
    left_origin = matrix_vector(left_to_world, [-v for v in left["t_m"]])
    baseline = [v + t for v, t in zip(matrix_vector(right["R"], left_origin), right["t_m"])]
    require(math.hypot(*baseline) > 1e-6, case_id, "coincident camera centers")
    kl, kr = left["K"], right["K"]
    for i, (lf, rf) in enumerate(zip(case["streams"]["left"], case["streams"]["right"])):
        for joint in sorted(JOINTS):
            lp, rp = lf["keypoints"][joint], rf["keypoints"][joint]
            require(lp is not None and rp is not None, case_id, f"missing clean {joint} at frame {i}")
            u, v = lp["xy_px"]
            y = (v - kl[1][2]) / kl[1][1]
            x = (u - kl[0][2] - kl[0][1] * y) / kl[0][0]
            ray = matrix_vector(right["R"], matrix_vector(left_to_world, [x, y, 1]))
            bx, by, bz = baseline
            dx, dy, dz = ray
            nx, ny, nz = by * dz - bz * dy, bz * dx - bx * dz, bx * dy - by * dx
            # K_right^-T transforms the plane normal to an image line.
            a = nx / kr[0][0]
            b = (ny - kr[0][1] * a) / kr[1][1]
            c = nz - kr[0][2] * a - kr[1][2] * b
            length = math.hypot(a, b)
            require(length > 1e-12, case_id, f"degenerate epipolar line at frame {i}")
            right_u, right_v = rp["xy_px"]
            error = abs(a * right_u + b * right_v + c) / length
            require(error <= 1e-3, case_id, f"clean {joint} frame {i} has {error:.6g} px epipolar error")


def verify_shift(clean, altered, injection):
    case_id = altered["case_id"]
    exact_keys(injection, {"camera", "shift_frames", "boundary"}, case_id)
    shift = injection["shift_frames"]
    left, right = altered["streams"]["left"], altered["streams"]["right"]
    require(injection["camera"] == "right" and injection["boundary"] == "analytic_extension",
            case_id, "expected a right-camera offset with analytic boundary extension")
    require(type(shift) is int and 0 < abs(shift) < len(right) - 1, case_id, "invalid signed frame offset")
    require(clean["cameras"] == altered["cameras"] and clean["streams"]["left"] == left,
            case_id, "sync injection changed the left stream or camera parameters")
    normal_right = clean["streams"]["right"]
    require([f["time_s"] for f in normal_right] == [f["time_s"] for f in right],
            case_id, "sync injection changed the right acquisition times")
    changed = False
    for j, frame in enumerate(right):
        i = j - shift
        if 0 <= i < len(right):
            points = frame["keypoints"]
            require(points == normal_right[i]["keypoints"], case_id,
                    f"right[{j}] does not match clean right[{i}] for signed offset {shift}")
            changed |= points != normal_right[j]["keypoints"]
        require(all(p is not None for p in frame["keypoints"].values()), case_id,
                f"unexpected dropout in shifted right[{j}]")
    require(changed, case_id, "shift did not change any overlapping observation")


def verify_calibration(clean, altered, injection):
    case_id = altered["case_id"]
    exact_keys(injection, {"camera", "parameter", "delta_m"}, case_id)
    require(injection["camera"] == "right" and injection["parameter"] == "t_m",
            case_id, "expected a right-camera translation offset")
    delta = injection["delta_m"]
    vector(delta, 3, f"{case_id}.delta_m")
    require(delta[0] == delta[2] == 0 and delta[1] != 0, case_id,
            "expected a nonzero vertical translation offset")
    require(altered["streams"] == clean["streams"], case_id, "calibration injection changed observations")
    require(altered["cameras"]["left"] == clean["cameras"]["left"], case_id,
            "calibration injection changed left camera")
    original = clean["cameras"]["right"]
    expected = dict(original, t_m=[round(x + d, 9) for x, d in zip(original["t_m"], delta)])
    require(altered["cameras"]["right"] == expected, case_id, "right camera differs from declared calibration")


def verify_keypoints(clean, altered, injection):
    case_id = altered["case_id"]
    require(isinstance(injection, dict), case_id, "keypoint injection must be an object")
    mode = injection.get("mode")
    require(mode in ("drift", "dropout"), case_id, "unknown keypoint fault mode")
    keys = {"camera", "joint", "start_frame", "end_frame_exclusive", "mode"}
    if mode == "drift":
        keys.add("delta_px")
    exact_keys(injection, keys, case_id)
    target, joint = injection["camera"], injection["joint"]
    require(target in ("left", "right") and isinstance(joint, str) and joint in JOINTS,
            case_id, "invalid fault camera or joint")
    start, end = injection["start_frame"], injection["end_frame_exclusive"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(clean["streams"][target]),
            case_id, "invalid fault frame interval")
    if mode == "drift":
        vector(injection["delta_px"], 2, f"{case_id}.delta_px")
        require(any(injection["delta_px"]), case_id, "drift must move a keypoint")
    require(altered["cameras"] == clean["cameras"], case_id, "keypoint injection changed camera parameters")
    for side in sorted(CAMERAS):
        for i, (source, actual) in enumerate(zip(clean["streams"][side], altered["streams"][side])):
            expected = source
            if side == target and start <= i < end:
                replacement = None
                if mode == "drift":
                    original = source["keypoints"][joint]
                    new_xy = [round(x + d, 5) for x, d in zip(original["xy_px"], injection["delta_px"])]
                    replacement = dict(original, xy_px=new_xy)
                expected = dict(source, keypoints=dict(source["keypoints"], **{joint: replacement}))
            require(actual == expected, case_id, f"{mode} differs from reference at {side}[{i}]")


def load_cases(directory, manifest, frame_count, fps):
    entries = manifest["cases"]
    require(isinstance(entries, list) and entries, directory, "manifest has no cases")
    cases = {}
    files = set()
    for entry in entries:
        exact_keys(entry, {"case_id", "path", "sha256"}, "manifest entry")
        case_id = entry["case_id"]
        require(isinstance(case_id, str) and re.fullmatch(r"case-[0-9a-f]{16}", case_id),
                directory, f"expected an opaque case identifier, got {case_id!r}")
        require(case_id not in cases, case_id, "duplicate case ID in manifest")
        relative_path = f"cases/{case_id}.json"
        require(entry["path"] == relative_path, case_id, "unexpected or identifying case path")
        raw = (directory / relative_path).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == entry["sha256"], case_id, "SHA-256 differs from case bytes")
        case = parse_json(raw.decode("utf-8"), relative_path)
        validate_observation(case, case_id, frame_count, fps)
        cases[case_id] = case
        files.add(relative_path)
    disk = {f.relative_to(directory).as_posix() for f in (directory / "cases").rglob("*") if f.is_file()}
    require(disk == files, directory, f"case files differ from manifest: {sorted(disk ^ files)}")
    require(list(cases) == sorted(cases), directory, "manifest cases do not follow frozen case ID order")
    return cases


def load_groups(directory, case_ids):
    path = directory / "references.jsonl"
    ids, groups = set(), defaultdict(list)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"{path.name}:{line_number}"
        row = parse_json(line, where)
        exact_keys(row, {"case_id", "source_clip_id", "rig_id", "label", "injection"}, where)
        for name in ("case_id", "source_clip_id", "rig_id", "label"):
            require(isinstance(row[name], str) and row[name].strip(), where, f"invalid {name}")
        case_id = row["case_id"]
        require(case_id not in ids, where, f"duplicate reference case ID {case_id}")
        require(row["label"] in LABELS, where, f"invalid label {row['label']!r}")
        require(isinstance(row["injection"], dict), where, "expected injection object")
        ids.add(case_id)
        groups[row["source_clip_id"]].append(row)
    require(case_ids == ids, path, f"case/reference ID mismatch: {sorted(case_ids ^ ids)}")
    return groups


def rig_geometry(cameras):
    # Store numbers rather than JSON text so 0, -0.0, and 0.0 denote one geometry.
    extrinsics, intrinsics = [], []
    for side in ("left", "right"):
        camera = cameras[side]
        extrinsics.extend(v for row in camera["R"] for v in row)
        extrinsics.extend(camera["t_m"])
        intrinsics.extend(v for row in camera["K"] for v in row)
    return tuple(round(v, 8) for v in extrinsics), tuple(round(v, 8) for v in intrinsics)


def validate_dataset(directory):
    """Return public counts plus private indices used for checking group separation."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = parse_json(manifest_path.read_text(encoding="utf-8"), manifest_path)
    exact_keys(manifest, {"schema_version", "kind", "status", "split", "data_version", "cases"}, manifest_path)
    require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
            and manifest["kind"] == "synthetic_benchmark" and manifest["status"] == "frozen",
            manifest_path, "unexpected manifest version, kind or status")
    require(isinstance(manifest["data_version"], str) and bool(manifest["data_version"].strip()),
            manifest_path, "expected a data version")
    split = manifest["split"]
    require(split in ("development", "test"), manifest_path, "invalid split")
    generation_path = directory / "generation.json"
    settings = parse_json(generation_path.read_text(encoding="utf-8"), generation_path)
    exact_keys(settings, {"schema_version", "generator_version", "split", "seed", "speed_scale", "rig_set",
                          "source_count", "fps", "frames", "image_size_px", "world_axes", "projection"},
               generation_path)
    require(type(settings["schema_version"]) is int and settings["schema_version"] == 1
            and settings["generator_version"] == "chang-v1" and settings["split"] == split,
            generation_path, "unexpected generation schema, version, or split")
    require(type(settings["seed"]) is int and numeric(settings["speed_scale"]) and settings["speed_scale"] > 0
            and settings["rig_set"] in ("standard", "wide"), generation_path, "invalid generation parameters")
    vector(settings["image_size_px"], 2, generation_path)
    require(all(type(n) is int and n > 0 for n in settings["image_size_px"])
            and all(isinstance(settings[k], str) and settings[k] for k in ("world_axes", "projection")),
            generation_path, "invalid coordinate or image metadata")
    frame_count, fps = settings["frames"], settings["fps"]
    require(type(frame_count) is int and frame_count >= 3 and numeric(fps) and fps > 0,
            generation_path, "invalid frames or fps")
    cases = load_cases(directory, manifest, frame_count, fps)
    groups = load_groups(directory, set(cases))
    require(type(settings.get("source_count")) is int and settings["source_count"] == len(groups),
            generation_path, "source_count differs from references")
    expected_count = len(groups) == 2 if split == "development" else 10 <= len(groups) <= 20
    require(expected_count, directory, f"unexpected {split} source count: {len(groups)}")
    rigs, counts = {}, Counter()
    shifts, translations, modes, durations = set(), set(), set(), set()
    for source_id, rows in groups.items():
        by_label = {r["label"]: r for r in rows}
        require(len(rows) == 4 and set(by_label) == LABELS, source_id,
                "expected exactly one clean case and one of each fault")
        rig_id = rows[0]["rig_id"]
        require(all(r["rig_id"] == rig_id for r in rows), source_id, "one source group has multiple rigs")
        normal = by_label["normal"]
        exact_keys(normal["injection"], set(), normal["case_id"])
        clean = cases[normal["case_id"]]
        verify_clean_geometry(clean)
        geometry = rig_geometry(clean["cameras"])
        require(rigs.setdefault(rig_id, geometry) == geometry, source_id, "a rig ID has conflicting geometry")
        checks = {"sync_offset": verify_shift, "calibration_mismatch": verify_calibration,
                  "keypoint_fault": verify_keypoints}
        for label, check in checks.items():
            ref = by_label[label]
            check(clean, cases[ref["case_id"]], ref["injection"])
        shifts.add(by_label["sync_offset"]["injection"]["shift_frames"])
        translations.add(abs(by_label["calibration_mismatch"]["injection"]["delta_m"][1]))
        keypoint = by_label["keypoint_fault"]["injection"]
        modes.add(keypoint["mode"])
        durations.add(keypoint["end_frame_exclusive"] - keypoint["start_frame"])
        counts.update(by_label.keys())
    require(len(rigs) >= 2 and len({extrinsics for extrinsics, _ in rigs.values()}) == len(rigs),
            directory, "expected distinct physical layouts for the split's rig IDs")
    require(modes == {"drift", "dropout"}, directory, "keypoint cases must include drift and dropout")
    if split == "development":
        require(shifts == {-2, 2}, directory, "expected development examples with both signed two-frame offsets")
    else:
        require(len({abs(k) for k in shifts}) >= 2 and len(translations) >= 2 and len(durations) >= 2,
                directory, "test set must vary frame offset, calibration magnitude, and keypoint fault duration")
    entries = sorted(manifest["cases"], key=lambda row: row["case_id"])
    references = sorted((r for rows in groups.values() for r in rows), key=lambda row: row["case_id"])
    payload = {"generation": settings, "cases": entries, "references": references}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(manifest["data_version"] == "chang-v1-" + hashlib.sha256(canonical).hexdigest(),
            manifest_path, "data_version does not bind the case hashes, settings and references")
    summary = {"split": split, "data_version": manifest["data_version"], "cases": len(cases),
               "label_counts": dict(sorted(counts.items())), "sources": len(groups), "rigs": len(rigs),
               "shift_frames": sorted(shifts), "keypoint_modes": sorted(modes)}
    return summary, set(cases), set(groups), rigs


def validate(data, development=None):
    result, ids, sources, rigs = validate_dataset(data)
    if development is None:
        if result["split"] == "test":
            result["development_overlap_checked"] = False
        return result
    dev, dev_ids, dev_sources, dev_rigs = validate_dataset(development)
    require(result["split"] == "test" and dev["split"] == "development", data,
            "--development requires a test dataset and a development comparison dataset")
    require(not (ids & dev_ids), data, f"case IDs overlap development: {sorted(ids & dev_ids)}")
    require(not (sources & dev_sources), data, f"source trajectories overlap development: {sorted(sources & dev_sources)}")
    for rig_id in rigs.keys() & dev_rigs.keys():
        require(rigs[rig_id] == dev_rigs[rig_id], data, f"rig {rig_id} has inconsistent geometry across splits")
    dev_layouts = {extrinsics for extrinsics, _ in dev_rigs.values()}
    unseen = sorted(key for key, (extrinsics, _) in rigs.items() if extrinsics not in dev_layouts)
    require(unseen, data, "test contains no physical camera layout unseen during development")
    result["development_overlap_checked"] = True
    result["unseen_test_rigs"] = unseen
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="dataset directory")
    parser.add_argument("--development", type=Path, help="development directory for a test split comparison")
    args = parser.parse_args()
    try:
        result = validate(args.data, args.development)
    except (OSError, UnicodeError, ValidationError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

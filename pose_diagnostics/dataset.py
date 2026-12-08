"""Generate a reproducible synthetic split for the dual-camera diagnostics benchmark."""

import argparse
import copy
import hashlib
import json
import math
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from .synthesis import FPS, FRAMES, Motion, cameras_for, render_stream


GENERATOR_VERSION = "chang-v1"
SOURCE_COUNTS = {"development": 2, "test": 10}
LABELS = ("normal", "sync_offset", "calibration_mismatch", "keypoint_fault")


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encoded(value, *, indent=None):
    return (json.dumps(value, indent=indent, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def encoded_case(case):
    """Match the team's example layout, with one full frame per line."""
    lines = ["{", '  "schema_version": 1,', '  "case_id": ' + json.dumps(case["case_id"]) + ",",
             '  "cameras": {']
    cameras = [f'    "{side}": ' + json.dumps(camera, allow_nan=False) for side, camera in case["cameras"].items()]
    lines.extend([",\n".join(cameras), "  },", '  "streams": {'])
    streams = []
    for side, frames in case["streams"].items():
        frame_lines = ["      " + json.dumps(frame, allow_nan=False) for frame in frames]
        streams.append(f'    "{side}": [\n' + ",\n".join(frame_lines) + "\n    ]")
    lines.extend([",\n".join(streams), "  }", "}"])
    return ("\n".join(lines) + "\n").encode("utf-8")


def injection_for(label, split, index):
    if label == "normal":
        return {}
    if label == "sync_offset":
        shifts = (2, -2) if split == "development" else (1, -2, 3, -1, 2, -3)
        return {"camera": "right", "shift_frames": shifts[index % len(shifts)], "boundary": "analytic_extension"}
    if label == "calibration_mismatch":
        deltas = (0.052, -0.087) if split == "development" else (-0.035, 0.055, -0.075, 0.095, -0.115)
        return {"camera": "right", "parameter": "t_m", "delta_m": [0, deltas[index % len(deltas)], 0]}
    if label != "keypoint_fault":
        raise ValueError(f"Unknown label: {label}")
    camera = ("right", "left", "left", "right")[index % 4]
    start = 13 + (index * 7) % 17
    length = (11, 15, 9, 13, 8)[index % 5]
    injection = {
        "camera": camera, "joint": "left_knee", "start_frame": start, "end_frame_exclusive": start + length,
        "mode": "dropout" if index % 2 else "drift",
    }
    if injection["mode"] == "drift":
        injection["delta_px"] = [(-1) ** (index // 2) * (15 + index), 22 + 2 * index]
    return injection


def make_variant(case_id, cameras, streams, motion, label, injection):
    # Each clean case is projected once. Each variant edits a private copy.
    case = {"schema_version": 1, "case_id": case_id,
            "cameras": copy.deepcopy(cameras), "streams": copy.deepcopy(streams)}
    if label == "sync_offset":
        case["streams"]["right"] = render_stream(motion, cameras["right"], injection["shift_frames"])
    elif label == "calibration_mismatch":
        camera = case["cameras"][injection["camera"]]
        camera["t_m"] = [round(a + b, 9) for a, b in zip(camera["t_m"], injection["delta_m"])]
    elif label == "keypoint_fault":
        frames = case["streams"][injection["camera"]]
        for frame in frames[injection["start_frame"]:injection["end_frame_exclusive"]]:
            keypoints = frame["keypoints"]
            joint = injection["joint"]
            if injection["mode"] == "dropout":
                keypoints[joint] = None
            else:
                xy = keypoints[joint]["xy_px"]
                keypoints[joint]["xy_px"] = [round(a + b, 5) for a, b in zip(xy, injection["delta_px"])]
    return case


def write_split(directory, config):
    split, seed = config["split"], config["seed"]
    (directory / "cases").mkdir()
    # Allocate IDs from unlabeled slots. Their random assignment is independent
    # of motion, injection parameters and path order.
    count = config["source_count"] * len(LABELS)
    ids = ["case-" + fingerprint(["case", GENERATOR_VERSION, split, seed, slot])[:16] for slot in range(count)]
    random.Random(fingerprint(["assignment", split, seed])).shuffle(ids)
    entries, references = [], []
    for index in range(config["source_count"]):
        rng = random.Random(fingerprint(["motion", GENERATOR_VERSION, split, seed, index]))
        motion = Motion.sample(rng, config["speed_scale"])
        source_id = "motion-" + fingerprint(asdict(motion))[:24]
        rig_id, cameras = cameras_for(split, config["rig_set"], index)
        clean = {name: render_stream(motion, camera) for name, camera in cameras.items()}
        for label in LABELS:
            injection = injection_for(label, split, index)
            case_id = ids.pop()
            case = make_variant(case_id, cameras, clean, motion, label, injection)
            path = f"cases/{case_id}.json"
            data = encoded_case(case)
            with (directory / path).open("xb") as handle:
                handle.write(data)
            entries.append({"case_id": case_id, "path": path, "sha256": hashlib.sha256(data).hexdigest()})
            references.append({"case_id": case_id, "source_clip_id": source_id, "rig_id": rig_id,
                               "label": label, "injection": injection})
    entries.sort(key=lambda row: row["case_id"])
    references.sort(key=lambda row: row["case_id"])
    digest = fingerprint({"generation": config, "cases": entries, "references": references})
    manifest = {"schema_version": 1, "kind": "synthetic_benchmark", "status": "frozen", "split": split,
                "data_version": GENERATOR_VERSION + "-" + digest, "cases": entries}
    (directory / "generation.json").write_bytes(encoded(config, indent=2))
    (directory / "manifest.json").write_bytes(encoded(manifest, indent=2))
    (directory / "references.jsonl").write_bytes(b"".join(encoded(row) for row in references))
    return manifest


def publish(staging, target):
    # A Windows file watcher can briefly hold a just-written directory open.
    # Retry only the atomic rename; never merge a partial split into a target.
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, None):
        try:
            staging.rename(target)
            return
        except PermissionError as error:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Output must be a new directory: {target}") from error
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def generate(*, split, seed, out, speed_scale=1.0, rig_set="standard"):
    """Build in a sibling temporary directory, then publish a complete new split."""
    if split not in SOURCE_COUNTS or rig_set not in ("standard", "wide"):
        raise ValueError("Unknown split or camera rig set")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise ValueError("speed-scale must be finite and positive")
    config = {
        "schema_version": 1, "generator_version": GENERATOR_VERSION, "split": split, "seed": seed,
        "speed_scale": float(speed_scale), "rig_set": rig_set, "source_count": SOURCE_COUNTS[split],
        "fps": FPS, "frames": FRAMES, "image_size_px": [640, 480],
        "world_axes": "left camera frame: x right, y down, z forward; metres",
        "projection": "undistorted pinhole, X_cam = R X_world + t_m; image origin top left",
    }
    target = Path(out).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Output must be a new directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=target.parent) as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        manifest = write_split(staging, config)
        publish(staging, target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("generate", help="Generate observations, private references and a frozen manifest")
    build.add_argument("--split", required=True, choices=SOURCE_COUNTS)
    build.add_argument("--seed", required=True, type=int, help="Private master seed when generating a test release")
    build.add_argument("--out", required=True, type=Path, help="New output directory")
    build.add_argument("--speed-scale", type=float, default=1.0, help="Positive multiplier of each source's squat frequency")
    build.add_argument("--rig-set", default="standard", choices=("standard", "wide"), help="Select standard or wider camera baselines")
    args = parser.parse_args()
    try:
        manifest = generate(split=args.split, seed=args.seed, out=args.out, speed_scale=args.speed_scale, rig_set=args.rig_set)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
    print(json.dumps({"split": args.split, "case_count": len(manifest["cases"]),
                      "data_version": manifest["data_version"], "out": str(args.out.resolve())}))


if __name__ == "__main__":
    main()

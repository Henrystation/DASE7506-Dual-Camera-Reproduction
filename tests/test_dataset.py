"""Regression checks at the command-line boundary used by the data and scoring teams."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_module(module, *arguments):
    return subprocess.run(
        [sys.executable, "-m", "pose_diagnostics." + module, *map(str, arguments)],
        cwd=ROOT, text=True, encoding="utf-8", capture_output=True,
    )


def generate(folder, split="development", *options):
    return run_module("dataset", "generate", "--split", split, "--seed", 1234,
                      "--out", folder, *options)


def files_in(folder):
    return {file.relative_to(folder): file.read_bytes()
            for file in folder.rglob("*") if file.is_file()}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, allow_nan=False) + "\n").encode("utf-8"))


def references(directory):
    lines = (directory / "references.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def refresh_version(directory, manifest):
    # Keep the envelope consistent so negative tests exercise the actual fault checks.
    settings = read_json(directory / "generation.json")
    content = {"generation": settings, "cases": manifest["cases"],
               "references": sorted(references(directory), key=lambda row: row["case_id"])}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["data_version"] = settings["generator_version"] + "-" + hashlib.sha256(canonical).hexdigest()
    write_json(directory / "manifest.json", manifest)


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.scratch = Path(cls.temp.name)
        cls.dev = cls.scratch / "development"
        result = generate(cls.dev)
        if result.returncode:
            raise AssertionError(result.stderr)

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=self.scratch)
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def validate(self, directory, *options):
        return run_module("dataset_validation", "--data", directory, *options)

    def test_rebuild_in_fresh_directory_and_validate(self):
        copy = self.work / "rebuilt"
        result = generate(copy)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(files_in(self.dev), files_in(copy))
        result = self.validate(copy)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_motion_and_camera_controls_change_observations(self):
        def normals(directory):
            normal_ids = {r["case_id"] for r in references(directory) if r["label"] == "normal"}
            entries = read_json(directory / "manifest.json")["cases"]
            return [read_json(directory / e["path"]) for e in entries
                    if e["case_id"] in normal_ids]

        def values(cases, field):
            return {json.dumps(case[field], sort_keys=True) for case in cases}

        base = normals(self.dev)
        faster = self.work / "faster"
        wider = self.work / "wider"
        for directory, option, value in [(faster, "--speed-scale", "1.2"),
                                         (wider, "--rig-set", "wide")]:
            result = generate(directory, "development", option, value)
            self.assertEqual(result.returncode, 0, result.stderr)
        faster_cases = normals(faster)
        self.assertEqual(values(faster_cases, "cameras"), values(base, "cameras"))
        self.assertTrue(values(faster_cases, "streams").isdisjoint(values(base, "streams")))
        self.assertTrue(values(normals(wider), "cameras").isdisjoint(values(base, "cameras")))

    def test_existing_output_survives_incompatible_rerun(self):
        copy = self.work / "prior"
        shutil.copytree(self.dev, copy)
        before = files_in(copy)
        result = generate(copy, "development", "--speed-scale", "1.2")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(before, files_in(copy))

    def test_test_set_is_independent_even_with_same_seed(self):
        held_out = self.work / "test"
        result = generate(held_out, "test")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(read_json(held_out / "manifest.json")["cases"]), 40)
        result = self.validate(held_out, "--development", self.dev)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_changed_observation_with_updated_hash_is_detected(self):
        copy = self.work / "altered"
        shutil.copytree(self.dev, copy)
        sync_id = next(r["case_id"] for r in references(copy) if r["label"] == "sync_offset")
        manifest = read_json(copy / "manifest.json")
        entry = next(e for e in manifest["cases"] if e["case_id"] == sync_id)
        path = copy / entry["path"]
        case = read_json(path)
        case["streams"]["right"][15]["keypoints"]["left_hip"]["xy_px"][0] += 3
        write_json(path, case)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        refresh_version(copy, manifest)
        self.assertNotEqual(self.validate(copy).returncode, 0)

    def test_wrong_injection_record_is_detected_for_each_fault(self):
        copy = self.work / "bad-reference"
        shutil.copytree(self.dev, copy)
        for label in ("sync_offset", "calibration_mismatch", "keypoint_fault"):
            with self.subTest(label=label):
                rows = references(self.dev)
                injection = next(r["injection"] for r in rows if r["label"] == label)
                if label == "sync_offset":
                    injection["shift_frames"] *= -1
                elif label == "calibration_mismatch":
                    injection["delta_m"][1] *= -1
                else:
                    injection["start_frame"] += 1
                path = copy / "references.jsonl"
                path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
                refresh_version(copy, read_json(self.dev / "manifest.json"))
                self.assertNotEqual(self.validate(copy).returncode, 0)

    def test_reference_metadata_inside_an_observation_is_detected(self):
        copy = self.work / "leak"
        shutil.copytree(self.dev, copy)
        manifest = read_json(copy / "manifest.json")
        entry = manifest["cases"][0]
        path = copy / entry["path"]
        case = read_json(path)
        case["streams"]["left"][0]["keypoints"]["left_hip"]["source_clip_id"] = "leaked"
        write_json(path, case)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        refresh_version(copy, manifest)
        self.assertNotEqual(self.validate(copy).returncode, 0)

    def test_duplicate_reference_is_detected(self):
        copy = self.work / "duplicates"
        shutil.copytree(self.dev, copy)
        path = copy / "references.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        lines[-1] = lines[0]
        path.write_bytes(b"".join(lines))
        self.assertNotEqual(self.validate(copy).returncode, 0)


if __name__ == "__main__":
    unittest.main()

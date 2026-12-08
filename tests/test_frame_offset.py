import copy
import json
import unittest
from pathlib import Path

from pose_diagnostics.tools import run_check, summarize


CASE_PATH = Path(__file__).resolve().parents[1] / "examples" / "case-01.json"


class FrameOffsetTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASE_PATH.read_text(encoding="utf-8"))

    def scan(self, case=None, **params):
        return run_check(
            self.case if case is None else case,
            "scan_frame_offset",
            params,
        )

    def test_summary_reports_observed_clip_and_preserves_input(self):
        original = copy.deepcopy(self.case)
        summary = summarize(self.case)

        self.assertEqual(summary["case_id"], "example-01")
        for camera in ("left", "right"):
            with self.subTest(camera=camera):
                stream = summary["streams"][camera]
                self.assertEqual(stream["frame_count"], 15)
                self.assertAlmostEqual(stream["duration_s"], 0.466667, places=6)
                self.assertAlmostEqual(stream["median_fps"], 30.0, places=2)
                self.assertEqual(stream["observed_keypoints"], 45)
                self.assertGreater(stream["max_image_knee_step_deg"], 0.0)
        self.assertEqual(self.case, original)

    def test_clean_fixture_uses_equal_support_and_finds_zero(self):
        original = copy.deepcopy(self.case)
        result = self.scan()
        expected_means = [
            8.968953, 6.365516, 3.401235, 0.0, 3.401235, 6.365516, 8.968953,
        ]

        self.assertEqual(result["status"], "ok")
        measurements = result["measurements"]
        self.assertEqual(measurements["best_shift_frames"], 0)
        self.assertAlmostEqual(measurements["zero_error_px"], 0.0)
        self.assertAlmostEqual(measurements["best_error_px"], 0.0)
        candidates = measurements["candidates"]
        self.assertEqual([entry["shift_frames"] for entry in candidates], list(range(-3, 4)))
        for candidate, expected_mean in zip(candidates, expected_means, strict=True):
            with self.subTest(shift=candidate["shift_frames"]):
                self.assertEqual(candidate["frame_pair_count"], 9)
                self.assertEqual(candidate["joint_pair_count"], 27)
                self.assertAlmostEqual(
                    candidate["mean_epipolar_error_px"], expected_mean, places=5,
                )
        self.assertEqual(self.scan(), result)
        self.assertEqual(self.case, original)

    def test_shift_sign_matches_left_index_to_right_index(self):
        for shift in (2, -2):
            with self.subTest(shift=shift):
                shifted = copy.deepcopy(self.case)
                right = shifted["streams"]["right"]
                original_right = self.case["streams"]["right"]
                for index, frame in enumerate(right):
                    source_index = min(len(right) - 1, max(0, index - shift))
                    frame["keypoints"] = copy.deepcopy(original_right[source_index]["keypoints"])

                result = self.scan(shifted)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["measurements"]["best_shift_frames"], shift)
                self.assertAlmostEqual(result["measurements"]["best_error_px"], 0.0)
                self.assertGreater(result["measurements"]["zero_error_px"], 0.0)

    def test_missing_joint_is_removed_from_every_candidate_support(self):
        self.case["streams"]["right"][7]["keypoints"]["left_knee"] = None
        original = copy.deepcopy(self.case)
        result = self.scan()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["measurements"]["best_shift_frames"], 0)
        self.assertEqual(
            [item["joint_pair_count"] for item in result["measurements"]["candidates"]],
            [20] * 7,
        )
        self.assertEqual(self.case, original)

    def test_no_common_observations_returns_insufficient_data(self):
        for frame in self.case["streams"]["right"]:
            frame["keypoints"] = dict.fromkeys(frame["keypoints"])

        result = self.scan()

        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["measurements"]["best_shift_frames"])
        self.assertIsNone(result["measurements"]["zero_error_px"])

    def test_static_observations_do_not_identify_an_offset(self):
        for frames in self.case["streams"].values():
            fixed_keypoints = frames[0]["keypoints"]
            for frame in frames:
                frame["keypoints"] = copy.deepcopy(fixed_keypoints)

        result = self.scan()

        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["measurements"]["reason"], "ambiguous_offset")
        self.assertIsNone(result["measurements"]["best_shift_frames"])

    def test_invalid_max_shift_is_rejected(self):
        for value in (-1, 2.5, "3", True):
            with self.subTest(max_shift_frames=value):
                with self.assertRaises(ValueError):
                    self.scan(max_shift_frames=value)

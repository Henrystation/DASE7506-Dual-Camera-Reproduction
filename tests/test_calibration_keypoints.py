import copy
import json
import math
import unittest
from pathlib import Path
from statistics import mean, median

from pose_diagnostics.tools import run_check


CASE_PATH = Path(__file__).resolve().parents[1] / "examples" / "case-01.json"


class CalibrationAndKeypointTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASE_PATH.read_text(encoding="utf-8"))

    def test_calibration_counts_common_frames_and_joints_by_window(self):
        for window, expected_frames in (("all", 15), ("first_half", 7), ("second_half", 8)):
            with self.subTest(window=window):
                result = run_check(self.case, "check_calibration", {"window": window})

                self.assertEqual(result["status"], "ok")
                measurements = result["measurements"]
                self.assertEqual(measurements["window"], window)
                self.assertEqual(measurements["unit"], "px")
                self.assertEqual(measurements["frame_pair_count"], expected_frames)
                self.assertEqual(measurements["joint_pair_count"], 3 * expected_frames)
                self.assertAlmostEqual(measurements["mean_epipolar_error_px"], 0.0)
                self.assertAlmostEqual(measurements["median_epipolar_error_px"], 0.0)
                self.assertAlmostEqual(measurements["max_epipolar_error_px"], 0.0)
                by_joint = measurements["by_joint"]
                self.assertEqual(set(by_joint), {"left_hip", "left_knee", "left_ankle"})
                for joint in by_joint.values():
                    self.assertEqual(joint["joint_pair_count"], expected_frames)
                    self.assertAlmostEqual(joint["mean_epipolar_error_px"], 0.0)

    def test_calibration_window_excludes_missing_joint_only_where_it_occurs(self):
        self.case["streams"]["right"][7]["keypoints"]["left_knee"] = None

        first = run_check(self.case, "check_calibration", {"window": "first_half"})
        second = run_check(self.case, "check_calibration", {"window": "second_half"})

        self.assertEqual(first["measurements"]["joint_pair_count"], 21)
        self.assertEqual(second["measurements"]["frame_pair_count"], 8)
        self.assertEqual(second["measurements"]["joint_pair_count"], 23)
        self.assertEqual(second["measurements"]["by_joint"]["left_knee"]["joint_pair_count"], 7)

    def test_calibration_residual_matches_known_baseline_direction_error(self):
        self.case["cameras"]["right"]["t_m"][1] = 0.25
        original = copy.deepcopy(self.case)
        # The fixture observes horizontal disparity. In these parallel cameras,
        # changing the epipolar direction to (-0.8, 0.25) tilts the expected line.
        direction_factor = 0.25 / math.hypot(0.8, 0.25)
        expected_residuals = [
            abs(left_point["xy_px"][0] - right["keypoints"][joint]["xy_px"][0])
            * direction_factor
            for left, right in zip(
                self.case["streams"]["left"], self.case["streams"]["right"], strict=True,
            )
            for joint, left_point in left["keypoints"].items()
        ]

        result = run_check(self.case, "check_calibration", {"window": "all"})

        self.assertEqual(result["status"], "ok")
        measurements = result["measurements"]
        self.assertAlmostEqual(
            measurements["mean_epipolar_error_px"], mean(expected_residuals), places=5,
        )
        self.assertAlmostEqual(
            measurements["median_epipolar_error_px"], median(expected_residuals), places=5,
        )
        self.assertAlmostEqual(
            measurements["max_epipolar_error_px"], max(expected_residuals), places=5,
        )
        self.assertEqual(self.case, original)

    def test_calibration_reports_insufficient_data_without_baseline_or_common_points(self):
        zero_baseline = copy.deepcopy(self.case)
        zero_baseline["cameras"]["right"]["t_m"] = [0, 0, 0]
        missing = copy.deepcopy(self.case)
        for frame in missing["streams"]["right"]:
            frame["keypoints"] = dict.fromkeys(frame["keypoints"])

        for name, case in (("zero baseline", zero_baseline), ("missing observations", missing)):
            with self.subTest(case=name):
                result = run_check(case, "check_calibration", {"window": "all"})
                self.assertEqual(result["status"], "insufficient_data")

    def test_inspect_keypoints_reports_both_clean_cameras(self):
        result = run_check(self.case, "inspect_keypoints", {"camera": "both"})

        self.assertEqual(result["status"], "ok")
        measurements = result["measurements"]
        self.assertEqual(measurements["camera"], "both")
        self.assertEqual(measurements["unit"], "px")
        self.assertEqual(measurements["low_confidence_threshold"], 0.5)
        self.assertEqual(set(measurements["cameras"]), {"left", "right"})
        for camera in measurements["cameras"].values():
            self.assertEqual(camera["frame_count"], 15)
            self.assertEqual(camera["observed_keypoint_count"], 45)
            ankle = camera["joints"]["left_ankle"]
            self.assertEqual(ankle["observed_count"], 15)
            self.assertEqual(ankle["missing_count"], 0)
            self.assertEqual(ankle["valid_fraction"], 1.0)
            self.assertEqual(ankle["step_count"], 14)
            self.assertAlmostEqual(ankle["max_step_px"], 0.0)

    def test_inspect_keypoints_reports_right_knee_spike_without_bridging_gaps(self):
        right_frames = self.case["streams"]["right"]
        right_frames[2]["keypoints"]["left_knee"]["confidence"] = 0.4
        right_frames[3]["keypoints"]["left_knee"]["confidence"] = 0.5
        right_frames[5]["keypoints"]["left_knee"]["xy_px"][0] += 125
        right_frames[9]["keypoints"]["left_knee"] = None
        right_frames[11]["keypoints"]["left_knee"]["confidence"] = 0.0
        original = copy.deepcopy(self.case)
        observed = [frame["keypoints"]["left_knee"] for frame in right_frames]
        distances = {
            index: math.dist(before["xy_px"], after["xy_px"])
            for index, (before, after) in enumerate(zip(observed, observed[1:]), start=1)
            if before and after and before["confidence"] > 0 and after["confidence"] > 0
        }
        max_step_index = max(distances, key=distances.get)

        result = run_check(self.case, "inspect_keypoints", {"camera": "right"})

        self.assertEqual(result["status"], "ok")
        cameras = result["measurements"]["cameras"]
        self.assertEqual(set(cameras), {"right"})
        self.assertEqual(cameras["right"]["observed_keypoint_count"], 43)
        knee = cameras["right"]["joints"]["left_knee"]
        self.assertEqual(knee["observed_count"], 13)
        self.assertEqual(knee["missing_count"], 2)
        self.assertEqual(knee["missing_frame_indices"], [9, 11])
        self.assertAlmostEqual(knee["valid_fraction"], 13 / 15, places=5)
        self.assertAlmostEqual(knee["mean_confidence"], 11.9 / 13, places=5)
        self.assertEqual(knee["low_confidence_count"], 1)
        self.assertEqual(knee["low_confidence_frame_indices"], [2])
        self.assertEqual(knee["step_count"], 10)
        self.assertAlmostEqual(knee["median_step_px"], median(distances.values()), places=5)
        self.assertAlmostEqual(knee["max_step_px"], distances[max_step_index], places=5)
        self.assertEqual(knee["max_step_end_frame_index"], max_step_index)
        self.assertEqual(self.case, original)

    def test_inspect_keypoints_reports_insufficiency_for_empty_selected_camera(self):
        self.case["streams"]["right"] = []

        result = run_check(self.case, "inspect_keypoints", {"camera": "right"})

        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(run_check(self.case, "inspect_keypoints", {"camera": "left"})["status"], "ok")

    def test_invalid_window_camera_and_unknown_parameters_are_rejected(self):
        for name, params in (
            ("check_calibration", {"window": "middle"}),
            ("check_calibration", {"camera": "left"}),
            ("inspect_keypoints", {"camera": "center"}),
            ("inspect_keypoints", {"window": "all"}),
        ):
            with self.subTest(name=name, params=params):
                with self.assertRaises(ValueError):
                    run_check(self.case, name, params)

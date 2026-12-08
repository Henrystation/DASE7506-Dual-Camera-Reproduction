"""Synthetic squat kinematics and ideal undistorted two-camera projection."""

import math
from dataclasses import dataclass
from random import Random


FPS = 30
FRAMES = 60

# Baseline and right-camera height relative to the left (metres), right-camera
# yaw (degrees), focal length (pixels). The layouts for the two splits are disjoint.
RIGS = {
    "development": ((0.74, 0.00, 4.0, 790), (0.97, 0.06, 8.0, 835)),
    "test": ((0.65, -0.04, 3.0, 765), (0.88, 0.10, 7.0, 815), (1.08, 0.03, 10.0, 860)),
}


def cameras_for(split, rig_set, source_index):
    layouts = RIGS[split]
    index = source_index % len(layouts)
    baseline, height, yaw, focal = layouts[index]
    if rig_set == "wide":
        baseline += 0.22
        yaw += 2.5
    angle = math.radians(yaw)
    c, s = round(math.cos(angle), 12), round(math.sin(angle), 12)
    # World coordinates coincide with left-camera coordinates. For the right
    # camera, C=(baseline,-height,0), and world-to-camera t equals -R C.
    intrinsics = [[focal, 0, 320], [0, focal, 240], [0, 0, 1]]
    cameras = {
        "left": {"K": intrinsics, "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t_m": [0, 0, 0]},
        "right": {
            "K": intrinsics, "R": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            "t_m": [round(-c * baseline, 9), height, round(s * baseline, 9)],
        },
    }
    return f"{split}-{rig_set}-{index + 1}", cameras


@dataclass(frozen=True)
class Motion:
    ankle_x: float
    ankle_y: float
    ankle_z: float
    shank_m: float
    thigh_m: float
    shank_excursion_deg: float
    thigh_excursion_deg: float
    heading_rad: float
    frequency_hz: float
    phase_rad: float

    @classmethod
    def sample(cls, rng: Random, speed_scale: float):
        return cls(
            ankle_x=rng.uniform(-0.16, 0.16),
            ankle_y=rng.uniform(0.58, 0.73),
            ankle_z=rng.uniform(3.8, 4.4),
            shank_m=rng.uniform(0.39, 0.47),
            thigh_m=rng.uniform(0.40, 0.48),
            shank_excursion_deg=rng.uniform(21, 34),
            thigh_excursion_deg=rng.uniform(48, 67),
            heading_rad=rng.uniform(0.15, 0.52),
            frequency_hz=rng.uniform(0.44, 0.59) * speed_scale,
            phase_rad=rng.uniform(-0.55, 0.55),
        )

    def joints(self, time_s):
        depth = (1 - math.cos(math.tau * self.frequency_hz * time_s + self.phase_rad)) / 2
        shank = math.radians(5 + self.shank_excursion_deg * depth)
        thigh = math.radians(8 + self.thigh_excursion_deg * depth)
        # A fixed foot anchors the shank. The knee moves forwards, and the
        # thigh leans backwards along the same sagittal plane as the hip drops.
        forward = (math.cos(self.heading_rad), math.sin(self.heading_rad))
        ankle = (self.ankle_x, self.ankle_y, self.ankle_z)
        knee_travel = self.shank_m * math.sin(shank)
        knee = (ankle[0] + knee_travel * forward[0],
                ankle[1] - self.shank_m * math.cos(shank),
                ankle[2] + knee_travel * forward[1])
        hip_travel = -self.thigh_m * math.sin(thigh)
        hip = (knee[0] + hip_travel * forward[0],
               knee[1] - self.thigh_m * math.cos(thigh),
               knee[2] + hip_travel * forward[1])
        return {"left_hip": hip, "left_knee": knee, "left_ankle": ankle}


def project(camera, point):
    def dot(row, vector):
        return sum(a * b for a, b in zip(row, vector))

    cam_xyz = [dot(row, point) + translation for row, translation in zip(camera["R"], camera["t_m"])]
    u, v, w = [dot(row, cam_xyz) for row in camera["K"]]
    if w <= 0:
        raise ValueError("Joint must be in front of the camera")
    return {"xy_px": [round(u / w, 5), round(v / w, 5)], "confidence": 1.0}


def render_stream(motion, camera, shift_frames=0):
    frames = []
    for j in range(FRAMES):
        # Both clocks retain their nominal timestamps. Evaluate the analytic
        # trajectory beyond the window to avoid clamping or wrapping at either edge.
        pose = motion.joints((j - shift_frames) / FPS)
        frames.append({
            "time_s": round(j / FPS, 9),
            "keypoints": {name: project(camera, point) for name, point in pose.items()},
        })
    return frames

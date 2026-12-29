"""Check the measurements on a synthetic walker with known angles and step times."""

import unittest

import numpy as np

from gait.video import analyze_segment, joint_angles, summarize

FPS = 30


def walker(left_step=0.6, right_step=0.6, knee=(40, 40), direction=1, view=80, seconds=8, noise=0.0):
    """Points as produced by lower_body_pose. Step time belongs to the foot that lands."""
    stride = left_step + right_step
    time = np.arange(round(seconds * FPS)) / FPS
    points = np.zeros((len(time), 12, 3))  # forward, down, sideways (to the left of the walker)
    for offset, phase in ((0, 0.0), (1, right_step)):
        cycle = 2 * np.pi * (time - phase) / stride
        thigh = np.radians(25) * np.cos(cycle)
        shank = thigh - np.radians(knee[offset] / 2) * (1 + np.cos(2 * np.pi * (time - phase) / stride + 1.6))
        side = 0.1 if offset == 0 else -0.1
        hip = np.stack((0 * time, 0 * time, 0 * time + side), axis=1)
        knee_point = hip + 0.4 * np.stack((np.sin(thigh), np.cos(thigh), 0 * time), axis=1)
        ankle = knee_point + 0.4 * np.stack((np.sin(shank), np.cos(shank), 0 * time), axis=1)
        for index, value in ((0, hip - [0, 0.5, 0]), (2, hip), (4, knee_point), (6, ankle),
                             (8, ankle + [-0.05, 0.05, 0]), (10, ankle + [0.15, 0.05, 0])):
            points[:, index + offset] = value
    # Image x points right, world z points away from the camera.
    angle = np.radians(view)
    ahead, down, left = np.moveaxis(points, -1, 0)
    x = direction * ahead * np.sin(angle) + left * np.cos(angle)
    z = direction * left * np.sin(angle) - ahead * np.cos(angle)
    image = np.stack((x + direction * 0.1 * time[:, None], down), axis=-1) * 0.3 + 0.4
    poses = np.concatenate((image, np.stack((x, down, z), axis=-1)), axis=-1)
    return poses + np.random.default_rng(0).normal(0, noise, poses.shape)


def measure(*passes):
    steps, angles, reports = [], [], []
    for poses in passes:
        new_steps, new_angles, report = analyze_segment(poses, 0, FPS, (0, len(poses) / FPS))
        steps += new_steps
        angles += new_angles
        reports.append(report)
    return summarize(steps, angles), reports


class MeasurementTests(unittest.TestCase):
    def test_symmetric_walk(self):
        for direction in (1, -1):
            features, _ = measure(walker(direction=direction))
            self.assertAlmostEqual(features["cadence_spm"], 100, delta=1)
            self.assertLess(features["step_asymmetry_pct"], 1)
            for side in ("left", "right"):
                self.assertAlmostEqual(features[f"{side}_knee_range_deg"], 40, delta=2.5)

    def test_asymmetry_size_and_side(self):
        for direction in (1, -1):
            features, reports = measure(walker(left_step=0.65, right_step=0.55, direction=direction))
            self.assertAlmostEqual(features["step_asymmetry_signed_pct"], 16.7, delta=1.5)
            self.assertLess(features["step_asymmetry_margin_pct"], 3)
            self.assertEqual(reports[0]["near_side"], "left" if direction == -1 else "right")

    def test_knee_sides_are_not_swapped(self):
        features, _ = measure(walker(knee=(50, 25)), walker(knee=(50, 25), direction=-1))
        self.assertAlmostEqual(features["left_knee_range_deg"], 50, delta=3)
        self.assertAlmostEqual(features["right_knee_range_deg"], 25, delta=3)

    def test_noise_widens_margin(self):
        clean, _ = measure(walker())
        noisy, _ = measure(walker(noise=0.004))
        self.assertGreater(noisy["step_asymmetry_margin_pct"], clean["step_asymmetry_margin_pct"])
        self.assertLessEqual(noisy["step_asymmetry_pct"], noisy["step_asymmetry_margin_pct"] + 2)

    def test_front_view_has_steps_but_no_comparable_angles(self):
        features, _ = measure(walker(view=20, left_step=0.65, right_step=0.55))
        self.assertAlmostEqual(features["cadence_spm"], 100, delta=2)
        self.assertGreater(features["step_asymmetry_signed_pct"], 10)
        self.assertIsNone(features["left_knee_range_deg"])

    def test_long_gap_is_not_a_step(self):
        poses = walker()
        poses[100:130] = np.nan
        features, _ = measure(poses)
        self.assertAlmostEqual(features["cadence_spm"], 100, delta=2)

    def test_angle_signs(self):
        # Standing: hip, knee and ankle are zero. Then the thigh goes forward and the knee bends.
        pose = np.zeros((1, 12, 2))
        for index, point in ((0, (0, -5)), (2, (0, 0)), (4, (0, 4)), (6, (0, 8)), (8, (-1, 9)), (10, (2, 9))):
            pose[0, index:index + 2] = point
        np.testing.assert_allclose(joint_angles(pose)[0, 0], [0, 0, 0], atol=1e-6)
        pose[0, 4:6], pose[0, 6:8] = (4, 0), (4, 4)
        np.testing.assert_allclose(joint_angles(pose)[0, 0, :2], [90, 90], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

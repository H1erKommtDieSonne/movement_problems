"""Exploratory joint angles and image-based foot contact estimates."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


JOINT_POINTS = (
    (11, 23, 25, 27, 29, 31),
    (12, 24, 26, 28, 30, 32),
)
JOINT_NAMES = ("hip", "knee", "ankle")


def collect_points(result):
    points = np.full((2, 6, 5), np.nan)
    if not result.pose_landmarks or not result.pose_world_landmarks:
        return points
    for limb, indices in zip(points, JOINT_POINTS):
        for row, index in zip(limb, indices):
            point = result.pose_landmarks[0][index]
            if min(point.visibility, point.presence) >= 0.5 and 0 <= point.x <= 1 and 0 <= point.y <= 1:
                world = result.pose_world_landmarks[0][index]
                row[:] = (point.x, point.y, world.x, world.y, world.z)
    return points


def joint_angle(a, hinge, b):
    a, b = a - hinge, b - hinge
    value = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(axis=-1)))
    value[(np.linalg.norm(a, axis=-1) < 1e-6) | (np.linalg.norm(b, axis=-1) < 1e-6)] = np.nan
    return value


def angle_samples(points):
    shoulder, hip, knee, ankle, heel, toe = points[..., 2:].transpose(2, 0, 1, 3)
    return np.stack((180 - joint_angle(shoulder, hip, knee),
                     180 - joint_angle(hip, knee, ankle),
                     joint_angle(knee, ankle, toe - heel + ankle)), axis=-1)


def estimate_floor(feet, scale):
    points = feet.reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 28 or np.ptp(points[:, 0]) < 0.7 * scale:
        return None
    edges = np.linspace(points[:, 0].min(), points[:, 0].max(), 13)
    bins = np.digitize(points[:, 0], edges[1:-1])
    samples = [(np.median(part[:, 0]), np.quantile(part[:, 1], 0.85))
               for i in range(len(edges) - 1) if len(part := points[bins == i]) >= 4]
    if len(samples) < 6:
        return None
    x, y = np.asarray(samples).T
    slope, offset = np.polyfit(x, y, 1)
    if abs(slope) > 0.35 or np.median(np.abs(y - (slope*x + offset))) > 0.035*scale:
        return None
    return slope, offset


def foot_phases(points, fps, aspect, first_frame):
    """Return only visible, complete heel–flat–forefoot sequences."""
    events = []
    if fps < 24 or len(points) < fps:
        return events
    image = points[..., :2].copy()
    image[..., 0] *= aspect
    feet = image[:, :, 4:]
    legs = np.linalg.norm(image[:, :, 1] - image[:, :, 2], axis=-1) + np.linalg.norm(
        image[:, :, 2] - image[:, :, 3], axis=-1
    )
    leg_sizes = legs[np.isfinite(legs)]
    if len(leg_sizes) < fps:
        return events
    scale = np.median(leg_sizes)
    if scale < 0.07:
        return events
    floor = estimate_floor(feet, scale)
    if floor is None:
        return events
    slope, offset = floor
    for side, foot in zip(("left", "right"), feet.transpose(1, 0, 2, 3)):
        valid = np.flatnonzero(np.isfinite(foot).all(axis=(1, 2)))
        if len(valid) < fps:
            continue
        residual = slope*foot[valid, :, 0] + offset - foot[valid, :, 1]
        # A landmark can sit above the shoe sole even when that part of the foot is down.
        resting_gap = np.clip(np.quantile(residual, 0.2, axis=0), -0.035*scale, 0.06*scale)
        for run in np.split(valid, np.flatnonzero(np.diff(valid) != 1)+1):
            if len(run) < 0.8*fps:
                continue
            smoothed = gaussian_filter1d(foot[run], sigma=max(0.6, 0.025*fps), axis=0)
            if np.median(np.abs(smoothed[:, 0, 0] - smoothed[:, 1, 0])) < 0.12*scale:
                continue
            gap = slope*smoothed[..., 0] + offset - smoothed[..., 1] - resting_gap
            near = (gap <= 0.035*scale) & (gap >= -0.07*scale)
            # A missed landmark for one frame must not split an otherwise stable contact.
            stable_neighbors = near[:-2] == near[2:]
            near[1:-1] = np.where(stable_neighbors, near[:-2], near[1:-1])
            states = near[:, 0].astype(int) + 2*near[:, 1]
            starts = np.r_[0, np.flatnonzero(np.diff(states)) + 1, len(states)]
            for i in range(len(starts)-5):
                edges = starts[i:i+6]
                if list(states[edges[:-1]]) != [0, 1, 3, 2, 0]:
                    continue
                gaps = np.diff(edges)[1:4] / fps
                stance = sum(gaps)
                if min(np.diff(edges)) < 2 or not (0.25 <= stance <= 1.7):
                    continue
                if gaps[0] > 0.3 or gaps[2] > 0.55:
                    continue
                heel_x = smoothed[edges[1]:edges[3], 0, 0]
                toe_x = smoothed[edges[2]:edges[4], 1, 0]
                if max(np.ptp(heel_x), np.ptp(toe_x)) > 0.18*scale:
                    continue
                contact, forefoot, heel_off, toe_off = (run[edges[1:5]] + first_frame) / fps
                events.append({
                    "side": side,
                    "heel_contact_s": round(float(contact), 4),
                    "forefoot_contact_s": round(float(forefoot), 4),
                    "heel_off_s": round(float(heel_off), 4),
                    "toe_off_s": round(float(toe_off), 4),
                    "heel_to_forefoot_s": round(float(gaps[0]), 4),
                    "heel_only_s": round(float(gaps[0]), 4),
                    "forefoot_only_s": round(float(gaps[2]), 4),
                    "heel_contact_duration_s": round(float(gaps[0] + gaps[1]), 4),
                    "forefoot_contact_duration_s": round(float(gaps[1] + gaps[2]), 4),
                })
    return events


def summarize_kinematics(samples, events):
    joint_angles = []
    for index, side in enumerate(("left", "right")):
        for joint_index, joint in enumerate(JOINT_NAMES):
            angles = samples[:, index, joint_index]
            valid = angles[np.isfinite(angles)]
            low, high = map(float, np.percentile(valid, [5, 95])) if len(valid) >= 20 else (None, None)
            joint_angles.append({"joint": joint, "side": side, "frames": len(valid),
                                 "p05_deg": None if low is None else round(low, 1),
                                 "p95_deg": None if high is None else round(high, 1),
                                 "range_deg": None if low is None else round(high-low, 1)})
    metrics = ("heel_to_forefoot_s", "heel_only_s", "forefoot_only_s",
               "heel_contact_duration_s", "forefoot_contact_duration_s")
    contact = []
    for side in ("left", "right"):
        cycles = [e for e in events if e["side"] == side]
        contact.append({"side": side, "cycles": len(cycles), **{
            key: round(float(np.median([e[key] for e in cycles])), 3) if len(cycles) >= 2 else None
            for key in metrics
        }})
    return {"angles": joint_angles, "foot_contact": contact,
            "foot_events": sorted(events, key=lambda event: event["heel_contact_s"])}

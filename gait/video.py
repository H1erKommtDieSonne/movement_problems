import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import t as student_t


VIDEO_FEATURES = (
    "cadence_spm",
    "step_asymmetry_pct",
    "left_knee_range_deg",
    "right_knee_range_deg",
)
EXTRA_FEATURES = ("median_step_time_s", "step_asymmetry_signed_pct", "step_asymmetry_margin_pct")
LOWER_BODY = (23, 24, 25, 26, 27, 28)
# Left and right alternate: shoulders, hips, knees, ankles, heels, toes.
POINTS = (11, 12, *LOWER_BODY, 29, 30, 31, 32)
LEFT_HIP, RIGHT_HIP, LEFT_KNEE, LEFT_ANKLE = 2, 3, 4, 6
LEFT_HEEL, RIGHT_HEEL, LEFT_TOE, RIGHT_TOE = 8, 9, 10, 11
CUTOFF_HZ = 6
SIDE_VIEW_DEG = 60


def parse_segments(values):
    try:
        segments = sorted(tuple(map(float, value.split(":"))) for value in values)
        for start, end in segments:
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError
    except ValueError:
        raise ValueError("Each segment must use START:END in seconds, e.g. 1.2:5.7.") from None
    if not segments or any(end > following[0] for (_, end), following in zip(segments, segments[1:])):
        raise ValueError("Provide one or more non-overlapping walking segments.")
    return segments


def lower_body_pose(result, aspect):
    """Image and world coordinates per point, or NaN when hips, knees or ankles are not visible."""
    if not result.pose_landmarks or not result.pose_world_landmarks:
        return np.full((len(POINTS), 5), np.nan)
    image_pose = result.pose_landmarks[0]
    if any(
        not (point.visibility >= 0.5 and point.presence >= 0.5
             and 0 <= point.x <= 1 and 0 <= point.y <= 1)
        for point in (image_pose[index] for index in LOWER_BODY)
    ):
        return np.full((len(POINTS), 5), np.nan)
    world_pose = result.pose_world_landmarks[0]
    return np.array([(image_pose[i].x * aspect, image_pose[i].y,
                      world_pose[i].x, world_pose[i].y, world_pose[i].z) for i in POINTS])


def low_pass(values, fps):
    b, a = butter(2, min(CUTOFF_HZ, 0.4 * fps) / (fps / 2))
    return filtfilt(b, a, values, axis=0, padlen=min(len(values) - 1, 15))


def sagittal_view(coordinates):
    """Project onto the walking direction (x forward, y down) and describe the camera view."""
    image, world = coordinates[..., :2], coordinates[..., 2:]
    hip_axis = np.median((world[:, LEFT_HIP] - world[:, RIGHT_HIP])[:, [0, 2]], axis=0)
    norm = np.linalg.norm(hip_axis)
    if norm < 1e-6:
        return None
    # 90 degrees means that the camera looks at the person from the side.
    angle = float(np.degrees(np.arctan2(abs(hip_axis[1]), abs(hip_axis[0]))))
    near = "left" if hip_axis[1] < 0 else "right"
    if angle >= SIDE_VIEW_DEG:
        plane = image.copy()
    else:
        forward = np.array([hip_axis[1], -hip_axis[0]]) / norm
        plane = np.stack((world[..., [0, 2]] @ forward, world[..., 1]), axis=-1)
    feet = plane[:, [LEFT_TOE, RIGHT_TOE], 0] - plane[:, [LEFT_HEEL, RIGHT_HEEL], 0]
    if np.median(feet.sum(axis=1)) < 0:
        plane[..., 0] *= -1
    return plane, near, angle


def joint_angles(plane):
    """Signed sagittal angles in degrees. Shape is frames x (left, right) x (hip, knee, ankle)."""
    sides = []
    for offset in (0, 1):
        shoulder, hip, knee, ankle, heel, toe = (plane[:, index + offset] for index in range(0, 12, 2))
        trunk = np.arctan2((shoulder - hip)[:, 0], (hip - shoulder)[:, 1])
        thigh = np.arctan2((knee - hip)[:, 0], (knee - hip)[:, 1])
        shank = np.arctan2((ankle - knee)[:, 0], (ankle - knee)[:, 1])
        foot = np.arctan2((heel - toe)[:, 1], (toe - heel)[:, 0])
        sides.append(np.stack((thigh + trunk, thigh - shank, foot - shank), axis=-1))
    return (np.degrees(np.stack(sides, axis=1)) + 180) % 360 - 180


def heel_contacts(plane, fps):
    """Foot contact is the most forward heel position relative to the pelvis (Zeni et al., 2008)."""
    pelvis = plane[:, [LEFT_HIP, RIGHT_HIP], 0].mean(axis=1)
    leg = np.median(np.linalg.norm(plane[:, LEFT_HIP] - plane[:, LEFT_KNEE], axis=1)
                    + np.linalg.norm(plane[:, LEFT_KNEE] - plane[:, LEFT_ANKLE], axis=1))
    if leg < 1e-6:
        return []
    events = []
    for side, heel in (("left", LEFT_HEEL), ("right", RIGHT_HEEL)):
        reach = (plane[:, heel, 0] - pelvis) / leg
        peaks, _ = find_peaks(reach, distance=max(1, round(0.6 * fps)), prominence=0.2)
        for peak in peaks:
            before, top, after = reach[peak - 1:peak + 2]
            curvature = before - 2 * top + after
            shift = 0.5 * (before - after) / curvature if curvature < 0 else 0.0
            events.append((peak + shift, side))
    return sorted(events)


def analyze_segment(poses, first_frame, fps, segment):
    poses = np.asarray(poses, dtype=float).reshape(-1, len(POINTS), 5)
    valid = np.isfinite(poses).all(axis=(1, 2))
    indices = np.flatnonzero(valid)
    report = {
        "start_s": segment[0], "end_s": segment[1], "frames": len(poses),
        "pose_coverage": round(float(valid.mean()), 3) if len(poses) else 0.0,
        "step_intervals": 0, "events": [],
    }
    if len(indices) < fps or len(indices) < 0.6 * len(poses):
        report["status"] = "insufficient_pose"
        return [], [], report

    # Interpolate only short gaps. Never measure a step across a longer gap.
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > round(0.2 * fps) + 1) + 1)
    steps, angles = [], []
    for run in runs:
        frames = np.arange(run[0], run[-1] + 1)
        if len(frames) < fps:
            continue
        coordinates = poses[run].reshape(len(run), -1)
        filled = np.column_stack([np.interp(frames, run, column) for column in coordinates.T])
        view = sagittal_view(low_pass(filled, fps).reshape(-1, len(POINTS), 5))
        if view is None:
            continue
        plane, near, view_angle = view
        events = heel_contacts(plane, fps)
        # Two contacts of the same foot in a row mean a missed step, so no interval is measured there.
        accepted = [
            {"side": current[1], "near": near, "seconds": (current[0] - previous[0]) / fps}
            for previous, current in zip(events, events[1:])
            if current[1] != previous[1] and 0.2 <= (current[0] - previous[0]) / fps <= 2.5
        ]
        if len(accepted) < 2:
            continue
        steps.extend(accepted)
        report["events"].extend(
            {"time_s": round(float((frames[0] + position + first_frame) / fps), 3), "side": side}
            for position, side in events
        )
        report["near_side"], report["view_deg"] = near, round(view_angle)
        low, high = np.percentile(joint_angles(plane), [5, 95], axis=0)
        angles.append({"near": near, "side_view": view_angle >= SIDE_VIEW_DEG, "frames": len(frames),
                       "low": low, "high": high})
    report["step_intervals"] = len(steps)
    report["status"] = "ok" if steps else "insufficient_steps"
    return steps, angles, report


def by_direction(rows):
    """Group passes by the leg nearer to the camera."""
    groups = [[row for row in rows if row["near"] == near] for near in ("left", "right")]
    return [group for group in groups if group]


def combine_angles(angles):
    """Give both walking directions equal weight, because the nearer leg looks more mobile."""
    side_view = [row for row in angles if row["side_view"]]
    chosen = side_view or angles
    if not chosen:
        return None
    groups = by_direction(chosen)
    low, high = (np.mean([np.median([row[key] for row in group], axis=0) for group in groups], axis=0)
                 for key in ("low", "high"))
    return {"method": "side_view_2d" if side_view else "model_3d", "directions": len(groups),
            "frames": sum(row["frames"] for row in chosen), "low": low, "high": high}


def step_asymmetry(steps):
    """Signed left minus right step time in percent and its 95% margin."""
    def cells(rows):
        return [[row["seconds"] for row in rows if row["side"] == side] for side in ("left", "right")]

    groups = [cells(rows) for rows in by_direction(steps)]
    if any(len(times) < 2 for group in groups for times in group):
        groups = [cells(steps)]
        if any(len(times) < 2 for times in groups[0]):
            return None, None
    difference = np.mean([np.mean(left) - np.mean(right) for left, right in groups])
    average = np.mean([np.mean(times) for group in groups for times in group])
    residuals = np.concatenate([np.asarray(times) - np.mean(times) for group in groups for times in group])
    freedom = len(residuals) - 2 * len(groups)
    variance = (residuals ** 2).sum() / freedom
    error = np.sqrt(variance * sum(1 / len(times) for group in groups for times in group)) / len(groups)
    return 100 * difference / average, 100 * student_t.ppf(0.975, freedom) * error / average


def summarize(steps, angles):
    features = dict.fromkeys(VIDEO_FEATURES + EXTRA_FEATURES)
    if not steps:
        return features
    typical = {side: np.median([row["seconds"] for row in steps if row["side"] == side] or [np.nan])
               for side in ("left", "right")}
    # A step far from the usual one for the same leg is a missed or false contact.
    steps = [row for row in steps if 0.6 <= row["seconds"] / typical[row["side"]] <= 1.6]
    durations = [row["seconds"] for row in steps]
    features["cadence_spm"] = 60.0 / np.mean(durations)
    features["median_step_time_s"] = np.median(durations)
    signed, margin = step_asymmetry(steps)
    if signed is not None:
        features["step_asymmetry_pct"] = abs(signed)
        features["step_asymmetry_signed_pct"] = signed
        features["step_asymmetry_margin_pct"] = margin
    combined = combine_angles(angles)
    if combined and combined["method"] == "side_view_2d":
        knee = (combined["high"] - combined["low"])[:, 1]
        features["left_knee_range_deg"], features["right_knee_range_deg"] = knee
    return {name: round(float(value), 4) if value is not None else None for name, value in features.items()}


def read_video(video, options, segments, backend, preview_track=None, detailed=False):
    import cv2
    import mediapipe as mp

    if preview_track is not None:
        from .preview import image_landmarks
    if detailed:
        from .kinematics import collect_points, foot_phases, summarize_kinematics

    capture = cv2.VideoCapture(str(video), backend)
    try:
        if not capture.isOpened():
            return None, False
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 10 <= fps <= 240:
            raise ValueError("Video must have a known frame rate between 10 and 240 fps.")
        frames = [(math.ceil(start * fps), math.ceil(end * fps)) for start, end in segments]
        declared_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        steps, angles, reports, contact_events = [], [], [], []
        frame_index = 0
        early_decode_end = False
        for (start, end), segment in zip(frames, segments):
            poses, points = [], []
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                while frame_index < end:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame_index >= start:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        result = landmarker.detect_for_video(image, round(frame_index * 1000 / fps))
                        aspect = frame.shape[1] / frame.shape[0]
                        poses.append(lower_body_pose(result, aspect))
                        if detailed:
                            points.append(collect_points(result))
                        if preview_track is not None:
                            preview_track[frame_index] = image_landmarks(result)
                    frame_index += 1
            segment_steps, segment_angles, report = analyze_segment(poses, start, fps, segment)
            if frame_index < end:
                report["status"] = "incomplete_segment"
                early_decode_end |= declared_frames > frame_index + 1
            else:
                steps.extend(segment_steps)
                angles.extend(segment_angles)
                if detailed and segment_steps:
                    contact_events.extend(foot_phases(np.asarray(points), fps, aspect, start))
            reports.append(report)
        result = {"fps": fps, "decoder": capture.getBackendName(),
                  "features": summarize(steps, angles), "segments": reports}
        if detailed:
            result["kinematics"] = summarize_kinematics(combine_angles(angles), contact_events)
        return result, early_decode_end
    finally:
        capture.release()


def extract_video(video, pose_model, segments, *, preview_path=None, detailed=True):
    import cv2
    import mediapipe as mp

    if not Path(pose_model).is_file():
        raise ValueError(f"Pose model file not found: {pose_model}")
    if not Path(video).is_file():
        raise ValueError(f"Video file not found: {video}")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(pose_model).read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    track = {} if preview_path is not None else None
    backend = cv2.CAP_ANY
    result, early_end = read_video(video, options, segments, backend, track, detailed)
    if result is None:
        raise ValueError(f"Could not open video: {video}")
    if early_end and sys.platform == "win32" and result["decoder"] == "FFMPEG":
        # Some MP4 files stop decoding early in FFmpeg but read fully in Media Foundation.
        alternative_track = {} if preview_path is not None else None
        alternative, _ = read_video(video, options, segments, cv2.CAP_MSMF, alternative_track, detailed)
        if alternative and sum(item["frames"] for item in alternative["segments"]) > sum(
            item["frames"] for item in result["segments"]
        ):
            result, track, backend = alternative, alternative_track, cv2.CAP_MSMF
    if preview_path is not None:
        from .preview import write_comparison

        write_comparison(video, preview_path, backend, result["fps"], track)
    return result

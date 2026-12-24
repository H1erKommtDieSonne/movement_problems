import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


VIDEO_FEATURES = (
    "cadence_spm",
    "step_time_asymmetry_pct",
    "left_knee_rom_deg",
    "right_knee_rom_deg",
)
EXTRA_FEATURES = ("median_step_time_s",)
LOWER_BODY = (23, 24, 25, 26, 27, 28)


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


def lower_body_pose(result):
    if not result.pose_landmarks or not result.pose_world_landmarks:
        return np.full((6, 3), np.nan)
    image_pose = result.pose_landmarks[0]
    if any(
        not (point.visibility >= 0.5 and point.presence >= 0.5
             and 0 <= point.x <= 1 and 0 <= point.y <= 1)
        for point in (image_pose[index] for index in LOWER_BODY)
    ):
        return np.full((6, 3), np.nan)
    world_pose = result.pose_world_landmarks[0]
    return np.array([(world_pose[i].x, world_pose[i].y, world_pose[i].z) for i in LOWER_BODY])


def knee_flexion(hip, knee, ankle):
    thigh = hip - knee
    shin = ankle - knee
    angle = np.arctan2(np.linalg.norm(np.cross(thigh, shin), axis=1), (thigh * shin).sum(axis=1))
    flexion = 180.0 - np.degrees(angle)
    flexion[(np.linalg.norm(thigh, axis=1) < 1e-6) | (np.linalg.norm(shin, axis=1) < 1e-6)] = np.nan
    return flexion


def alternating_events(signal, fps, prominence):
    events = []
    for sign in (1, -1):
        indices, props = find_peaks(sign * signal, distance=max(1, round(0.35 * fps)), prominence=prominence)
        events.extend(zip(indices, [sign] * len(indices), props["prominences"]))
    alternating = []
    for event in sorted(events):
        if not alternating or event[1] != alternating[-1][1]:
            alternating.append(event)
        elif event[2] > alternating[-1][2]:
            alternating[-1] = event
    return alternating


def analyze_segment(poses, first_frame, fps, segment):
    poses = np.asarray(poses, dtype=float).reshape(-1, 6, 3)
    valid = np.isfinite(poses).all(axis=(1, 2))
    indices = np.flatnonzero(valid)
    report = {
        "start_s": segment[0], "end_s": segment[1], "frames": len(poses),
        "pose_coverage": round(float(valid.mean()), 3) if len(poses) else 0.0,
        "step_intervals": 0, "events": [],
    }
    if len(indices) < fps or len(indices) < 0.6 * len(poses):
        report["status"] = "insufficient_pose"
        return [], [], [], report

    # Interpolate only short gaps. Never measure a step across a longer gap.
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > round(0.2 * fps) + 1) + 1)
    intervals, left_angles, right_angles = [], [], []
    for run in runs:
        frames = np.arange(run[0], run[-1] + 1)
        if len(frames) < fps:
            continue
        coordinates = poses[run].reshape(-1, 18)
        filled = np.column_stack([np.interp(frames, run, column) for column in coordinates.T])
        smoothed = gaussian_filter1d(filled, sigma=0.06 * fps, axis=0).reshape(-1, 6, 3)
        lh, rh, lk, rk, la, ra = smoothed.transpose(1, 0, 2)
        # Estimate the forward axis perpendicular to the hip line in the camera's X/Z plane.
        hip_axis = np.median((lh - rh)[:, [0, 2]], axis=0)
        norm = np.linalg.norm(hip_axis)
        if norm < 1e-6:
            continue
        forward = hip_axis[::-1] * [-1, 1] / norm
        signal = (la - ra)[:, [0, 2]] @ forward
        leg_length = np.median(np.linalg.norm(lh - lk, axis=1) + np.linalg.norm(lk - la, axis=1))
        if leg_length < 1e-6:
            continue
        events = alternating_events(signal, fps, 0.08 * leg_length)
        accepted = []
        for previous, current in zip(events, events[1:]):
            seconds = (current[0] - previous[0]) / fps
            if 0.2 <= seconds <= 2.5:
                accepted.append((previous[0], current[0], current[1], seconds))
        if len(accepted) < 2:
            continue
        intervals.extend((sign, seconds) for _, _, sign, seconds in accepted)
        event_indices = {index for start, end, _, _ in accepted for index in (start, end)}
        report["events"].extend(
            {"time_s": round(float((frames[index] + first_frame) / fps), 3), "extremum": sign}
            for index, sign, _ in events if index in event_indices
        )
        # Only use parts of the recording with a usable sequence of steps.
        use = np.zeros(len(frames), dtype=bool)
        for start, end, _, _ in accepted:
            use[start:end + 1] = True
        left_angles.extend(knee_flexion(lh[use], lk[use], la[use]))
        right_angles.extend(knee_flexion(rh[use], rk[use], ra[use]))
    report["step_intervals"] = len(intervals)
    report["status"] = "ok" if intervals else "insufficient_steps"
    return intervals, left_angles, right_angles, report


def knee_range(angles):
    valid = np.asarray(angles)[np.isfinite(angles)]
    if not len(valid):
        return None
    low, high = np.percentile(valid, [5, 95])
    return float(high - low)


def summarize(intervals, left_angles, right_angles):
    features = dict.fromkeys(VIDEO_FEATURES + EXTRA_FEATURES)
    if not intervals:
        return features
    durations = [seconds for _, seconds in intervals]
    features["cadence_spm"] = 60.0 / np.mean(durations)
    features["median_step_time_s"] = np.median(durations)
    peaks = [seconds for sign, seconds in intervals if sign == 1]
    troughs = [seconds for sign, seconds in intervals if sign == -1]
    if len(peaks) >= 2 and len(troughs) >= 2:
        medians = [np.median(peaks), np.median(troughs)]
        features["step_time_asymmetry_pct"] = 100.0 * abs(medians[0] - medians[1]) / np.mean(medians)
    features["left_knee_rom_deg"] = knee_range(left_angles)
    features["right_knee_rom_deg"] = knee_range(right_angles)
    return {name: round(float(value), 4) if value is not None else None for name, value in features.items()}


def read_video(video, options, segments, backend, preview_track=None, detailed=False):
    import cv2
    import mediapipe as mp

    if preview_track is not None:
        from .preview import image_landmarks
    if detailed:
        from .kinematics import angle_samples, collect_points, foot_phases, summarize_kinematics

    capture = cv2.VideoCapture(str(video), backend)
    try:
        if not capture.isOpened():
            return None, False
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 10 <= fps <= 240:
            raise ValueError("Video must have a known frame rate between 10 and 240 fps.")
        frames = [(math.ceil(start * fps), math.ceil(end * fps)) for start, end in segments]
        declared_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        intervals, left_angles, right_angles, reports = [], [], [], []
        segment_angles, contact_events = [], []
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
                        poses.append(lower_body_pose(result))
                        if detailed:
                            points.append(collect_points(result))
                            aspect = frame.shape[1] / frame.shape[0]
                        if preview_track is not None:
                            preview_track[frame_index] = image_landmarks(result)
                    frame_index += 1
            times, left, right, report = analyze_segment(poses, start, fps, segment)
            if frame_index < end:
                report["status"] = "incomplete_segment"
                early_decode_end |= declared_frames > frame_index + 1
            else:
                intervals.extend(times)
                left_angles.extend(left)
                right_angles.extend(right)
                if detailed and times:
                    samples = np.asarray(points)
                    segment_angles.append(angle_samples(samples))
                    contact_events.extend(foot_phases(samples, fps, aspect, start))
            reports.append(report)
        result = {"fps": fps, "decoder": capture.getBackendName(),
                  "features": summarize(intervals, left_angles, right_angles), "segments": reports}
        if detailed:
            samples = np.concatenate(segment_angles) if segment_angles else np.empty((0, 2, 3))
            result["kinematics"] = summarize_kinematics(samples, contact_events)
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

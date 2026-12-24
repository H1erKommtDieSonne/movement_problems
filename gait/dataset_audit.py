"""Screen a local video dataset and suggest intervals for manual review."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .video import analyze_segment, lower_body_pose, summarize


SCAN_FPS = 12
SCAN_WIDTH = 720


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def candidate_runs(observations, fps):
    """Split projected movement at stops, reversals and missing observations."""
    valid = np.flatnonzero(np.isfinite(observations).all(axis=1))
    for group in np.split(valid, np.flatnonzero(np.diff(valid) > 0.35 * fps + 1) + 1):
        if len(group) < 1.4 * fps:
            continue
        indices = np.arange(group[0], group[-1] + 1)
        coordinates = np.column_stack([
            np.interp(indices, group, observations[group, col]) for col in range(3)
        ])
        torso_size = np.median(coordinates[:, 2])
        position = np.column_stack([
            coordinates[:, :2] / torso_size,
            2 * np.log(coordinates[:, 2] / torso_size),
        ])
        smoothed = gaussian_filter1d(position, 0.26 * fps, axis=0)
        centered = smoothed - np.mean(smoothed, axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        travel = centered @ axes[0]
        speed = np.gradient(travel) * fps
        threshold = max(0.13, 0.15 * np.percentile(np.abs(speed), 80))
        direction = np.where(speed > threshold, 1, np.where(speed < -threshold, -1, 0))
        breaks = np.flatnonzero(np.diff(direction)) + 1
        for run in np.split(np.arange(len(direction)), breaks):
            if direction[run[0]] == 0 or len(run) < 1.4 * fps:
                continue
            if abs(travel[run[-1]] - travel[run[0]]) < 0.55:
                continue
            yield int(indices[run[0]]), int(indices[run[-1]] + 1)


def projected_position(result, aspect):
    if not result.pose_landmarks:
        return [np.nan] * 3
    points = [result.pose_landmarks[0][i] for i in (11, 12, 23, 24)]
    if not all(p.visibility >= 0.5 and p.presence >= 0.5 and
               0 <= p.x <= 1 and 0 <= p.y <= 1 for p in points):
        return [np.nan] * 3
    shoulders, hips = np.array([(p.x * aspect, p.y) for p in points]).reshape(2, 2, 2).mean(axis=1)
    size = np.linalg.norm(shoulders - hips)
    return [*hips, size] if size > 1e-4 else [np.nan] * 3


def audit_video(record, root, model_path, preview_path=None):
    path = root / record["video"]
    report = {"record_id": record["record_id"], "status": "unreadable"}
    with path.open("rb") as handle:
        report["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return report
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or not 10 <= fps <= 240:
            report["status"] = "invalid_fps"
            return report
        stride = max(1, round(fps / SCAN_FPS))
        scan_fps = fps / stride
        report.update(fps=fps, duration_s=round(frame_count / fps, 2),
                      width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), scan_fps=scan_fps)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        positions, poses = [], []
        track = {}
        if preview_path is not None:
            from .preview import image_landmarks, write_comparison
        index = 0
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
            while capture.grab():
                if index % stride == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                    height, width = frame.shape[:2]
                    if width > SCAN_WIDTH:
                        frame = cv2.resize(frame, (SCAN_WIDTH, round(height * SCAN_WIDTH / width)),
                                           interpolation=cv2.INTER_AREA)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = model.detect_for_video(image, round(1000 * index / fps))
                    positions.append(projected_position(result, width / height))
                    poses.append(lower_body_pose(result))
                    if preview_path is not None:
                        track[index] = image_landmarks(result)
                index += 1
        if not poses:
            return report
        poses = np.asarray(poses)
        report.update(status="no_usable_segments", scanned_frames=len(poses),
                      pose_coverage=round(float(np.isfinite(poses).all(axis=(1, 2)).mean()), 3),
                      decode_short=index + stride < frame_count, segments=[])
        intervals, left_angles, right_angles = [], [], []
        for start, stop in candidate_runs(np.asarray(positions), scan_fps):
            times = (round(start / scan_fps, 3), round(stop / scan_fps, 3))
            steps, left, right, detail = analyze_segment(poses[start:stop], start, scan_fps, times)
            report["segments"].append(detail)
            intervals.extend(steps)
            left_angles.extend(left)
            right_angles.extend(right)
        report["features"] = summarize(intervals, left_angles, right_angles)
        if intervals:
            report["status"] = "candidate_features"
        if preview_path is not None:
            backend = capture.get(cv2.CAP_PROP_BACKEND)
            capture.release()
            temporary = preview_path.with_suffix(".tmp.mp4")
            write_comparison(path, temporary, int(backend), fps, track, stride=stride)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise ValueError("No comparison video produced.")
            temporary.replace(preview_path)
        return report
    finally:
        capture.release()


def run_job(record, root, model, output, preview_dir):
    cv2.setNumThreads(1)
    try:
        preview = preview_dir / f"{record['record_id']}.mp4" if preview_dir else None
        report = audit_video(record, root, model, preview)
    except (OSError, ValueError, RuntimeError) as error:
        report = {"record_id": record["record_id"], "status": "error",
                  "error_type": type(error).__name__}
    write_json(output / f"{record['record_id']}.json", report)
    return report["record_id"], report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("videos", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    data = json.loads(args.metadata.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.previews:
        args.previews.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(run_job, row, args.videos, args.pose_model, args.output, args.previews)
                for row in data["records"]]
        for job in jobs:
            print(*job.result(), flush=True)


if __name__ == "__main__":
    main()

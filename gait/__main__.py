import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import classifier
from .video import EXTRA_FEATURES, VIDEO_FEATURES, extract_video, parse_segments


DEFAULT_POSE_MODEL = Path("models/pose_landmarker_full.task")
MANIFEST_COLUMNS = ("participant_id", "diagnosis", "video", "segments")


def json_output(value, destination=None):
    output = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if destination is None:
        sys.stdout.write(output)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output, encoding="utf-8")


def batch_extract(manifest, pose_model, output, report_path):
    destinations = {output.resolve(), report_path.resolve()}
    if len(destinations) != 2 or destinations.intersection({manifest.resolve(), pose_model.resolve()}):
        raise ValueError("Output paths must be distinct from the manifest and pose model.")
    if not pose_model.is_file():
        raise ValueError(f"Pose model file not found: {pose_model}")
    jobs = []
    seen = set()
    rows = classifier.read_csv(manifest, MANIFEST_COLUMNS)
    has_protocol = "protocol" in rows[0][1]
    metadata_columns = ["participant_id", "diagnosis", "video"]
    if has_protocol:
        metadata_columns.append("protocol")
    for line, row in rows:
        if not all(row[name] for name in metadata_columns):
            raise ValueError(f"Missing manifest value on line {line}.")
        video = (manifest.parent / row["video"]).resolve()
        if video in destinations:
            raise ValueError(f"Output path would overwrite the video on line {line}.")
        if video in seen:
            raise ValueError(f"Duplicate video on line {line}. Put all its segments in a single row.")
        seen.add(video)
        skip_reason = row.get("skip_reason", "")
        segments = []
        if not skip_reason:
            try:
                segments = parse_segments(row["segments"].split(";"))
            except ValueError as exc:
                raise ValueError(f"Manifest line {line}. {exc}") from exc
        jobs.append((row, video, segments, skip_reason))

    records, reports = [], []
    for row, video, segments, skip_reason in jobs:
        metadata = {key: row[key] for key in metadata_columns}
        if skip_reason:
            reports.append({**metadata, "status": "skipped", "skip_reason": skip_reason})
            continue
        try:
            report = extract_video(video, pose_model, segments)
        except ValueError as exc:
            reports.append({**metadata, "status": "error", "error": str(exc)})
            continue
        usable = report["features"]["cadence_spm"] is not None
        status = "ok" if usable else "no_usable_steps"
        if usable and any(segment["status"] != "ok" for segment in report["segments"]):
            status = "partial"
        reports.append({**metadata, "status": status, **report})
        if usable:
            records.append({**metadata, **report["features"]})

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*metadata_columns, *VIDEO_FEATURES, *EXTRA_FEATURES])
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "videos_total": len(jobs), "videos_with_features": len(records),
        "videos_partial": sum(report["status"] == "partial" for report in reports),
    }
    skipped = sum(report["status"] == "skipped" for report in reports)
    if skipped:
        summary["videos_skipped"] = skipped
    quality = {**summary, "videos": reports}
    if has_protocol:
        status_keys = ["ok", "partial", "no_usable_steps", "error"]
        if skipped:
            status_keys.append("skipped")
        counts = defaultdict(lambda: dict.fromkeys(status_keys, 0))
        for report in reports:
            counts[report["protocol"], report["diagnosis"]][report["status"]] += 1
        quality["by_protocol_and_diagnosis"] = [
            {"protocol": protocol, "diagnosis": diagnosis, **statuses}
            for (protocol, diagnosis), statuses in sorted(counts.items())
        ]
    json_output(quality, report_path)
    json_output(summary)
    return 0 if len(records) + skipped == len(jobs) and not summary["videos_partial"] else 2


def add_video_arguments(parser):
    parser.add_argument("video", type=Path)
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--segment", action="append", required=True, metavar="START:END",
                        help="Straight walking interval in seconds. Repeat for each pass.")


def arguments():
    parser = argparse.ArgumentParser(description="Estimate gait parameters and evaluate a research classifier.")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Extract parameters and quality information from one video.")
    add_video_arguments(extract)
    extract.add_argument("--out", type=Path, help="Write the JSON report to this file.")

    batch = commands.add_parser("extract-batch", help="Extract a features CSV from a video manifest.")
    batch.add_argument("manifest", type=Path)
    batch.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--report", type=Path, required=True)

    train = commands.add_parser("train", help="Cross-validate and train on a CSV of gait parameters.")
    train.add_argument("csv", type=Path)
    train.add_argument("--participant-col", default="participant_id")
    train.add_argument("--label-col", default="diagnosis")
    train.add_argument("--healthy-label", action="append", required=True)
    train.add_argument("--affected-label", action="append", required=True)
    train.add_argument("--exclude-label", action="extend", nargs="+", default=[], metavar="LABEL",
                       help="Skip rows with these explicitly excluded labels.")
    train.add_argument("--protocol-col", default="protocol")
    train.add_argument("--train-protocol", help="Use measurements from this recording protocol for training.")
    train.add_argument("--test-protocol", help="Evaluate on this recording protocol using unseen participants only.")
    train.add_argument("--feature", action="append", help="Numeric feature column. Repeat to override video defaults.")
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--report", type=Path)

    predict_table = commands.add_parser("predict", help="Score participants in a CSV using a locally trained model.")
    predict_table.add_argument("csv", type=Path)
    predict_table.add_argument("--model", type=Path, required=True)

    predict_video = commands.add_parser("predict-video", help="Extract features and score one video.")
    add_video_arguments(predict_video)
    predict_video.add_argument("--model", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == "extract":
        if args.out and args.out.resolve() in {args.video.resolve(), args.pose_model.resolve()}:
            raise ValueError("Report path must differ from the video and pose model paths.")
        report = extract_video(args.video, args.pose_model, parse_segments(args.segment))
        json_output(report, args.out)
        return 0 if all(segment["status"] == "ok" for segment in report["segments"]) else 2
    if args.command == "extract-batch":
        return batch_extract(args.manifest, args.pose_model, args.out, args.report)
    if args.command == "train":
        paths = [args.csv.resolve(), args.model.resolve()]
        if args.report:
            paths.append(args.report.resolve())
        if len(set(paths)) != len(paths):
            raise ValueError("Training data, model and report must have different paths.")
        report = classifier.train(
            args.csv, args.feature or VIDEO_FEATURES, args.participant_col, args.label_col,
            args.healthy_label, args.affected_label, args.model, excluded=args.exclude_label,
            protocol_col=args.protocol_col, train_protocol=args.train_protocol, test_protocol=args.test_protocol,
        )
        json_output(report, args.report)
        return 0

    bundle = classifier.load_model(args.model)
    features = bundle["features"]
    if args.command == "predict":
        person_col = bundle["participant_col"]
        rows = classifier.read_csv(args.csv, [person_col, *features])
        people, matrix, _ = classifier.participant_data(rows, person_col, features)
        json_output([{"participant_id": person, **score}
                     for person, score in zip(people, classifier.predict(bundle, matrix))])
        return 0

    missing = set(features) - set(VIDEO_FEATURES + EXTRA_FEATURES)
    if missing:
        raise ValueError(f"The saved model needs columns that video extraction cannot produce: {', '.join(sorted(missing))}")
    report = extract_video(args.video, args.pose_model, parse_segments(args.segment))
    if report["features"]["cadence_spm"] is None:
        json_output({"prediction": None, **report})
        return 2
    values = np.array([[report["features"][name] for name in features]], dtype=float)
    if np.isnan(values).all():
        json_output({"prediction": None, **report})
        return 2
    json_output({"prediction": classifier.predict(bundle, values)[0], **report})
    return 0 if all(segment["status"] == "ok" for segment in report["segments"]) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError) as error:
        sys.exit(str(error))

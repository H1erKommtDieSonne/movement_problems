"""Fit the Data5 research baseline using annotated passes and physician codes."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .classifier import train
from .data5_prediction import usable_features
from .video import VIDEO_FEATURES, extract_video


def doctor_label(codes):
    codes = set(codes)
    if codes == {"1"}:
        return "healthy"
    if codes and codes <= {str(i) for i in range(2, 14)}:
        return "affected"
    return None


def measure(record_id, path, pose_model, segments):
    import cv2

    cv2.setNumThreads(1)
    try:
        return extract_video(path, pose_model, [tuple(segment) for segment in segments], detailed=False), None
    except (ValueError, RuntimeError, OSError) as exc:
        return None, {"record_id": record_id, "reason": "extraction_error",
                      "error_type": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--videos", type=Path, default=Path("../data5"))
    args = parser.parse_args()
    metadata = json.loads(Path("data/data5_metadata.json").read_text(encoding="utf-8"))["records"]
    annotations = json.loads(Path("data/data5_annotations.json").read_text(encoding="utf-8"))["records"]
    pose_model = Path("models/pose_landmarker_full.task")
    results = Path("results")
    results.mkdir(exist_ok=True)
    included, excluded, eligible = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in metadata:
            record_id = record["record_id"]
            annotation = annotations[record_id]
            label = doctor_label(record["diagnosis_codes"])
            if not annotation["segments"] or label is None:
                reason = "no_overground_passes" if not annotation["segments"] else "unmapped_diagnosis"
                excluded.append({"record_id": record_id, "reason": reason})
                continue
            task = pool.submit(measure, record_id, args.videos / record["video"], pose_model,
                               annotation["segments"])
            eligible.append((record, label, task))
        for record, label, task in eligible:
            record_id = record["record_id"]
            report, error = task.result()
            if error or not usable_features(report):
                excluded.append(error or {"record_id": record_id, "reason": "insufficient_features"})
                print(record_id, excluded[-1]["reason"], flush=True)
                continue
            included.append({"record_id": record_id, "participant_id": record["candidate_participant_id"],
                             "label": label, **{key: report["features"][key] for key in VIDEO_FEATURES}})
            print(record_id, "ok", flush=True)

    features_file = results / "data5_training_features.csv"
    with features_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["record_id", "participant_id", "label", *VIDEO_FEATURES])
        writer.writeheader()
        writer.writerows(included)
    temporary_model = Path("models/data5_classifier.tmp.joblib")
    report = train(features_file, VIDEO_FEATURES, "participant_id", "label", ["healthy"], ["affected"],
                   temporary_model, include_fold_details=True)
    report["label_source"] = "Physician codes: 1 vs 2–13; unmapped codes excluded"
    report["input_video_count"] = len(metadata)
    report["video_class_counts"] = dict(Counter(row["label"] for row in included))
    report["excluded"] = excluded
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (results / "data5_classifier_validation.json").write_text(rendered + "\n", encoding="utf-8")
    temporary_model.replace("models/data5_classifier.joblib")
    print(rendered)


if __name__ == "__main__":
    main()

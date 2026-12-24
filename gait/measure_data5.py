"""Calculate and cache all Data5 measurements from the annotated passes."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .video import extract_video


def measure(record_id, source, segments, model, output, unusable=False):
    import cv2

    cv2.setNumThreads(1)
    if unusable or not segments:
        report = {"status": "no_passes"}
    else:
        try:
            report = extract_video(source, model, [tuple(interval) for interval in segments])
            report["status"] = "ok"
        except (ValueError, RuntimeError, OSError) as exc:
            report = {"status": "error", "error": str(exc)}
    report["input_segments"] = segments
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        temp = Path(directory) / "report.json"
        temp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                        encoding="utf-8")
        temp.replace(output / f"{record_id}.json")
    return record_id, report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    metadata = json.loads(Path("data/data5_metadata.json").read_text(encoding="utf-8"))["records"]
    drafts = json.loads(Path("data/data5_annotations.json").read_text(encoding="utf-8"))["records"]
    output = Path("results/data5_measurements")
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for record in metadata:
            record_id = record["record_id"]
            review = Path("data/data5_review") / f"{record_id}.json"
            annotation = json.loads(review.read_text(encoding="utf-8")) if review.is_file() else drafts[record_id]
            jobs.append(executor.submit(
                measure, record_id, Path("../data5") / record["video"], annotation["segments"],
                Path("models/pose_landmarker_full.task"), output, annotation["unusable"],
            ))
        for job in jobs:
            print(*job.result(), flush=True)


if __name__ == "__main__":
    main()

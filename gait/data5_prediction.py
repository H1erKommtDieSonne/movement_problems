"""Use the locally trained research classifier with its input quality checks."""

import numpy as np

from .classifier import load_model, predict
from .video import VIDEO_FEATURES


def usable_features(report):
    steps = sum(row["step_intervals"] for row in report["segments"] if row["status"] == "ok")
    return steps >= 4 and all(report["features"].get(name) is not None for name in VIDEO_FEATURES)


def classify_report(report, path):
    if not path.is_file():
        return {"status": "model_unavailable"}
    if not usable_features(report):
        return {"status": "insufficient_features"}
    bundle = load_model(path)
    if tuple(bundle["features"]) != VIDEO_FEATURES:
        raise ValueError("Набор признаков локального классификатора не совпадает с текущей версией.")
    matrix = np.array([[report["features"][name] for name in bundle["features"]]], dtype=float)
    return {"status": "ok", **predict(bundle, matrix)[0]}

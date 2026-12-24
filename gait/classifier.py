import csv
import math
from collections import defaultdict

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        try:
            dialect = csv.Sniffer().sniff(header, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        handle.seek(0)
        reader = csv.DictReader(handle, dialect=dialect)
        reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Duplicate column names in {path.name}.")
        missing = set(required) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns in {path.name}: {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Incorrect number of cells in {path.name}, line {reader.line_num}.")
            rows.append((reader.line_num, {key: value.strip() for key, value in row.items()}))
    if not rows:
        raise ValueError(f"No data rows in {path.name}.")
    return rows


def numeric_value(value, feature, line):
    if value.casefold() in {"", "na", "nan", "null"}:
        return np.nan
    try:
        number = float(value.replace(",", "."))
        if math.isfinite(number):
            return number
    except ValueError:
        pass
    raise ValueError(f"Expected a finite number in column {feature!r}, line {line}.")


def participant_data(rows, participant_col, features, label_col=None, labels=None):
    measurements = defaultdict(list)
    targets = {}
    for line, row in rows:
        person = row[participant_col]
        if not person:
            raise ValueError(f"Missing participant ID on line {line}.")
        measurements[person].append([numeric_value(row[name], name, line) for name in features])
        if label_col is not None:
            label = row[label_col].casefold()
            if label not in labels:
                raise ValueError(f"Unmapped or empty label on line {line}. Specify its class explicitly.")
            if targets.setdefault(person, labels[label]) != labels[label]:
                raise ValueError(f"Conflicting classes for the same participant on line {line}.")

    # Each participant contributes once, regardless of the number of videos.
    people = list(measurements)
    matrix = np.array([np.ma.median(np.ma.masked_invalid(measurements[p]), axis=0).filled(np.nan) for p in people])
    if np.isnan(matrix).all(axis=1).any():
        raise ValueError("At least one participant has no measurements for the selected features.")
    target = np.array([targets[person] for person in people], dtype=int) if targets else None
    return people, matrix, target


def performance(target, predicted):
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(target, predicted, labels=[0, 1]).ravel())
    return {
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def class_counts(target):
    healthy, affected = np.bincount(target, minlength=2).tolist()
    return {"healthy": healthy, "affected": affected}


def score_performance(target, scores):
    return {**performance(target, scores > 0.5), "roc_auc": float(roc_auc_score(target, scores))}


def protocol_validation(rows, protocol, train_people, participant_col, features, label_col, labels, estimator, baseline):
    unseen = [(line, row) for line, row in rows if row[participant_col] not in train_people]
    repeated = {row[participant_col] for _, row in rows if row[participant_col] in train_people}
    report = {
        "protocol": protocol, "eligible_rows": len(rows), "evaluated_rows": len(unseen),
        "overlapping_participants_excluded": len(repeated),
    }
    if not unseen:
        return {**report, "status": "no_unseen_participants", "participants": 0,
                "class_counts": {"healthy": 0, "affected": 0}}
    people, matrix, target = participant_data(unseen, participant_col, features, label_col, labels)
    counts = class_counts(target)
    report.update(participants=len(people), class_counts=counts)
    if not all(counts.values()):
        return {**report, "status": "one_class_only"}
    return {
        **report, "status": "ok",
        "logistic_regression": score_performance(target, estimator.predict_proba(matrix)[:, 1]),
        "majority_baseline": performance(target, baseline.predict(matrix)),
    }


def train(csv_path, features, participant_col, label_col, healthy, affected, model_path, *,
          excluded=(), protocol_col="protocol", train_protocol=None, test_protocol=None,
          include_fold_details=False):
    train_protocol = train_protocol.strip() if train_protocol is not None else None
    test_protocol = test_protocol.strip() if test_protocol is not None else None
    if train_protocol == "" or test_protocol == "":
        raise ValueError("Recording protocol names must be nonempty.")
    if test_protocol is not None and (train_protocol is None or train_protocol.casefold() == test_protocol.casefold()):
        raise ValueError("Use distinct --train-protocol and --test-protocol values for a protocol validation.")
    metadata = [participant_col, label_col]
    if train_protocol is not None:
        metadata.append(protocol_col)
    if len(set(metadata)) != len(metadata) or set(metadata).intersection(features):
        raise ValueError("Participant IDs, labels and protocol names must be separate from the features.")
    if len(set(features)) != len(features):
        raise ValueError("Feature columns must be unique.")
    healthy = {value.strip().casefold() for value in healthy}
    affected = {value.strip().casefold() for value in affected}
    excluded = {value.strip().casefold() for value in excluded}
    if not healthy or not affected or healthy & affected or "" in healthy | affected:
        raise ValueError("Supply distinct, nonempty labels for the healthy and affected classes.")
    if excluded.intersection(healthy | affected):
        raise ValueError("An excluded label cannot also be in either training class.")
    labels = {**dict.fromkeys(healthy, 0), **dict.fromkeys(affected, 1)}
    source_rows = read_csv(csv_path, [*metadata, *features])
    rows = source_rows
    if train_protocol is not None:
        rows = [(line, row) for line, row in rows if row[protocol_col].casefold() == train_protocol.casefold()]
    included = [(line, row) for line, row in rows if row[label_col].casefold() not in excluded]
    if not included:
        raise ValueError("No training rows after filtering by protocol and label.")
    people, matrix, target = participant_data(included, participant_col, features, label_col, labels)
    counts = class_counts(target)
    minority_count = min(counts.values())
    if minority_count < 2:
        raise ValueError(f"Need at least two distinct participants per class for cross-validation. "
                         f"Found {counts['healthy']} healthy and {counts['affected']} affected.")
    if np.isnan(matrix).all(axis=0).any():
        missing = [name for name, column in zip(features, matrix.T) if np.isnan(column).all()]
        raise ValueError(f"Features without any values: {', '.join(missing)}. Select usable columns with --feature.")

    folds = min(5, minority_count)
    validation = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    splits = list(validation.split(matrix, target))
    estimator = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    scores = cross_val_predict(estimator, matrix, target, cv=splits, method="predict_proba")[:, 1]
    baseline = DummyClassifier(strategy="most_frequent")
    majority = cross_val_predict(baseline, matrix, target, cv=splits)
    report = {
        "input_rows": len(rows), "participants": len(people),
        "class_counts": counts, "excluded_label_rows": len(rows) - len(included),
        "validation_folds": folds, "features": list(features),
        "participants_with_feature": dict(zip(features, (~np.isnan(matrix)).sum(axis=0).tolist())),
        "logistic_regression": score_performance(target, scores), "majority_baseline": performance(target, majority),
    }
    if include_fold_details:
        report["fold_details"] = [
            {
                "fold": fold,
                "training_participants": [people[i] for i in train_indices],
                "test_predictions": [
                    {"participant_id": people[i], "expected": int(target[i]),
                     "predicted": int(scores[i] > 0.5), "score": float(scores[i])}
                    for i in test_indices
                ],
                "performance": score_performance(target[test_indices], scores[test_indices]),
            }
            for fold, (train_indices, test_indices) in enumerate(splits, 1)
        ]
    estimator.fit(matrix, target)
    if train_protocol is not None:
        report["train_protocol"] = train_protocol
    if test_protocol is not None:
        test_rows = [(line, row) for line, row in source_rows if row[protocol_col].casefold() == test_protocol.casefold()]
        test_included = [(line, row) for line, row in test_rows if row[label_col].casefold() not in excluded]
        report["protocol_validation"] = protocol_validation(
            test_included, test_protocol, set(people), participant_col, features, label_col, labels,
            estimator, baseline.fit(matrix, target),
        )
        report["protocol_validation"]["excluded_label_rows"] = len(test_rows) - len(test_included)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "estimator": estimator, "features": tuple(features), "participant_col": participant_col,
        "sklearn_version": sklearn.__version__, "train_protocol": train_protocol,
    }, model_path)
    return report


def load_model(path):
    # joblib files can execute code during loading. Use locally trained models only.
    return joblib.load(path)


def predict(bundle, matrix):
    scores = bundle["estimator"].predict_proba(matrix)[:, 1]
    return [{"predicted_class": "affected" if score > 0.5 else "healthy",
             "affected_score": round(float(score), 6)} for score in scores]

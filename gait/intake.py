"""Check a new recording and add it to the Data5 registry."""

import json
import re
import shutil
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL, OLD_PROTOCOL = "home_v2", "old"
FOOTWEAR = {"barefoot": "Босиком", "socks": "В носках", "shoes": "В обуви"}
SUPPORT = {"none": "Без опоры", "cane": "Трость", "crutches": "Костыли", "walker": "Ходунки",
           "orthosis": "Ортез", "other": "Другое (описать в заметке)"}
SIDES = {"none": "Нет или не относится", "left": "Левая", "right": "Правая", "both": "Обе", "unknown": "Неизвестно"}
_lock = threading.Lock()


def paths(root=ROOT):
    root = Path(root)
    return {
        "metadata": root / "data/data5_metadata.json", "annotations": root / "data/data5_annotations.json",
        "videos": root.parent / "data5", "scan": root / "results/data5_scan",
        "measurements": root / "results/data5_measurements", "previews": root / "results/data5_previews",
        "incoming": root / "results/incoming", "model": root / "models/pose_landmarker_full.task",
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def segments_from_scan(scan):
    """Trim automatically found passes by 0.25 s on both ends."""
    duration = scan.get("duration_s", 0)
    trimmed = [(round(row["start_s"] + 0.25, 3), round(min(duration, row["end_s"]) - 0.25, 3))
               for row in scan.get("segments", []) if row["status"] == "ok"]
    return [[start, end] for start, end in trimmed if end - start >= 1.0]


def find_duplicate(sha256, root=ROOT):
    for path in sorted(paths(root)["scan"].glob("*.json")):
        if read_json(path).get("sha256") == sha256:
            return path.stem
    return None


def analyze_recording(folder, source, root=ROOT):
    """Measure a staged video. A recording without passes is still returned, with its reason."""
    from .dataset_audit import audit_video
    from .video import extract_video

    model = paths(root)["model"]
    scan = audit_video({"video": source.name, "record_id": "upload"}, source.parent, model)
    if scan["status"] in {"unreadable", "invalid_fps"}:
        raise ValueError("Видео не открывается или у него неизвестная частота кадров.")
    segments = segments_from_scan(scan)
    if not segments:
        return {"scan": scan, "segments": [], "report": {"status": "no_passes", "input_segments": []}, "preview": None}
    preview = folder / "comparison.mp4"
    report = extract_video(source, model, [tuple(pair) for pair in segments], preview_path=preview)
    return {"scan": scan, "segments": segments, "preview": preview,
            "report": {**report, "status": "ok", "input_segments": segments}}


def quality_checks(scan, report):
    """Rows of (level, title, explanation), where level is ok, warning or bad."""
    rows = []

    def add(level, title, text):
        rows.append({"level": level, "title": title, "text": text})

    fps = scan.get("fps", 0)
    add("ok" if fps >= 50 else "warning" if fps >= 24 else "bad", "Частота кадров",
        f"{fps:.0f} кадров/с" + ("" if fps >= 50 else ", лучше 60"))
    short_side = min(scan.get("width", 0), scan.get("height", 0))
    add("ok" if short_side >= 1080 else "warning" if short_side >= 720 else "bad", "Разрешение",
        f"{scan.get('width')}×{scan.get('height')}" + ("" if short_side >= 1080 else ", лучше 1920×1080"))
    passes = [row for row in report.get("segments", []) if row["status"] == "ok"]
    if not passes:
        add("bad", "Проходы", "прямые проходы с распознанными шагами не найдены")
        return rows
    steps = sum(row["step_intervals"] for row in passes)
    add("ok" if steps >= 20 else "warning" if steps >= 8 else "bad", "Шаги",
        f"измерено {steps} в {len(passes)} проходах" + ("" if steps >= 20 else ", нужно от 20"))
    side_views = sum(row["view_deg"] >= 60 for row in passes)
    add("ok" if side_views == len(passes) else "warning" if side_views else "bad", "Съёмка сбоку",
        f"сбоку {side_views} из {len(passes)} проходов")
    sides = {row["near_side"] for row in passes}
    add("ok" if len(sides) == 2 else "warning", "Туда и обратно",
        "есть проходы в обе стороны" if len(sides) == 2 else "проходы только в одну сторону, ноги нельзя сравнить")
    coverage = min(row["pose_coverage"] for row in passes)
    add("ok" if coverage >= 0.9 else "warning", "Видимость ног",
        f"ноги видны минимум на {coverage:.0%} кадров прохода")
    return rows


def people(records):
    """Latest known data for every participant."""
    return {row["candidate_participant_id"]: row for row in records}


def next_id(prefix, used):
    numbers = [int(match[1]) for value in used if (match := re.fullmatch(prefix + r"(\d+)", value))]
    return f"{prefix}{max(numbers, default=0) + 1:03d}"


def validate(person, visit, codes, known_codes, previous):
    from .train_data5 import doctor_label

    limits = {"age_years": (1, 120), "height_cm": (50, 260), "weight_kg": (10, 500)}
    if person.get("sex") not in {"F", "M"} or any(
        person.get(key) is None or not low <= person[key] <= high for key, (low, high) in limits.items()
    ):
        raise ValueError("Заполните пол, возраст, рост и вес.")
    if not set(codes) <= set(known_codes):
        raise ValueError("Неизвестный код диагноза.")
    if "1" in codes and len(codes) > 1:
        raise ValueError("«Здоров» нельзя выбрать вместе с диагнозом.")
    # Old recordings may lack these answers. They stay empty instead of being guessed.
    unknown = {None} if visit["old"] else set()
    if (visit["footwear"] not in FOOTWEAR.keys() | unknown or visit["support"] not in SUPPORT.keys() | unknown
            or visit["affected_side"] not in SIDES):
        raise ValueError("Укажите обувь, опору и больную сторону.")
    if not visit["old"] and None in (visit["date"], visit["pain"], visit["fatigue"]):
        raise ValueError("Укажите дату съёмки, боль и усталость от 0 до 10.")
    if visit["support"] == "other" and not visit["note"]:
        raise ValueError("Опишите опору в заметке.")
    if "1" in codes and ((visit["pain"] or 0) > 0 or visit["support"] not in {"none", None}):
        raise ValueError("Для нормы нужны боль 0 и ходьба без опоры. Уберите «Здоров» или исправьте данные.")
    if visit["retest"] and not previous:
        raise ValueError("Повторная съёмка возможна только для человека, который уже есть в базе.")
    label = doctor_label(codes)
    # Training accepts a single class per person.
    if label and any((old := doctor_label(row["diagnosis_codes"])) and old != label for row in previous):
        raise ValueError("Диагноз расходится с прежними записями этого человека (здоров или болен). "
                         "Проверьте участника и диагноз.")


def add_recording(source, analysis, checks, person, visit, codes, participant_id=None, root=ROOT):
    """Store all files first and the registry last. On failure the new files are removed."""
    where = paths(root)
    with _lock:
        metadata, annotations = read_json(where["metadata"]), read_json(where["annotations"])
        records = metadata["records"]
        duplicate = find_duplicate(analysis["scan"]["sha256"], root)
        if duplicate:
            raise ValueError(f"Это видео уже есть в базе: {duplicate}.")
        previous = [row for row in records if row["candidate_participant_id"] == participant_id]
        if participant_id and not previous:
            raise ValueError("Участник не найден в базе.")
        validate(person, visit, codes, metadata["diagnosis_dictionary"], previous)
        used = {row["record_id"] for row in records} | set(annotations["records"])
        for folder in ("videos", "scan", "measurements", "previews"):
            used |= {path.stem for path in where[folder].glob("V*")}
        record_id = next_id("V", used)
        participant_id = participant_id or next_id("P", people(records))
        targets = {
            "video": where["videos"] / f"{record_id}{source.suffix.lower()}",
            "scan": where["scan"] / f"{record_id}.json",
            "measurement": where["measurements"] / f"{record_id}.json",
            "preview": where["previews"] / f"{record_id}.mp4",
        }
        records.append({
            "record_id": record_id, "video": targets["video"].name, "candidate_participant_id": participant_id,
            "identity_status": "confirmed", "sex": person["sex"], "height_cm": person["height_cm"],
            "weight_kg": person["weight_kg"], "age_years": person["age_years"], "diagnosis_codes": list(codes),
            "gait_label": None, "protocol": OLD_PROTOCOL if visit["old"] else PROTOCOL, "match_note": None, "visit": visit, "quality": checks,
        })
        annotations["records"][record_id] = {
            "segments": analysis["segments"], "unusable": not analysis["segments"], "gait_label": None,
            "protocol": "overground", "note": "Проходы найдены автоматически.",
        }
        originals = {key: where[key].read_bytes() for key in ("metadata", "annotations")}
        try:
            for target in targets.values():
                target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, targets["video"])
            write_json(targets["scan"], {**analysis["scan"], "record_id": record_id})
            write_json(targets["measurement"], analysis["report"])
            if analysis["preview"]:
                shutil.copy2(analysis["preview"], targets["preview"])
            for key, value in originals.items():
                where[key].with_suffix(".backup.json").write_bytes(value)
            write_json(where["annotations"], annotations)
            write_json(where["metadata"], metadata)
        except Exception:
            where["annotations"].write_bytes(originals["annotations"])
            for target in targets.values():
                target.unlink(missing_ok=True)
            raise
    return record_id, participant_id

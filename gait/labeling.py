"""Blind visual gait ratings, stored separately for every rater."""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/data5_metadata.json"
VIDEO_ROOT = ROOT.parent / "data5"
RATINGS = ROOT / "data/gait_ratings"
CLIPS = ROOT / "results/labeling_videos"

GAIT = {
    "no_visible_deviation": "Без заметного отклонения",
    "visible_deviation": "Видно отклонение",
    "uncertain": "Неясно",
    "unusable": "Видео непригодно",
}
SEVERITY = {1: "1 — лёгкое", 2: "2 — умеренное", 3: "3 — выраженное"}
SIDES = {"left": "Левая", "right": "Правая", "both": "Обе", "undetermined": "Не определить"}
TYPES = {
    "limp": "Хромота, щадит ногу",
    "trunk_lean": "Наклон или раскачка корпуса",
    "pelvis": "Перекос таза",
    "short_step": "Короткий шаг",
    "stiff_knee": "Колено мало сгибается",
    "foot": "Нарушен перекат или подъём стопы",
    "wide_base": "Широкая постановка ног",
    "unsteady": "Неустойчивость",
    "arm_swing": "Мало или неравно двигаются руки",
    "slow": "Замедленная ходьба",
    "other": "Другое (описать в комментарии)",
}
VIEWS = {"side": "Сбоку", "oblique": "Наискосок", "front_back": "Спереди или сзади", "mixed": "Меняется"}
FOOTWEAR = {"barefoot": "Босиком", "socks": "В носках", "shoes": "В обуви", "unclear": "Не видно"}
FIELDS = ("record_id", "rater", "gait", "severity", "side", "types", "view", "footwear", "comment", "saved_at")


def clean_rater(value):
    value = value.strip().casefold()
    if not re.fullmatch(r"[a-zа-яё0-9][a-zа-яё0-9_-]{0,29}", value):
        raise ValueError("Код: до 30 букв, цифр, дефисов или подчёркиваний, без пробелов.")
    if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)", value):
        raise ValueError("Этот код зарезервирован в Windows, выберите другой.")
    return value


def rating_order(record_ids, rater):
    """Stable shuffled order, so registry order cannot hint at the group."""
    return sorted(record_ids, key=lambda item: hashlib.sha256(f"{rater}:{item}".encode()).hexdigest())


def make_rating(record_id, rater, gait, *, severity=None, side=None, types=(), view=None, footwear=None,
                comment=""):
    comment = comment.strip()
    if gait not in GAIT:
        raise ValueError("Выберите оценку походки.")
    if gait == "visible_deviation":
        if severity not in SEVERITY:
            raise ValueError("Укажите выраженность отклонения.")
        if side not in SIDES:
            raise ValueError("Укажите сторону.")
        if not types or not set(types) <= set(TYPES):
            raise ValueError("Выберите хотя бы один вид отклонения.")
        if "other" in types and not comment:
            raise ValueError("Опишите «Другое» в комментарии.")
    else:
        severity, side, types = 0 if gait == "no_visible_deviation" else None, None, ()
    if gait == "unusable":
        if not comment:
            raise ValueError("Укажите в комментарии, почему видео непригодно.")
    elif view not in VIEWS or footwear not in FOOTWEAR:
        raise ValueError("Укажите ракурс и обувь.")
    return {"record_id": record_id, "rater": rater, "gait": gait, "severity": severity, "side": side,
            "types": list(types), "view": view, "footwear": footwear, "comment": comment,
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds")}


def save_rating(rating, root=RATINGS):
    folder = Path(root) / rating["rater"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rating['record_id']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rating, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_ratings(rater, root=RATINGS):
    rows = (json.loads(path.read_text(encoding="utf-8")) for path in sorted((Path(root) / rater).glob("*.json")))
    return {row["record_id"]: row for row in rows}


def ratings_csv(ratings):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    for _, row in sorted(ratings.items()):
        row = {**row, "types": "|".join(row["types"])}
        if row["comment"].startswith(("=", "+", "-", "@")):
            row["comment"] = "'" + row["comment"]  # Excel would treat it as a formula.
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def prepare_clip(record_id, source, root=CLIPS):
    """Browser-playable copy without audio or metadata; the original is only read."""
    import imageio_ffmpeg

    target = Path(root) / f"{record_id}.mp4"
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{record_id}.{uuid4().hex}.tmp.mp4")
    done = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error", "-threads", "2",
        "-i", str(source), "-map", "0:v:0", "-an", "-map_metadata", "-1",
        "-vf", "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-threads", "2",
        "-movflags", "+faststart", str(temporary),
    ], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode or not temporary.is_file() or not temporary.stat().st_size:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Не удалось подготовить видео {record_id}.")
    temporary.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description="Prepare browser-playable clips for blind rating.")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    records = json.loads(METADATA.read_text(encoding="utf-8"))["records"]
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(r["record_id"], pool.submit(prepare_clip, r["record_id"], VIDEO_ROOT / r["video"]))
                for r in records]
        for record_id, job in jobs:
            try:
                job.result()
            except (ValueError, OSError) as error:
                failed += 1
                print(record_id, type(error).__name__, flush=True)
    print(f"Ready: {len(records) - failed} of {len(records)}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()

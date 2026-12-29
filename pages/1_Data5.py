import json
from pathlib import Path

import streamlit as st

from gait.feature_view import show_features
from gait.measure_data5 import measure
from gait.player import show_video
from gait.video import VIDEO_FEATURES, parse_segments


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/data5_metadata.json"
VIDEO_ROOT = ROOT.parent / "data5"
SCAN_ROOT = ROOT / "results/data5_scan"
REVIEW_ROOT = ROOT / "data/data5_review"
ANNOTATIONS = ROOT / "data/data5_annotations.json"
PREVIEW_ROOT = ROOT / "results/data5_previews"
MEASUREMENTS = ROOT / "results/data5_measurements"
GAIT_LABELS = {
    None: "Не оценена",
    "no_visible_deviation": "Без заметного отклонения",
    "visible_deviation": "Видно отклонение",
    "uncertain": "Неясно",
}

st.title("Проверка записей data5")
if not METADATA.is_file():
    st.info("Реестр data5 отсутствует.")
    st.stop()

metadata = json.loads(METADATA.read_text(encoding="utf-8"))
records = metadata["records"]
diagnosis_dictionary = metadata.get("diagnosis_dictionary", {})
drafts = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))["records"] if ANNOTATIONS.is_file() else {}
reviewed_count = sum((REVIEW_ROOT / f"{row['record_id']}.json").is_file() for row in records)
st.caption(f"Черновая разметка: {len(drafts)} из {len(records)} · Сохранено проверок в интерфейсе: {reviewed_count}")
record = st.selectbox("Запись", records, format_func=lambda row: row["record_id"])
record_id = record["record_id"]
source = VIDEO_ROOT / record["video"]
scan_path = SCAN_ROOT / f"{record_id}.json"
review_path = REVIEW_ROOT / f"{record_id}.json"
preview_path = PREVIEW_ROOT / f"{record_id}.mp4"

if not source.is_file():
    st.error("Файл записи не найден в data5.")
    st.stop()

scan = json.loads(scan_path.read_text(encoding="utf-8")) if scan_path.is_file() else {}
review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}
draft = drafts.get(record_id, {})
duration = scan.get("duration_s")
if preview_path.is_file():
    show_video(preview_path, comparison=True)
    st.caption("Пауза и перемотка общие. X и Y — оси изображения. Жёлтым отмечены видимые точки пяток и стоп.")
else:
    show_video(source)
    st.caption("Для этой записи ещё нет готового видео со скелетом.")
if draft.get("note"):
    st.caption(draft["note"])

st.subheader("Данные из реестра")
sex, age, height, weight = st.columns(4)
sex.metric("Пол", {"M": "Муж.", "F": "Жен."}.get(record.get("sex"), "—"))
age.metric("Возраст, лет", record.get("age_years") if record.get("age_years") is not None else "—")
height.metric("Рост, см", record.get("height_cm") if record.get("height_cm") is not None else "—")
weight.metric("Масса, кг", record.get("weight_kg") if record.get("weight_kg") is not None else "—")
diagnoses = [
    f"{code} — {diagnosis_dictionary.get(code, 'нет расшифровки')}"
    for code in record.get("diagnosis_codes", [])
]
st.write("**Диагноз по таблице**", " · ".join(diagnoses) if diagnoses else "Не указан")

candidates = scan.get("segments", [])
suggested = [
    (row["start_s"], min(row["end_s"], duration) if duration else row["end_s"])
    for row in candidates
    if row["status"] == "ok" and (duration is None or row["start_s"] < duration)
]
confirmed = review.get("segments", draft.get("segments", suggested))
unusable = review.get("unusable", draft.get("unusable", False))
measurement_path = MEASUREMENTS / f"{record_id}.json"
measurement = json.loads(measurement_path.read_text(encoding="utf-8")) if measurement_path.is_file() else {}
current_measurement = (measurement.get("input_segments") == [list(pair) for pair in confirmed]
                       and set(VIDEO_FEATURES) <= set(measurement.get("features", VIDEO_FEATURES)))
if unusable or not confirmed:
    st.info("Признаки прямой ходьбы по полу для этой записи недоступны.")
elif current_measurement and measurement.get("status") == "ok":
    show_features(measurement)
else:
    st.info("Для этих интервалов пока нет готовых измерений.")
    if st.button("Рассчитать признаки записи"):
        with st.spinner("Рассчитываем признаки для выбранных проходов…"):
            _, status = measure(record_id, source, confirmed, ROOT / "models/pose_landmarker_full.task",
                                MEASUREMENTS)
        if status == "ok":
            st.rerun()
        else:
            st.error("Не удалось рассчитать признаки для этой записи.")

if candidates:
    with st.expander("Автоматически найденные проходы"):
        st.dataframe([
            {"Начало, с": row["start_s"], "Конец, с": row["end_s"],
             "Видимость ног, %": round(100 * row["pose_coverage"]),
             "Интервалов между шагами": row["step_intervals"]}
            for row in candidates
        ], hide_index=True)

intervals_text = "; ".join(f"{start:g}:{end:g}" for start, end in confirmed)
if st.button("Открыть запись в анализе", disabled=unusable):
    st.session_state["dataset_video"] = {
        "path": str(source),
        "record_id": record_id,
        "intervals": intervals_text,
        "age_years": record["age_years"],
        "sex": record["sex"],
        "height_cm": record["height_cm"],
        "weight_kg": record["weight_kg"],
        "diagnosis": ", ".join(record["diagnosis_codes"]),
    }
    st.switch_page(ROOT / "analysis_page.py")
with st.form(f"review-{record_id}"):
    reject = st.checkbox("Нет пригодных прямых проходов", value=unusable)
    intervals_text = st.text_input("Начало:конец каждого прохода, через точку с запятой",
                                   value=intervals_text, placeholder="1.2:5.4; 9.1:13.3")
    gait_label = st.selectbox("Оценка походки по видео", list(GAIT_LABELS),
                              index=list(GAIT_LABELS).index(review.get("gait_label")),
                              format_func=GAIT_LABELS.get)
    if st.form_submit_button("Сохранить проверку"):
        try:
            segments = [] if reject else parse_segments(
                [part.strip() for part in intervals_text.split(";") if part.strip()]
            )
            if duration and any(end > duration for _, end in segments):
                raise ValueError(f"Конец прохода выходит за длительность записи ({duration:g} с).")
            REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
            result = {"record_id": record_id, "segments": segments, "unusable": reject,
                      "gait_label": None if reject else gait_label}
            temporary = review_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(review_path)
            st.rerun()
        except ValueError as error:
            st.error(str(error))

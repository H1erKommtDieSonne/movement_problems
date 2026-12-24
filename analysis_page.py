import json
import tempfile
from pathlib import Path

import streamlit as st

from gait.data5_prediction import classify_report
from gait.feature_view import show_features
from gait.player import show_video
from gait.video import extract_video, parse_segments


ROOT = Path(__file__).resolve().parent


def auto_segments(source, model):
    from gait.dataset_audit import audit_video

    scan = audit_video({"video": source.name, "record_id": "upload"}, source.parent, model)
    duration = scan.get("duration_s", 0)
    segments = [(start, stop) for row in scan.get("segments", [])
                if row["status"] == "ok"
                for start, stop in [(row["start_s"] + 0.25, min(duration, row["end_s"]) - 0.25)]
                if stop - start >= 1.0]
    if not segments:
        raise ValueError("Не нашлось пригодных проходов. Укажите интервалы прямой ходьбы.")
    return segments


def patient_fields(defaults, source_key):
    with st.expander("Данные человека", expanded=bool(defaults)):
        first, second, third, fourth = st.columns(4)
        sexes = {"Не указан": None, "Жен.": "F", "Муж.": "M"}
        options = list(sexes)
        age = first.number_input("Возраст, лет", min_value=1, max_value=120,
                                 value=defaults.get("age_years"), key=f"age-{source_key}")
        sex = second.selectbox("Пол", options, index=list(sexes.values()).index(defaults.get("sex")),
                               key=f"sex-{source_key}")
        height = third.number_input("Рост, см", min_value=50, max_value=260,
                                    value=defaults.get("height_cm"), key=f"height-{source_key}")
        weight = fourth.number_input("Масса, кг", min_value=10.0, max_value=500.0, step=0.1,
                                     value=float(defaults["weight_kg"]) if "weight_kg" in defaults else None,
                                     key=f"weight-{source_key}")
        diagnosis = st.text_input("Диагноз или код (если известен)", value=defaults.get("diagnosis", ""),
                                  key=f"diagnosis-{source_key}")
    return {"record_id": defaults.get("record_id"), "age_years": age, "sex": sexes[sex],
            "height_cm": height, "weight_kg": weight, "diagnosis": diagnosis or None}


st.title("Анализ походки")
st.caption("Прототип измеряет походку по видео и сравнивает признаки с обучающей выборкой Data5.")

dataset = st.session_state.get("dataset_video")
if dataset:
    st.write(f"Запись из Data5 · **{dataset['record_id']}**")
    if st.button("Загрузить другое видео"):
        st.session_state.pop("dataset_video", None)
        st.session_state.pop("result", None)
        st.rerun()
    source_path = Path(dataset["path"])
    source_key = dataset["record_id"]
    upload = None
    if not source_path.is_file():
        st.error("Файл записи не найден.")
        st.stop()
else:
    upload = st.file_uploader("Видео походки", type=["mp4", "mov", "avi", "mkv"])
    if upload is None:
        st.stop()
    source_path = None
    source_key = upload.file_id

segments_text = st.text_input(
    "Интервалы прямой ходьбы, с",
    value=dataset.get("intervals", "") if dataset else "",
    placeholder="1.2:5.4; 9.1:13.3",
    key=f"segments-{source_key}",
    help="Введите начало и конец каждого прохода через двоеточие. Отделяйте проходы точкой с запятой.",
)
st.caption("Используйте проходы по полу. Оставьте поле пустым для автоматического поиска. При ручном выборе исключите остановки и развороты.")
patient = patient_fields(dataset or {}, source_key)
key = (source_key, segments_text)
if st.button("Рассчитать признаки", type="primary"):
    st.session_state.pop("result", None)
    try:
        with tempfile.TemporaryDirectory(prefix="movement-") as directory:
            preview_path = Path(directory) / "comparison.mp4"
            if upload is not None:
                source_path = Path(directory) / ("input" + Path(upload.name).suffix)
                source_path.write_bytes(upload.getbuffer())
            with st.spinner("Распознаём позу и готовим синхронное видео…"):
                model = ROOT / "models/pose_landmarker_full.task"
                segments = (parse_segments([s.strip() for s in segments_text.split(";") if s.strip()])
                            if segments_text.strip() else auto_segments(source_path, model))
                report = extract_video(source_path, model, segments, preview_path=preview_path)
            preview = preview_path.read_bytes()
            if not preview:
                raise ValueError("Не удалось создать видео со скелетом.")
            st.session_state["result"] = (key, report, preview)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"Не удалось обработать запись. {error}")

saved = st.session_state.get("result")
if not saved or saved[0] != key:
    show_video(str(source_path) if dataset else upload.getvalue())
    st.stop()

_, report, preview = saved
show_video(preview, comparison=True)
st.caption("Одна шкала времени для обеих частей. Скелет появляется на выбранных проходах, когда модель видит суставы.")
classification = classify_report(report, ROOT / "models/data5_classifier.joblib")
st.subheader("Оценка классификатора")
if classification["status"] == "ok":
    affected = classification["predicted_class"] == "affected"
    st.write("**Экспериментальный класс: патология**" if affected else "**Экспериментальный класс: референсная группа**")
    st.caption("Оценка по четырём признакам для проверки прототипа. По ней нельзя делать вывод о здоровье человека.")
    validation_file = ROOT / "results/data5_classifier_validation.json"
    if validation_file.is_file():
        validation = json.loads(validation_file.read_text(encoding="utf-8"))
        score = validation["logistic_regression"]["balanced_accuracy"]
        missed = validation["logistic_regression"]["confusion"]["fn"]
        st.caption(f"Сбалансированная точность в Data5: {score:.1%} "
                   f"({validation['participants']} участников). Пропущено участников с патологией: "
                   f"{missed} из {validation['class_counts']['affected']}.")
        benchmark = validation["majority_baseline"]["balanced_accuracy"]
        if score < benchmark + 0.05:
            st.warning("На проверке этот классификатор различал группы примерно на уровне простого базового прогноза.")
        excluded_ids = {row["record_id"] for row in validation["excluded"]}
        if dataset and dataset["record_id"] not in excluded_ids:
            st.caption("Эта запись участвовала в обучении финальной модели.")
elif classification["status"] == "insufficient_features":
    st.info("Недостаточно данных для оценки. Нужны четыре пригодных интервала между шагами и все четыре признака.")
else:
    st.info("Файл обученного классификатора ещё недоступен.")
show_features(report)
with st.expander("Качество выбранных проходов"):
    st.dataframe([
        {"Начало, с": row["start_s"], "Конец, с": row["end_s"],
         "Видимость ног, %": round(row["pose_coverage"] * 100),
         "Интервалов между шагами": row["step_intervals"], "Статус": row["status"]}
        for row in report["segments"]
    ], hide_index=True)
st.download_button(
    "Скачать отчёт JSON",
    json.dumps({**report, "patient": patient, "classification": classification},
               ensure_ascii=False, indent=2, allow_nan=False),
    "gait_report.json",
    "application/json",
)

import json
from collections import defaultdict
from pathlib import Path

import streamlit as st

from gait.classifier import read_csv
from gait.feature_view import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/data5_classifier_validation.json"
TRAINING_DATA = ROOT / "results/data5_training_features.csv"
LABELS = {0: "Референсная группа", 1: "Группа с патологией"}
EXCLUSION_REASONS = {
    "unmapped_diagnosis": "Код не входит в разметку классов",
    "no_overground_passes": "Нет размеченных проходов по полу",
    "insufficient_features": "Недостаточно признаков",
    "extraction_error": "Ошибка извлечения признаков",
}


def metrics(performance):
    columns = st.columns(4)
    for column, key, title in zip(columns,
                                  ("balanced_accuracy", "sensitivity", "specificity", "roc_auc"),
                                  ("Сбалансированная точность", "Чувствительность",
                                   "Специфичность", "ROC AUC")):
        column.metric(title, f"{performance[key]:.1%}")


st.title("Статистика классификатора")
if not REPORT.is_file() or not TRAINING_DATA.is_file():
    st.info("Отчёт и список записей обученной модели пока недоступны.")
    st.stop()

report = json.loads(REPORT.read_text(encoding="utf-8"))
records = [row for _, row in read_csv(TRAINING_DATA, ["record_id", "participant_id", "label"])]
videos_by_person = defaultdict(list)
for row in records:
    videos_by_person[row["participant_id"]].append(row["record_id"])

st.write(f"Логистическая регрессия · {len(records)} видео · {report['participants']} участников.")
st.caption("Признаки: " + ", ".join(FEATURE_NAMES[name].split(",")[0] for name in report["features"]) + ".")
st.markdown("#### Проверка по участникам")
performance = report["logistic_regression"]
metrics(performance)
cm = performance["confusion"]
st.dataframe([
    {"Фактическая группа": LABELS[0], "Предсказана референсная": cm["tn"], "Предсказана патология": cm["fp"]},
    {"Фактическая группа": LABELS[1], "Предсказана референсная": cm["fn"], "Предсказана патология": cm["tp"]},
], hide_index=True)
st.caption(f"Сбалансированная точность базового прогноза: {report['majority_baseline']['balanced_accuracy']:.1%}.")
st.write("Независимой тестовой выборки пока нет. При кросс-валидации каждый участник один раз "
         "попадает в проверку, а его видео исключаются из обучения в этом разбиении. "
         "Финальная модель обучена повторно на всех пригодных записях.")

folds = report.get("fold_details", [])
if folds:
    st.subheader("Состав обучения и проверки")
    selected = st.selectbox("Разбиение", folds, format_func=lambda fold: f"Разбиение {fold['fold']} из {len(folds)}")
    metrics(selected["performance"])
    left, right = st.columns([1, 2])
    train_people = selected["training_participants"]
    with left:
        st.markdown(f"**Обучение · {len(train_people)} участников**")
        st.dataframe([
            {"Участник": person, "Видео": ", ".join(videos_by_person[person])}
            for person in train_people
        ], hide_index=True)
    with right:
        predictions = selected["test_predictions"]
        st.markdown(f"**Проверка · {len(predictions)} участников**")
        st.dataframe([
            {"Участник": row["participant_id"], "Видео": ", ".join(videos_by_person[row["participant_id"]]),
             "Врачебная группа": LABELS[row["expected"]], "Прогноз": LABELS[row["predicted"]],
             "Итог": "Совпало" if row["expected"] == row["predicted"] else "Ошибка"}
            for row in predictions
        ], hide_index=True)

st.subheader("Видео финальной модели")
test_fold = {row["participant_id"]: fold["fold"] for fold in folds for row in fold["test_predictions"]}
st.dataframe([
    {"Видео": row["record_id"], "Участник": row["participant_id"],
     "Класс": LABELS[int(row["label"] == "affected")],
     "Номер разбиения, где видео было в проверке": test_fold.get(row["participant_id"])}
    for row in records
], hide_index=True)
if report["excluded"]:
    with st.expander(f"Исключённые видео · {len(report['excluded'])}"):
        st.dataframe([
            {"Видео": row["record_id"], "Причина": EXCLUSION_REASONS.get(row["reason"], row["reason"])}
            for row in report["excluded"]
        ], hide_index=True)

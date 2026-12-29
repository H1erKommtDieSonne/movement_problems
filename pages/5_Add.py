import datetime
import hashlib
import shutil
import uuid
from pathlib import Path

import streamlit as st

from gait.feature_view import show_features
from gait.intake import (FOOTWEAR, SIDES, SUPPORT, add_recording, analyze_recording, find_duplicate, paths, people,
                         quality_checks, read_json)
from gait.player import show_video

WHERE = paths()
ICONS = {"ok": "✅", "warning": "⚠️", "bad": "❌"}

st.title("Добавить запись")
if not WHERE["metadata"].is_file() or not WHERE["annotations"].is_file():
    st.info("Реестр Data5 отсутствует.")
    st.stop()


def discard():
    staged = st.session_state.pop("intake", None)
    if staged:
        shutil.rmtree(staged["folder"], ignore_errors=True)


def start_again():
    discard()
    st.session_state.pop("intake_saved", None)
    # A new key empties the uploader.
    st.session_state["intake_round"] = st.session_state.get("intake_round", 0) + 1


saved = st.session_state.get("intake_saved")
if saved:
    st.success(f"Запись {saved[0]} добавлена. Код участника: **{saved[1]}**.")
    st.write("Запишите код участника: он понадобится для следующих записей этого человека. "
             "Модель не переобучается автоматически.")
    st.button("Добавить ещё одну", type="primary", on_click=start_again)
    st.stop()

st.caption("Снимайте по домашнему регламенту: сбоку, 3 прохода туда и 3 обратно. "
           "До кнопки «Сохранить в базу» в базу ничего не попадает.")
st.subheader("1. Видео")
upload = st.file_uploader("Исходный файл с телефона", type=["mp4", "mov", "avi", "mkv"],
                          key=f"intake-file-{st.session_state.get('intake_round', 0)}")
if upload is None:
    discard()
    st.stop()
staged = st.session_state.get("intake")
if staged and staged["file_id"] != upload.file_id:
    discard()
    staged = None
if staged is None:
    if not st.button("Проверить видео", type="primary"):
        st.stop()
    duplicate = find_duplicate(hashlib.sha256(upload.getbuffer()).hexdigest())
    if duplicate:
        st.error(f"Это видео уже есть в базе: {duplicate}.")
        st.stop()
    folder = WHERE["incoming"] / uuid.uuid4().hex
    try:
        folder.mkdir(parents=True)
        source = folder / ("source" + Path(upload.name).suffix.lower())
        source.write_bytes(upload.getbuffer())
        with st.spinner("Ищем проходы и измеряем шаги. Это может занять несколько минут…"):
            analysis = analyze_recording(folder, source)
    except (ValueError, OSError, RuntimeError) as error:
        shutil.rmtree(folder, ignore_errors=True)
        st.error(f"Не удалось проверить видео. {error}")
        st.stop()
    staged = {"file_id": upload.file_id, "folder": folder, "source": source, "analysis": analysis,
              "checks": quality_checks(analysis["scan"], analysis["report"])}
    st.session_state["intake"] = staged
    st.rerun()  # Hide the check button.
if not staged["source"].is_file():
    discard()
    st.error("Временный файл пропал. Нажмите «Проверить видео» ещё раз.")
    st.stop()

analysis, checks = staged["analysis"], staged["checks"]

st.subheader("2. Качество съёмки")
levels = {row["level"] for row in checks}
if "bad" in levels:
    st.error("Лучше переснять. Сохранить можно, но часть признаков не посчитается.")
elif "warning" in levels:
    st.warning("Видео пригодно, но есть замечания.")
else:
    st.success("Видео подходит.")
st.table([{"": ICONS[row["level"]], "Что проверено": row["title"], "Результат": row["text"]} for row in checks])
if analysis["preview"]:
    with st.expander("Видео со скелетом и признаки"):
        show_video(str(analysis["preview"]), comparison=True)
        show_features(analysis["report"])

st.subheader("3. Человек")
metadata = read_json(WHERE["metadata"])
known = people(metadata["records"])
videos = {}
for row in metadata["records"]:
    videos.setdefault(row["candidate_participant_id"], []).append(row["record_id"])
who = st.radio("Участник", ["new", "known"], horizontal=True,
               format_func={"new": "Новый человек", "known": "Уже есть в базе"}.get)
participant_id = None
if who == "known":
    participant_id = st.selectbox("Код участника", sorted(known), index=None, placeholder="Выберите код",
                                  format_func=lambda code: f"{code} · {', '.join(videos[code])}")
    if participant_id is None:
        st.stop()
else:
    st.caption("Код присвоится автоматически. Фамилию нигде не указывайте.")
before = known.get(participant_id, {})
key = f"{staged['file_id']}-{participant_id}"
columns = st.columns(4)
sexes = {"F": "Жен.", "M": "Муж."}
sex = columns[0].selectbox("Пол", list(sexes), index=list(sexes).index(before["sex"]) if before else None,
                           format_func=sexes.get, placeholder="Выберите", key=f"sex-{key}")
age = columns[1].number_input("Возраст, лет", 1, 120, value=before.get("age_years"), key=f"age-{key}")
height = columns[2].number_input("Рост, см", 50, 260, value=before.get("height_cm"), key=f"height-{key}")
weight = columns[3].number_input("Вес, кг", 10.0, 500.0, step=0.5, key=f"weight-{key}",
                                 value=float(before["weight_kg"]) if before else None)

dictionary = metadata["diagnosis_dictionary"]
codes = st.multiselect("Диагноз", list(dictionary), format_func=lambda code: f"{code} — {dictionary[code]}",
                       default=[code for code in before.get("diagnosis_codes", []) if code in dictionary],
                       placeholder="Оставьте пустым, если неизвестен", key=f"codes-{key}")
if "1" in codes:
    st.caption("Здоровый: ходит без боли и опоры, за последний год не было травм и операций на ногах и спине, "
               "нет протезов суставов, неврологических болезней и головокружений.")
elif not codes:
    st.caption("Без диагноза запись сохранится, но в обучение не попадёт.")
affected_side = st.radio("Больная сторона", list(SIDES), horizontal=True, format_func=SIDES.get, key=f"side-{key}")

st.subheader("4. Условия съёмки")
old = st.checkbox("Старое видео: снято не по новому регламенту, часть данных может быть неизвестна", key=f"old-{key}")
if old:
    st.caption("Неизвестные поля оставьте пустыми, не угадывайте.")
columns = st.columns(3)
date = columns[0].date_input("Дата съёмки", value=None, max_value=datetime.date.today(), format="DD.MM.YYYY",
                             key=f"date-{key}")
footwear = columns[1].selectbox("Обувь", list(FOOTWEAR), index=None, format_func=FOOTWEAR.get,
                                placeholder="Выберите", key=f"footwear-{key}")
support = columns[2].selectbox("Опора", list(SUPPORT), index=None, format_func=SUPPORT.get,
                               placeholder="Выберите", key=f"support-{key}")
columns = st.columns(3)
pain = columns[0].number_input("Боль при ходьбе, 0–10", 0, 10, value=None, key=f"pain-{key}")
fatigue = columns[1].number_input("Усталость, 0–10", 0, 10, value=None, key=f"fatigue-{key}")
pain_place = columns[2].text_input("Где болит", max_chars=100, key=f"place-{key}")
retest = st.checkbox("Повторная съёмка в тот же день, телефон поставлен заново", disabled=who == "new",
                     key=f"retest-{key}")
note = st.text_area("Заметка: что изменилось, лечение, особенности", height=80, max_chars=1000, key=f"note-{key}")
consent = st.checkbox("Человек согласен на съёмку и использование видео", key=f"consent-{key}")

save, cancel, _ = st.columns([2, 2, 3])
cancel.button("Не сохранять, выбрать другое", on_click=start_again, width="stretch")
if save.button("Сохранить в базу", type="primary", disabled=not consent, width="stretch"):
    visit = {"old": old, "date": date.isoformat() if date else None, "footwear": footwear, "support": support, "affected_side": affected_side,
             "pain": pain, "pain_place": pain_place.strip(), "fatigue": fatigue, "retest": retest,
             "note": note.strip(), "consent": True}
    person = {"sex": sex, "age_years": age, "height_cm": height, "weight_kg": weight}
    try:
        result = add_recording(staged["source"], analysis, checks, person, visit, codes, participant_id)
    except ValueError as error:
        st.error(str(error))
    except OSError:
        st.error("Не удалось записать файлы. Запись не добавлена, проверьте свободное место на диске.")
    else:
        discard()
        st.session_state["intake_saved"] = result
        st.rerun()

import json

import streamlit as st

from gait.labeling import (FOOTWEAR, GAIT, METADATA, SEVERITY, SIDES, TYPES, VIDEO_ROOT, VIEWS, clean_rater,
                           load_ratings, make_rating, prepare_clip, rating_order, ratings_csv, save_rating)

st.title("Разметка походки")
st.caption("Оценивайте только то, что видно на видео. Диагноз, возраст и имя файла здесь скрыты.")
if not METADATA.is_file():
    st.info("Реестр Data5 отсутствует.")
    st.stop()

# A plain key survives switching pages; widget keys do not.
entered = st.text_input("Код эксперта", value=st.session_state.get("rater_code", ""), max_chars=30,
                        placeholder="например, vrach1",
                        help="У каждого эксперта свой код и свои оценки. Чужие оценки не показываются.")
if not entered.strip():
    st.info("Введите код, чтобы начать или продолжить разметку.")
    st.stop()
try:
    rater = clean_rater(entered)
except ValueError as error:
    st.error(str(error))
    st.stop()
st.session_state["rater_code"] = rater

sources = {row["record_id"]: VIDEO_ROOT / row["video"]
           for row in json.loads(METADATA.read_text(encoding="utf-8"))["records"]}
order = rating_order(sources, rater)
ratings = load_ratings(rater)
done = sum(record_id in ratings for record_id in order)
st.progress(done / len(order), text=f"Размечено {done} из {len(order)}")

position_key = f"position-{rater}"
if position_key not in st.session_state:
    st.session_state[position_key] = next((i for i, item in enumerate(order) if item not in ratings), 0)


def move(step):
    st.session_state[position_key] = (st.session_state[position_key] + step) % len(order)


def go_to_unrated():
    start = st.session_state[position_key]
    for step in range(1, len(order) + 1):
        index = (start + step) % len(order)
        if order[index] not in ratings:
            st.session_state[position_key] = index
            return


back, forward, unrated, _ = st.columns([1, 1, 2, 3])
back.button("← Назад", on_click=move, args=(-1,), width="stretch")
forward.button("Вперёд →", on_click=move, args=(1,), width="stretch")
unrated.button("Следующее без оценки", on_click=go_to_unrated, disabled=done == len(order), width="stretch")

record_id = order[st.session_state[position_key]]
saved = ratings.get(record_id, {})
video, form = st.columns([3, 2], gap="large")

with video:
    st.subheader(f"Видео {st.session_state[position_key] + 1} из {len(order)} · {record_id}")
    try:
        with st.spinner("Готовим видео…"):
            clip = prepare_clip(record_id, sources[record_id])
        st.html("<style>.st-key-rating-video video { max-height: 560px; object-fit: contain; }</style>")
        with st.container(key="rating-video"):
            st.video(str(clip), format="video/mp4", loop=True, muted=True)
        st.caption("Скорость воспроизведения меняется в меню плеера «⋮».")
    except (ValueError, OSError):
        st.error("Не удалось подготовить это видео. Проверьте, что исходный файл лежит в data5.")


def choice(widget, label, options, field, **kwargs):
    value = saved.get(field)
    return widget(label, list(options), index=list(options).index(value) if value in options else None,
                  format_func=options.get, key=f"{field}-{rater}-{record_id}", **kwargs)


with form:
    if saved:
        st.success("Оценка сохранена. Её можно изменить.")
    gait = choice(st.radio, "Походка", GAIT, "gait")
    severity = side = None
    types = []
    if gait == "visible_deviation":
        severity = choice(st.radio, "Выраженность", SEVERITY, "severity", horizontal=True)
        side = choice(st.radio, "Сторона самого человека", SIDES, "side", horizontal=True,
                      help="Левая или правая сторона человека, а не экрана.")
        types = st.multiselect("Что видно", list(TYPES), default=saved.get("types", []), format_func=TYPES.get,
                               placeholder="Выберите один или несколько", key=f"types-{rater}-{record_id}")
    view = footwear = None
    if gait and gait != "unusable":
        view = choice(st.radio, "Ракурс", VIEWS, "view", horizontal=True)
        footwear = choice(st.radio, "Обувь", FOOTWEAR, "footwear", horizontal=True)
    comment = st.text_area("Комментарий", value=saved.get("comment", ""), key=f"comment-{rater}-{record_id}",
                           height=80)
    if st.button("Сохранить и дальше", type="primary", disabled=gait is None, width="stretch"):
        try:
            save_rating(make_rating(record_id, rater, gait, severity=severity, side=side, types=types,
                                    view=view, footwear=footwear, comment=comment))
        except ValueError as error:
            st.error(str(error))
        except OSError:
            st.error("Не удалось записать оценку на диск. Она не сохранена.")
        else:
            ratings[record_id] = {}
            go_to_unrated()
            st.rerun()

if ratings:
    st.download_button("Скачать мои оценки, CSV", ratings_csv(ratings), f"gait_ratings_{rater}.csv", "text/csv")

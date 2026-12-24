import streamlit as st


FEATURE_NAMES = {
    "cadence_spm": "Каденс, шаг/мин",
    "median_step_time_s": "Медианное время шага, с",
    "step_time_asymmetry_pct": "Временная асимметрия, %",
    "left_knee_rom_deg": "Размах сгибания левого колена, °",
    "right_knee_rom_deg": "Размах сгибания правого колена, °",
}
SIDES = {"left": "Левая", "right": "Правая"}
JOINTS = {"hip": "Тазобедренный", "knee": "Коленный", "ankle": "Голеностопный"}
CONTACT_NAMES = {
    "heel_to_forefoot_s": "Пятка → передний отдел (только пятка), с",
    "forefoot_only_s": "Только передний отдел, с",
    "heel_contact_duration_s": "Контакт пятки, всего с",
    "forefoot_contact_duration_s": "Контакт переднего отдела, всего с",
}


def show_kinematics(data):
    if not data:
        return
    st.subheader("Пятка и передний отдел стопы")
    st.caption("Оценка видимого контакта. «Всего» включает фазу одновременного контакта пятки и переднего отдела.")
    st.dataframe([
        {"Сторона": SIDES[row["side"]], "Полных циклов": row["cycles"],
         **{label: row[key] for key, label in CONTACT_NAMES.items()}}
        for row in data["foot_contact"]
    ], hide_index=True)
    if any(row["cycles"] < 2 for row in data["foot_contact"]):
        st.caption("Пустые поля означают, что на этой стороне распознано меньше двух полных циклов. Для съёмки стоп предпочтителен боковой ракурс.")
    if data["foot_events"]:
        with st.expander("Время отдельных событий"):
            st.dataframe([
                {"Сторона": SIDES[row["side"]], "Контакт пятки, с": row["heel_contact_s"],
                 "Контакт переднего отдела, с": row["forefoot_contact_s"],
                 "Отрыв пятки, с": row["heel_off_s"], "Отрыв носка, с": row["toe_off_s"]}
                for row in data["foot_events"]
            ], hide_index=True)
    st.subheader("Углы суставов")
    st.caption("Модельные углы. Для бедра показано отклонение между корпусом и бедром без знака, для голеностопа — угол между голенью и стопой. P05 и P95 — 5-й и 95-й процентили.")
    st.dataframe([
        {"Сустав": JOINTS[row["joint"]], "Сторона": SIDES[row["side"]],
         "P05, °": row["p05_deg"], "P95, °": row["p95_deg"], "Размах, °": row["range_deg"]}
        for row in data["angles"]
    ], hide_index=True)


def show_features(report):
    st.subheader("Вычисленные признаки")
    if report["features"].get("cadence_spm") is None:
        st.warning("Недостаточно пригодных шагов. Выберите другие интервалы или переснимите видео.")
    st.table([
        {"Признак": FEATURE_NAMES[name], "Значение": "—" if value is None else str(round(value, 2))}
        for name, value in report["features"].items()
    ])
    show_kinematics(report.get("kinematics"))

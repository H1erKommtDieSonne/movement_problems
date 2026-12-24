import json
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / "data/data5_metadata.json"

st.title("Имена файлов Data5")
if not manifest.is_file():
    st.info("Реестр Data5 отсутствует.")
    st.stop()

records = json.loads(manifest.read_text(encoding="utf-8"))["records"]
query = st.text_input("Поиск по ID или имени файла").strip().casefold()
matches = [
    {"ID видео": record["record_id"], "Исходное имя файла": record["video"]}
    for record in records
    if query in record["record_id"].casefold() or query in record["video"].casefold()
]
st.caption(f"Найдено {len(matches)} из {len(records)}")
if matches:
    st.dataframe(matches, hide_index=True)

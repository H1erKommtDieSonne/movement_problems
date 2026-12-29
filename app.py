import streamlit as st

st.set_page_config(page_title="Movement — анализ походки", layout="wide")
analysis = st.Page("analysis_page.py", title="Анализ походки", default=True)
labeling = st.Page("pages/4_Labeling.py", title="Разметка походки", url_path="Labeling")
add = st.Page("pages/5_Add.py", title="Добавить запись", url_path="Add")
data5 = st.Page("pages/1_Data5.py", title="Data5", url_path="Data5")
files = st.Page("pages/2_Files.py", title="Имена файлов", url_path="Files")
model = st.Page("pages/3_Model.py", title="Статистика модели", url_path="Model")
page = st.navigation([analysis, add, labeling, data5, files, model])
links = st.columns(5)
links[0].page_link(add, label="Добавить запись")
links[1].page_link(labeling, label="Разметка походки")
links[2].page_link(data5, label="Data5", icon="📁")
links[3].page_link(files, label="Имена файлов")
links[4].page_link(model, label="Статистика модели")
if page is not analysis:
    st.page_link(analysis, label="На страницу анализа", icon="↩️")
page.run()

import streamlit as st

st.set_page_config(
    page_title="Machine Learning | Regresi, KNN & Naive Bayes",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation([
    st.Page("pages/1_Regresi_Linear.py", title="Regresi Linear", icon="🏠", default=True),
    st.Page("pages/2_Klasifikasi_KNN.py", title="Klasifikasi KNN", icon="🎯"),
    st.Page("pages/3_Klasifikasi_Naive_Bayes.py", title="Klasifikasi Naive Bayes", icon="📊"),
])

pg.run()

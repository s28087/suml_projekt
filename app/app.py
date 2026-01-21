import streamlit as st
import numpy as np
import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

bundle = load_model()

st.set_page_config(page_title="StressSense", page_icon="🌱", layout="centered")
st.title("🌱 StressSense")
st.subheader("Przewidywanie poziomu stresu na podstawie rutyny dnia")

if bundle is None:
    st.warning("⚠️ Model nie został wytrenowany.")
else:
    with st.form("input_form"):
        sleep = st.number_input("🛌 Sen (h/dzień)", 0.0, 24.0, 7.0, 0.1)
        work = st.number_input("💻 Praca (h/dzień)", 0.0, 24.0, 6.0, 0.1)
        screen = st.number_input("📱 Czas przed ekranem (h/dzień)", 0.0, 24.0, 5.0, 0.1)
        exercise = st.slider("🏃 Aktywność (0–3)", 0, 3, 1)
        happiness = st.slider("🙂 Samopoczucie (1–10)", 1, 10, 6)
        social = st.slider("🤝 Kontakty społeczne (1–10)", 1, 10, 6)

        submitted = st.form_submit_button("🔮 Przewiduj stres")

    if submitted:
        model = bundle["model"]
        arr = np.array([[sleep, work, screen, exercise, happiness, social]])
        pred = model.predict(arr)[0]

        st.success(f"### 🌟 Przewidywany stres: **{pred}**")

        if hasattr(model, "feature_importances_"):
            st.markdown("#### 🔍 Najważniejsze cechy")
            feats = ["sleep", "work", "screen", "exercise", "happiness", "social"]
            for f, imp in zip(feats, model.feature_importances_):
                st.write(f"**{f}** → {imp:.3f}")

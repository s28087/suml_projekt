import os
import pickle

import numpy as np
import streamlit as st


MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")

@st.cache_resource
def load_model():
    """
    wczytuje zapisany model uczenia maszynowego z pliku

    """
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as file:
            return pickle.load(file)
    return None

bundle = load_model()

st.set_page_config(page_title="StressSense", page_icon="🌱", layout="centered")
st.title("🌱 StressSense")
st.subheader("Przewidywanie poziomu stresu na podstawie rutyny dnia")

if bundle is None:
    st.warning("model nie został wytrenowany.")
else:
    with st.form("input_form"):
        sleep = st.number_input("Sen (h/dzień)", 0.0, 24.0, 7.0, 0.1)
        work = st.number_input("Praca (h/dzień)", 0.0, 24.0, 6.0, 0.1)
        exercise = st.slider("Aktywność (0–3)", 0, 3, 1)
        happiness = st.slider("Samopoczucie (1–10)", 1, 10, 6)
        social = st.slider("Kontakty społeczne (1–10)", 1, 10, 6)

        submitted = st.form_submit_button("Przewiduj stres")

    if submitted:
        with st.spinner("Analiza danych i predykcja poziomu stresu..."):
            model = bundle["model"]
            arr = np.array([[sleep, work, exercise, happiness, social]])
            pred = model.predict(arr)[0]

        st.success(f"### ⊹ ࣪ ˖ Przewidywany stres: **{pred}** ⋆˚࿔")

        if pred == "Low":
            st.balloons()

        stress_levels = {
            "Low": 0.25,
            "Moderate": 0.6,
            "High": 0.9
        }

        progress_value = stress_levels.get(pred, 0.0)

        st.markdown("#### Poziom stresu")
        st.progress(progress_value)

        if hasattr(model, "feature_importances_"):
            st.markdown("#### 🔍 Najważniejsze cechy")
            feats = ["sleep", "work", "exercise", "happiness", "social"]
            for feature, importance in zip(feats, model.feature_importances_):
                st.write(f"**{feature}** → {importance:.3f}")


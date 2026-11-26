"""Web demo.  Run from the project root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from PIL import Image

from src.data import load_class_names
from src.predict import load_model, predict_image, pretty

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.write("Upload a photo of a single leaf and the CNN will predict its health status.")


@st.cache_resource
def get_model():
    return load_model(), load_class_names()


try:
    model, class_names = get_model()
except Exception as e:
    st.error(f"Model not found. Train it first with `python -m src.train`.\n\n{e}")
    st.stop()

uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    results = predict_image(model, image, class_names, top_k=3)

    best_name, best_p = results[0]
    if "healthy" in best_name.lower():
        st.success(f"{pretty(best_name)}  ({best_p * 100:.1f}%)")
    else:
        st.warning(f"{pretty(best_name)}  ({best_p * 100:.1f}%)")

    st.subheader("Top 3 predictions")
    for name, p in results:
        st.write(f"{pretty(name)} - {p * 100:.1f}%")
        st.progress(min(max(p, 0.0), 1.0))

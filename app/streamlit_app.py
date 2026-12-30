"""Streamlit demo.  Launch from the project root:

    streamlit run app/streamlit_app.py

Requires a trained model in artifacts/deployment/ (created by section 12.1 of the notebook).
Set DOG120_MODEL_DIR to use another folder.  The app only calls src.inference - no model logic lives here.
"""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

st.set_page_config(page_title="Dog breed classifier", page_icon="🐕")
st.title("Dog breed classifier (120 breeds)")
st.caption("DataMites capstone PRAICP-1007-120. Educational demo - predictions can be wrong.")

MODEL_DIR = Path(os.environ.get("DOG120_MODEL_DIR", ROOT / "artifacts" / "deployment"))


@st.cache_resource(show_spinner="Loading model...")
def load_predictor(path: str):
    from src.inference import DogBreedPredictor
    return DogBreedPredictor(path)


try:
    predictor = load_predictor(str(MODEL_DIR))
except FileNotFoundError as exc:
    st.error(f"No trained model found. {exc}\n\nRun the notebook (section 12.1) first, "
             "or set DOG120_MODEL_DIR to a folder with model.keras, class_mapping.json and model_metadata.json.")
    st.stop()
except Exception as exc:  # corrupt model file, version mismatch...
    st.error(f"The model could not be loaded: {type(exc).__name__}: {exc}")
    st.stop()

k = st.sidebar.slider("Top-k breeds", 1, min(10, predictor.num_classes), 5)
st.sidebar.info(f"Model: {predictor.metadata.get('model_name')}  \nInput size: {predictor.img_size}px")
if predictor.metadata.get("smoke_test_profile"):
    st.sidebar.warning("This model comes from a SMOKE TEST on synthetic data - it is not a real classifier.")

upload = st.file_uploader("Upload a dog photo", type=["jpg", "jpeg", "png", "bmp", "gif"])
if upload is not None:
    result = predictor.predict(upload.getvalue(), k=k)
    if result["status"] != "ok":
        st.error(result["error"])
    else:
        st.image(upload, caption=f"{result['image_size'][0]}x{result['image_size'][1]} px", width=320)
        top = result["top_k"][0]
        st.subheader(f"{top['display_name']} - {top['probability']:.1%}")
        st.table({"Breed": [t["display_name"] for t in result["top_k"]],
                  "Probability": [f"{t['probability']:.1%}" for t in result["top_k"]]})
        for w in result["warnings"]:
            (st.warning if not w.startswith("Softmax") else st.info)(w)
        st.caption("Confidence is a heuristic, not a guarantee. Only the trained breeds can be predicted.")

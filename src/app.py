"""Streamlit app for pneumonia detection from uploaded chest X-ray images.

Run from the project root:

    streamlit run src/app.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Allow running with `streamlit run src/app.py` from project root.
try:
    from .config import MODEL_DIR, MODEL_FILENAME
    from .predict import load_model_bundle, predict_image_array
except ImportError:  # pragma: no cover - Streamlit direct execution fallback
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    from src.config import MODEL_DIR, MODEL_FILENAME
    from src.predict import load_model_bundle, predict_image_array


st.set_page_config(page_title="Pneumonia Detection", page_icon="🫁", layout="centered")


@st.cache_resource
def cached_model(model_path: str):
    """Cache the trained model bundle for Streamlit inference."""
    return load_model_bundle(Path(model_path))


def pil_to_bgr_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to OpenCV BGR array for consistency with training."""
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


st.title("Pneumonia Detection Using Chest X-ray")
st.write(
    "Upload a chest X-ray image and the trained KNN pipeline will classify it as "
    "**NORMAL** or **PNEUMONIA**."
)
st.info(
    "This application is for educational ML demonstration only and must not be used "
    "as a medical diagnosis tool."
)

model_path = MODEL_DIR / MODEL_FILENAME

with st.sidebar:
    st.header("Model")
    st.write(f"Expected model file: `{model_path}`")
    st.write("Train first with:")
    st.code("python -m src.train --data-dir data/raw/chest_xray", language="bash")

uploaded_file = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if not model_path.exists():
        st.error("Trained model not found. Please run the training pipeline first.")
    else:
        try:
            bundle = cached_model(str(model_path))
            result = predict_image_array(pil_to_bgr_array(image), bundle)
            predicted_class = result["predicted_class"]

            st.subheader("Prediction")
            if predicted_class == "PNEUMONIA":
                st.error(f"Predicted class: {predicted_class}")
            else:
                st.success(f"Predicted class: {predicted_class}")

            if "probabilities" in result:
                st.subheader("Class probabilities")
                st.bar_chart(result["probabilities"])
        except Exception as exc:  # noqa: BLE001 - Streamlit should show user-friendly errors.
            st.exception(exc)
else:
    st.warning("Please upload an image to start prediction.")

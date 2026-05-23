"""Prediction utilities and command-line inference for a saved pneumonia model."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import joblib
import numpy as np

from .config import MODEL_DIR, MODEL_FILENAME
from .data_loader import get_class_name, read_and_resize_image


def load_model_bundle(model_path: Path | None = None) -> Dict:
    """Load the saved model/scaler/PCA bundle."""
    if model_path is None:
        model_path = MODEL_DIR / MODEL_FILENAME
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train the pipeline first with `python -m src.train`."
        )
    return joblib.load(model_path)


def preprocess_image_array(image: np.ndarray, model_bundle: Dict) -> np.ndarray:
    """Resize, flatten, scale, and PCA-transform one image array."""
    image_size: Tuple[int, int] = tuple(model_bundle.get("image_size", (64, 64)))
    resized = cv2.resize(image, image_size)
    flattened = resized.reshape(1, -1)
    scaled = model_bundle["scaler"].transform(flattened)
    return model_bundle["pca"].transform(scaled)


def predict_image_array(image: np.ndarray, model_bundle: Dict) -> Dict:
    """Predict NORMAL/PNEUMONIA for one image array."""
    features = preprocess_image_array(image, model_bundle)
    model = model_bundle["model"]
    predicted_label = int(model.predict(features)[0])
    result = {
        "predicted_label": predicted_label,
        "predicted_class": get_class_name(predicted_label),
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        result["probabilities"] = {
            get_class_name(class_id): float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        }

    return result


def predict_image_file(image_path: Path, model_bundle: Dict) -> Dict:
    """Read an image file and predict its class."""
    image = read_and_resize_image(Path(image_path), tuple(model_bundle.get("image_size", (64, 64))))
    return predict_image_array(image, model_bundle)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Predict pneumonia class for one chest X-ray image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to an X-ray image file.")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / MODEL_FILENAME, help="Path to saved joblib model bundle.")
    return parser.parse_args()


def main() -> None:
    """Run CLI prediction."""
    args = parse_args()
    bundle = load_model_bundle(args.model)
    result = predict_image_file(args.image, bundle)
    print(f"Prediction: {result['predicted_class']} ({result['predicted_label']})")
    if "probabilities" in result:
        print("Probabilities:")
        for class_name, probability in result["probabilities"].items():
            print(f"  {class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()

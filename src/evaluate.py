"""Evaluation and visualization utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

from .config import CLASS_MAP
from .data_loader import get_class_name


LABEL_NAMES = ["Normal", "Pneumonia"]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Return standard classification metrics."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal (0)", "Pneumonia (1)"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_json(data: Dict, output_path: Path) -> None:
    """Save a dictionary as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_text_report(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    """Save a text classification report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal (0)", "Pneumonia (1)"],
        zero_division=0,
    )
    output_path.write_text(report, encoding="utf-8")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, output_path: Path) -> None:
    """Save a confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 7))
    sns.heatmap(
        cm,
        linecolor="black",
        linewidth=1,
        annot=True,
        fmt="d",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        cmap="Blues",
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_class_distribution(y: np.ndarray, title: str, output_path: Path) -> None:
    """Save label distribution plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [get_class_name(label) for label in y]
    plt.figure(figsize=(7, 5))
    sns.countplot(x=labels)
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_random_samples(X: np.ndarray, y: np.ndarray, output_path: Path, n_samples: int = 16, random_state: int = 15) -> None:
    """Save a grid of random image samples."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    sample_count = min(n_samples, len(X))
    indices = rng.choice(len(X), sample_count, replace=False)

    cols = min(8, sample_count)
    rows = int(np.ceil(sample_count / cols))
    plt.figure(figsize=(cols * 2.2, rows * 2.4))
    for plot_idx, image_idx in enumerate(indices, start=1):
        plt.subplot(rows, cols, plot_idx)
        # Convert OpenCV BGR to RGB for correct display.
        image = X[image_idx][..., ::-1]
        plt.imshow(image)
        plt.axis("off")
        plt.title(get_class_name(y[image_idx]))
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_pixel_histogram(image: np.ndarray, output_path: Path) -> None:
    """Save RGB/BGR pixel intensity histograms for a selected image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image[..., ::-1])
    plt.axis("off")
    plt.title("Sample X-ray")

    ax = plt.subplot(1, 2, 2)
    ax.set_ylabel("Count")
    ax.set_xlabel("Pixel Intensity")
    n_bins = 30
    plt.hist(image[:, :, 0].flatten(), bins=n_bins, lw=0, alpha=0.5, label="B channel")
    plt.hist(image[:, :, 1].flatten(), bins=n_bins, lw=0, alpha=0.5, label="G channel")
    plt.hist(image[:, :, 2].flatten(), bins=n_bins, lw=0, alpha=0.5, label="R channel")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_k_errors(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, output_path: Path) -> None:
    """Save train/test error curves for KNN k values from 1 to 14."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    train_errors = []
    test_errors = []
    max_k = min(14, len(X_train))
    k_values = range(1, max_k + 1)

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_errors.append(float(np.mean(y_train != train_pred)))
        test_errors.append(float(np.mean(y_test != test_pred)))

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), train_errors, label="train")
    plt.plot(list(k_values), test_errors, label="test")
    plt.xlabel("k Value")
    plt.ylabel("Error")
    plt.title("KNN k-value error comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def summarize_model_scores(score_rows: Iterable[Dict], output_path: Path) -> pd.DataFrame:
    """Save a model comparison table as CSV and return it as a DataFrame."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(score_rows)
    df.to_csv(output_path, index=False)
    return df

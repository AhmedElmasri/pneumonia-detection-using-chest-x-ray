"""Train the pneumonia detection pipeline from raw chest X-ray image folders.

Run from the project root:

    python -m src.train --data-dir data/raw/chest_xray
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV

from .config import (
    FINAL_K_NEIGHBORS,
    FIGURES_DIR,
    IMAGE_SIZE,
    MODEL_DIR,
    MODEL_FILENAME,
    OUTPUT_DIR,
    PCA_VARIANCE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLING_RANDOM_STATE,
)
from .data_loader import load_dataset
from .evaluate import (
    evaluate_predictions,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_k_errors,
    plot_pixel_histogram,
    plot_random_samples,
    save_json,
    save_text_report,
    summarize_model_scores,
)
from .model_factory import build_classifiers, build_final_model, build_smote_tomek_sampler, get_svm_param_grid
from .preprocessing import fit_preprocessors, flatten_images, shuffle_dataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train pneumonia detection ML pipeline.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR, help="Folder containing train/ and test/ image folders.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR, help="Folder for cached NumPy arrays.")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Folder for saved model artifacts.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Folder for reports and figures.")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE[0], help="Image width/height used for resizing.")
    parser.add_argument("--pca-variance", type=float, default=PCA_VARIANCE, help="PCA explained-variance target.")
    parser.add_argument("--n-neighbors", type=int, default=FINAL_K_NEIGHBORS, help="Final KNN k value.")
    parser.add_argument("--no-cache", action="store_true", help="Disable loading/saving processed .npy arrays.")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figure generation.")
    parser.add_argument("--compare-models", action="store_true", help="Run the notebook-style model comparison on processed data.")
    parser.add_argument("--optimize-svm", action="store_true", help="Run the expensive SVM grid search from the notebook.")
    return parser.parse_args()


def compare_models(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> List[Dict]:
    """Train and evaluate the baseline classifiers used in the notebook."""
    rows = []
    for model_name, model in build_classifiers().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions)
        rows.append({"model": model_name, "accuracy": metrics["accuracy"]})
    return rows


def main() -> None:
    """Run the complete training workflow."""
    args = parse_args()
    image_size = (args.image_size, args.image_size)
    figures_dir = args.output_dir / "figures"
    reports_dir = args.output_dir / "reports"
    predictions_dir = args.output_dir / "predictions"

    for directory in [args.model_dir, figures_dir, reports_dir, predictions_dir, args.processed_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    X_train_img, y_train, X_test_img, y_test = load_dataset(
        data_dir=args.data_dir,
        image_size=image_size,
        cache_dir=args.processed_dir,
        use_cache=not args.no_cache,
    )

    print(f"Train images: {X_train_img.shape}, Train labels: {y_train.shape}")
    print(f"Test images:  {X_test_img.shape}, Test labels:  {y_test.shape}")

    if not args.skip_eda:
        print("Saving EDA figures...")
        plot_random_samples(X_train_img, y_train, figures_dir / "train_random_samples.png")
        plot_class_distribution(y_train, "Training class distribution", figures_dir / "train_class_distribution.png")
        plot_class_distribution(y_test, "Test class distribution", figures_dir / "test_class_distribution.png")
        plot_pixel_histogram(X_train_img[0], figures_dir / "sample_pixel_histogram.png")

    print("Flattening and shuffling data...")
    X_train_flat = flatten_images(X_train_img)
    X_test_flat = flatten_images(X_test_img)
    X_train_flat, y_train = shuffle_dataset(X_train_flat, y_train)
    X_test_flat, y_test = shuffle_dataset(X_test_flat, y_test)

    print("Fitting scaler and PCA...")
    X_train_pca, X_test_pca, scaler, pca = fit_preprocessors(
        X_train_flat,
        X_test_flat,
        pca_variance=args.pca_variance,
    )
    print(f"Number of PCA components: {pca.n_components_}")

    if args.compare_models:
        print("Running baseline model comparison on scaled PCA features...")
        comparison_rows = compare_models(X_train_pca, y_train, X_test_pca, y_test)
        summarize_model_scores(comparison_rows, reports_dir / "model_comparison_pca.csv")

    print("Applying SMOTE-Tomek balancing...")
    sampler = build_smote_tomek_sampler(random_state=SAMPLING_RANDOM_STATE)
    X_resampled, y_resampled = sampler.fit_resample(X_train_pca, y_train)
    print(f"Resampled training shape: {X_resampled.shape}, {y_resampled.shape}")

    if args.compare_models:
        print("Running model comparison after SMOTE-Tomek...")
        smote_tomek_rows = compare_models(X_resampled, y_resampled, X_test_pca, y_test)
        summarize_model_scores(smote_tomek_rows, reports_dir / "model_comparison_smote_tomek.csv")

    print(f"Training final KNN model with k={args.n_neighbors}...")
    model = build_final_model(n_neighbors=args.n_neighbors)
    model.fit(X_resampled, y_resampled)

    print("Evaluating final model...")
    y_pred = model.predict(X_test_pca)
    metrics = evaluate_predictions(y_test, y_pred)
    save_json(metrics, reports_dir / "metrics.json")
    save_text_report(y_test, y_pred, reports_dir / "classification_report.txt")
    plot_confusion_matrix(y_test, y_pred, "KNN Confusion Matrix After Optimization", figures_dir / "confusion_matrix.png")
    plot_k_errors(X_resampled, y_resampled, X_test_pca, y_test, figures_dir / "knn_k_error_curve.png")

    svm_results = None
    if args.optimize_svm:
        print("Running SVM grid search. This can take a long time on CPU...")
        svm_grid = GridSearchCV(
            estimator=build_classifiers()["SVM"],
            param_grid=get_svm_param_grid(),
            cv=3,
            verbose=True,
            n_jobs=-1,
            refit=True,
        )
        svm_grid.fit(X_resampled, y_resampled)
        svm_results = {
            "best_params": svm_grid.best_params_,
            "test_accuracy": float(svm_grid.best_estimator_.score(X_test_pca, y_test)),
        }
        save_json(svm_results, reports_dir / "svm_grid_search_results.json")

    model_bundle = {
        "model": model,
        "scaler": scaler,
        "pca": pca,
        "image_size": image_size,
        "class_map": {"NORMAL": 0, "PNEUMONIA": 1},
        "pca_components": int(pca.n_components_),
        "metrics": metrics,
        "svm_results": svm_results,
    }

    model_path = args.model_dir / MODEL_FILENAME
    joblib.dump(model_bundle, model_path)
    print(f"Saved model pipeline to: {model_path}")
    print(f"Saved reports to: {reports_dir}")
    print(f"Saved figures to: {figures_dir}")


if __name__ == "__main__":
    main()

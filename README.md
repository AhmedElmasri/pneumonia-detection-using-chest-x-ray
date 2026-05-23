# Pneumonia Detection Using Chest X-ray

This repository is a production-style conversion of the original Jupyter Notebook project: `Pneumonia_Detection_using_Chest_X_ray.ipynb`.

The notebook workflow was cleaned and modularized into Python scripts while keeping the main machine learning logic intact:

1. Load chest X-ray images from `NORMAL` and `PNEUMONIA` folders.
2. Resize each image to `64 x 64` pixels.
3. Flatten each image into numeric features.
4. Shuffle train and test sets.
5. Scale pixel features using `StandardScaler`.
6. Reduce dimensionality using `PCA(n_components=0.95)`.
7. Balance training data using `SMOTE-Tomek`.
8. Train the final optimized `KNeighborsClassifier(n_neighbors=9)` model.
9. Evaluate the model using accuracy, classification report, and confusion matrix.
10. Save a trained model bundle for command-line and Streamlit inference.

> Note: The original notebook fitted the scaler on the test data separately. This project fits the scaler only on the training data and transforms the test/inference data using the fitted scaler. This is a necessary production correction to prevent data leakage and keep inference consistent.

---

## Dataset description

Dataset used in the original notebook:

**Chest X-Ray Images (Pneumonia)** from Kaggle.

Expected local folder structure:

```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The original notebook reported:

- Training images: `5216`
- Test images: `624`
- Image size after resizing: `64 x 64 x 3`
- Flattened feature size: `12288`
- PCA components in the notebook run: `546`
- Final selected model: `KNN`, `k = 9`
- Final notebook accuracy: approximately `0.8446`

The actual results may differ slightly depending on library versions and random states.

---

## Project structure

```text
pneumonia_detection_pipeline/
├── data/
│   ├── raw/
│   │   ├── README.md
│   │   └── chest_xray/              # add dataset here
│   └── processed/                   # cached .npy arrays are created here
├── models/                          # trained model bundle is saved here
├── notebooks/
│   └── Pneumonia_Detection_using_Chest_X_ray.ipynb
├── outputs/
│   ├── figures/                     # EDA plots and confusion matrix
│   ├── predictions/                 # optional prediction outputs
│   └── reports/                     # metrics and reports
├── src/
│   ├── __init__.py
│   ├── app.py                       # Streamlit application
│   ├── config.py                    # paths and constants
│   ├── data_loader.py               # image loading and caching
│   ├── evaluate.py                  # metrics and plots
│   ├── model_factory.py             # model/sampler builders
│   ├── predict.py                   # inference utilities and CLI
│   ├── preprocessing.py             # flattening, scaling, PCA
│   └── train.py                     # full training pipeline
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation steps

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to prepare the data

Download and extract the chest X-ray dataset, then place it like this:

```text
data/raw/chest_xray/train/NORMAL/
data/raw/chest_xray/train/PNEUMONIA/
data/raw/chest_xray/test/NORMAL/
data/raw/chest_xray/test/PNEUMONIA/
```

The pipeline automatically converts the raw images into cached `.npy` arrays in `data/processed/` on the first run.

---

## How to run the training pipeline

From the project root:

```bash
python -m src.train --data-dir data/raw/chest_xray
```

Useful options:

```bash
# Disable .npy cache usage
python -m src.train --data-dir data/raw/chest_xray --no-cache

# Run the notebook-style model comparison tables
python -m src.train --data-dir data/raw/chest_xray --compare-models

# Run the expensive SVM grid search from the notebook
python -m src.train --data-dir data/raw/chest_xray --optimize-svm

# Skip EDA figures
python -m src.train --data-dir data/raw/chest_xray --skip-eda
```

---

## How to run prediction from command line

After training, run inference on one image:

```bash
python -m src.predict --image path/to/xray_image.jpeg
```

Expected output example:

```text
Prediction: PNEUMONIA (1)
Probabilities:
  NORMAL: 0.2222
  PNEUMONIA: 0.7778
```

---

## How to run the Streamlit app

After training the model:

```bash
streamlit run src/app.py
```

Then upload a `.jpg`, `.jpeg`, or `.png` chest X-ray image in the browser.

---

## Expected outputs

After running the training pipeline, the project creates:

```text
models/pneumonia_knn_pipeline.joblib
outputs/reports/metrics.json
outputs/reports/classification_report.txt
outputs/figures/confusion_matrix.png
outputs/figures/knn_k_error_curve.png
outputs/figures/train_random_samples.png
outputs/figures/train_class_distribution.png
outputs/figures/test_class_distribution.png
outputs/figures/sample_pixel_histogram.png
```

If `--compare-models` is used, additional CSV comparison files are created:

```text
outputs/reports/model_comparison_pca.csv
outputs/reports/model_comparison_smote_tomek.csv
```

If `--optimize-svm` is used, this file is also created:

```text
outputs/reports/svm_grid_search_results.json
```

---

## Model notes

This is a classical machine learning pipeline. It does not use a CNN. The selected model follows the notebook conclusion:

- Preprocessing: `StandardScaler` + `PCA(0.95)`
- Balancing: `SMOTE-Tomek`
- Final classifier: `KNeighborsClassifier(n_neighbors=9)`

The Streamlit app loads the saved scaler, PCA object, and KNN model from `models/pneumonia_knn_pipeline.joblib` to ensure inference uses the same transformations as training.

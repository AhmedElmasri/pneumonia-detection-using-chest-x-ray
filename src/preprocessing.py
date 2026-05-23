"""Preprocessing functions matching the original notebook workflow."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle as sklearn_shuffle

from .config import PCA_VARIANCE, RANDOM_STATE


def flatten_images(X: np.ndarray) -> np.ndarray:
    """Flatten image arrays from (n, h, w, c) to (n, h*w*c)."""
    if X.ndim != 4:
        raise ValueError(f"Expected image array with 4 dimensions, got shape {X.shape}.")
    return X.reshape((X.shape[0], -1))


def shuffle_dataset(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray]:
    """Shuffle features and labels using the notebook random state."""
    return sklearn_shuffle(X, y, random_state=random_state)


def fit_preprocessors(
    X_train_flat: np.ndarray,
    X_test_flat: np.ndarray,
    pca_variance: float = PCA_VARIANCE,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, PCA]:
    """Fit StandardScaler and PCA on train data, then transform train and test data.

    The notebook scaled the test data with ``fit_transform``. In this production
    version, the scaler is fitted only on the training data to avoid data leakage
    and to make inference consistent.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_test_scaled = scaler.transform(X_test_flat)

    pca = PCA(n_components=pca_variance)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    return X_train_pca, X_test_pca, scaler, pca


def transform_images(X: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    """Apply the fitted scaler and PCA to raw image arrays."""
    X_flat = flatten_images(X)
    X_scaled = scaler.transform(X_flat)
    return pca.transform(X_scaled)

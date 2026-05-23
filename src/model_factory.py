"""Model and sampler factory functions."""
from __future__ import annotations

from imblearn.combine import SMOTETomek
from imblearn.under_sampling import TomekLinks
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import FINAL_K_NEIGHBORS, SAMPLING_RANDOM_STATE


def build_classifiers() -> dict:
    """Create the baseline classifiers used in the notebook."""
    return {
        "KNN": KNeighborsClassifier(n_neighbors=10),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=SAMPLING_RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=SAMPLING_RANDOM_STATE),
        "SVM": SVC(),
    }


def build_final_model(n_neighbors: int = FINAL_K_NEIGHBORS) -> KNeighborsClassifier:
    """Create the final optimized KNN model selected in the notebook."""
    return KNeighborsClassifier(n_neighbors=n_neighbors)


def build_smote_tomek_sampler(random_state: int = SAMPLING_RANDOM_STATE) -> SMOTETomek:
    """Create the SMOTE-Tomek sampler used before final model training."""
    return SMOTETomek(
        tomek=TomekLinks(sampling_strategy="majority"),
        random_state=random_state,
    )


def get_svm_param_grid() -> dict:
    """Return the SVM grid search space from the notebook."""
    return {
        "C": [0.1, 1, 100, 1000],
        "kernel": ["rbf", "poly", "sigmoid", "linear"],
        "degree": [1, 2, 3, 4, 5, 6],
        "gamma": [1, 0.1, 0.01, 0.001, 0.0001],
    }

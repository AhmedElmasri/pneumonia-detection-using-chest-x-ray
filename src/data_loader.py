"""Data loading utilities for chest X-ray image folders and cached NumPy arrays."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import cv2
import numpy as np

from .config import CLASS_MAP, IMAGE_SIZE, PROCESSED_DATA_DIR

SUPPORTED_IMAGE_EXTENSIONS = ("*.jpeg", "*.jpg", "*.png")


def get_class_name(label: int) -> str:
    """Return class name for a numeric label."""
    for class_name, class_id in CLASS_MAP.items():
        if int(label) == class_id:
            return class_name
    return "UNKNOWN"


def ensure_directory(path: Path) -> Path:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_split_directory(data_dir: Path, split: str) -> Path:
    """Resolve train/test directory from common Kaggle folder layouts.

    Supported examples:
    - data/raw/chest_xray/train
    - data/raw/chest_xray/chest_xray/train
    - data/raw/train
    """
    data_dir = Path(data_dir)
    candidates = [
        data_dir / split,
        data_dir / "chest_xray" / split,
        data_dir / "ChestXRay2017" / "chest_xray" / split,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"Could not find '{split}' directory under {data_dir}. Expected folders like "
        f"{data_dir / split} with NORMAL and PNEUMONIA subfolders."
    )


def list_image_files(split_dir: Path, class_name: str) -> Iterable[Path]:
    """Yield all image paths for a class folder."""
    class_dir = split_dir / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Missing class folder: {class_dir}")

    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        yield from sorted(class_dir.glob(extension))


def read_and_resize_image(image_path: Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Read one image using OpenCV and resize it to the model input size.

    OpenCV reads images as BGR arrays. The original notebook used OpenCV directly,
    so this pipeline keeps the same image representation for model consistency.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")
    return cv2.resize(image, image_size)


def load_split_from_folders(data_dir: Path, split: str, image_size: Tuple[int, int] = IMAGE_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Load one split from image folders into X and y arrays."""
    split_dir = resolve_split_directory(data_dir, split)
    images = []
    labels = []

    for class_name, class_id in CLASS_MAP.items():
        for image_path in list_image_files(split_dir, class_name):
            images.append(read_and_resize_image(image_path, image_size))
            labels.append(class_id)

    if not images:
        raise ValueError(f"No images found in {split_dir}. Check dataset structure and file extensions.")

    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int64)


def cache_paths(cache_dir: Path, split: str) -> Dict[str, Path]:
    """Return cache file paths for one split."""
    return {
        "X": cache_dir / f"X_{split}.npy",
        "y": cache_dir / f"y_{split}.npy",
    }


def save_split_cache(X: np.ndarray, y: np.ndarray, cache_dir: Path, split: str) -> None:
    """Save X and y arrays as .npy files."""
    ensure_directory(cache_dir)
    paths = cache_paths(cache_dir, split)
    np.save(paths["X"], X)
    np.save(paths["y"], y)


def load_split_cache(cache_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load X and y arrays from .npy cache."""
    paths = cache_paths(cache_dir, split)
    if not paths["X"].exists() or not paths["y"].exists():
        raise FileNotFoundError(f"Cache not found for split '{split}' in {cache_dir}.")
    return np.load(paths["X"]), np.load(paths["y"])


def load_or_create_split(
    data_dir: Path,
    split: str,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    cache_dir: Path = PROCESSED_DATA_DIR,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a split from cache if available; otherwise load from folders and cache it."""
    if use_cache:
        try:
            return load_split_cache(cache_dir, split)
        except FileNotFoundError:
            pass

    X, y = load_split_from_folders(data_dir, split, image_size)
    if use_cache:
        save_split_cache(X, y, cache_dir, split)
    return X, y


def load_dataset(
    data_dir: Path,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    cache_dir: Path = PROCESSED_DATA_DIR,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load train and test arrays."""
    X_train, y_train = load_or_create_split(data_dir, "train", image_size, cache_dir, use_cache)
    X_test, y_test = load_or_create_split(data_dir, "test", image_size, cache_dir, use_cache)
    return X_train, y_train, X_test, y_test

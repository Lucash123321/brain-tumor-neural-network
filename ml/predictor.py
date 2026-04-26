from __future__ import annotations

import threading
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)
DEFAULT_CLASSES = ("normal", "tumor")

_model = None
_classes: tuple[str, ...] = DEFAULT_CLASSES
_lock = threading.Lock()


def _load_classes(model_path: Path) -> tuple[str, ...]:
    idx_path = model_path.with_suffix(".classes.txt")
    if not idx_path.exists():
        return DEFAULT_CLASSES
    pairs: list[tuple[int, str]] = []
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        idx, name = line.split("\t")
        pairs.append((int(idx), name.strip()))
    pairs.sort(key=lambda x: x[0])
    return tuple(name for _, name in pairs)


def get_model(model_path: Path):
    global _model, _classes
    if _model is not None:
        return _model
    with _lock:
        if _model is None:
            from tensorflow.keras.models import load_model
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}. "
                    f"Train it first: `python train_model.py`."
                )
            _model = load_model(str(model_path))
            _classes = _load_classes(model_path)
    return _model


def get_classes() -> tuple[str, ...]:
    return _classes


def preprocess_image(image_path: Path) -> np.ndarray:
    from tensorflow.keras.applications.vgg16 import preprocess_input
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def predict(image_path: Path, model_path: Path) -> Tuple[str, float, dict]:
    model = get_model(model_path)
    x = preprocess_image(image_path)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    label = _classes[idx] if idx < len(_classes) else str(idx)
    confidence = float(probs[idx])
    distribution = {cls: float(probs[i]) for i, cls in enumerate(_classes)}
    return label, confidence, distribution

"""
Предобработка изображений и инференс.
"""
from __future__ import annotations

import logging
import pathlib

import numpy as np
from PIL import Image

from src.config import IMG_SIZE, CLASS_NAMES

logger = logging.getLogger(__name__)


def to_pil(image) -> Image.Image:
    """
    Универсальный конвертер: принимает numpy-массив, PIL-Image или путь к файлу.
    Всегда возвращает PIL.Image в режиме RGB.
    """
    if image is None:
        raise ValueError("Изображение не передано (None)")

    # numpy (H, W, C) или (H, W)
    if isinstance(image, np.ndarray):
        # float → uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).clip(0, 255).astype(np.uint8)
            else:
                image = image.clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(image)

    elif isinstance(image, Image.Image):
        pil = image

    elif isinstance(image, (str, pathlib.Path)):
        pil = Image.open(str(image))

    else:
        raise TypeError(f"Неподдерживаемый тип изображения: {type(image)}")

    return pil.convert("RGB")


def preprocess(image) -> np.ndarray:
    """
    image: что угодно (numpy, PIL, путь)
    Возвращает: float32-тензор формы (1, 32, 32, 3), пиксели в [0, 1].
    """
    pil = to_pil(image)
    resized = pil.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(resized, dtype="float32") / 255.0
    logger.debug(
        "preprocess: %s → %s, min=%.3f max=%.3f",
        pil.size, IMG_SIZE, arr.min(), arr.max()
    )
    return arr[np.newaxis]  # (1, 32, 32, 3)


def run_inference(model, image) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """
    Запускает инференс.

    Возвращает:
        probs     — numpy (10,) с вероятностями всех классов
        top5      — список из 5 кортежей (class_name, probability) по убыванию
    """
    x = preprocess(image)
    probs: np.ndarray = model.predict(x, verbose=0)[0]  # (10,)

    order = np.argsort(probs)[::-1]
    top5 = [(CLASS_NAMES[i], float(probs[i])) for i in order[:5]]

    logger.info(
        "Топ-3: %s",
        ", ".join(f"{n}={p:.2f}" for n, p in top5[:3])
    )
    return probs, top5

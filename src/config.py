"""
Константы проекта. Менять только здесь.
"""
from pathlib import Path

# Корень проекта — папка, где лежит этот файл -> ..
ROOT = Path(__file__).resolve().parent.parent

# Папка с сохранёнными моделями
MODELS_DIR = ROOT / "models"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

EMOJI = {
    "airplane":   "✈️",
    "automobile": "🚗",
    "bird":       "🐦",
    "cat":        "🐱",
    "deer":       "🦌",
    "dog":        "🐶",
    "frog":       "🐸",
    "horse":      "🐴",
    "ship":       "🚢",
    "truck":      "🚛",
}

# Имена моделей → файлы весов
MODEL_REGISTRY: dict[str, Path] = {
    "CNN Standard (точная)": MODELS_DIR / "cnn_standard.keras",
    "CNN Fast (быстрая)":    MODELS_DIR / "cnn_fast.keras",
}

IMG_SIZE = (32, 32)

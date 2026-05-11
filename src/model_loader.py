"""
Загрузка и кэширование моделей.
Модель читается с диска только один раз, дальше берётся из памяти.
"""
import logging
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.layers import Dense as KerasDense

from src.config import MODEL_REGISTRY

logger = logging.getLogger(__name__)


_orig_dense_init = KerasDense.__init__

def _dense_init(self, *args, quantization_config=None, **kwargs):
    return _orig_dense_init(self, *args, **kwargs)

KerasDense.__init__ = _dense_init

_cache: dict[str, tf.keras.Model] = {}


def load_model(name: str) -> tf.keras.Model:
    """
    Возвращает загруженную модель по её отображаемому имени.
    Поднимает FileNotFoundError если файл весов не найден.
    """
    if name in _cache:
        return _cache[name]

    path: Path = MODEL_REGISTRY.get(name)
    if path is None:
        raise KeyError(f"Неизвестная модель: '{name}'. "
                       f"Доступные: {list(MODEL_REGISTRY)}")

    if not path.exists():
        raise FileNotFoundError(
            f"Файл весов не найден: {path}\n"
            f"Положи .keras-файл в папку models/"
        )

    logger.info("Загружаю модель '%s' из %s ...", name, path)
    model = tf.keras.models.load_model(
        str(path),
        compile=False,
    )
    logger.info(
        "Модель '%s' загружена. Параметры: %s",
        name, f"{model.count_params():,}"
    )
    _cache[name] = model
    return model


def check_models() -> dict[str, bool]:
    """Возвращает словарь {имя: файл_существует} для всех моделей."""
    return {name: path.exists() for name, path in MODEL_REGISTRY.items()}

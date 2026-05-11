"""
Точка входа.

    python run.py              # запуск на localhost:7860
    python run.py --share      # публичная ссылка через gradio tunnel
    python run.py --port 8080  # другой порт
"""
import argparse
import logging
import os
import sys

# ─────────────────────────────────────────────────────────────────────────────
# MONKEY-PATCH — должен быть до любого импорта gradio.
#
# Баг: gradio_client/utils.py::get_type() получает bool вместо dict
# и падает на строке `if "const" in schema` с
# TypeError: argument of type 'bool' is not iterable
#
# Воспроизводится на Python 3.9 + gradio-client >= 1.0
# Патч: если schema не dict — возвращаем "Any" и идём дальше.
# ─────────────────────────────────────────────────────────────────────────────
import gradio_client.utils as _gcu

_orig_get_type = _gcu.get_type

def _safe_get_type(schema):
    if not isinstance(schema, dict):
        return "Any"
    return _orig_get_type(schema)

_gcu.get_type = _safe_get_type

_orig_json_schema = _gcu._json_schema_to_python_type

def _safe_json_schema(schema, defs=None):
    if not isinstance(schema, dict):
        return "Any"
    return _orig_json_schema(schema, defs)

_gcu._json_schema_to_python_type = _safe_json_schema
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run")


def check_environment() -> bool:
    ok = True

    import tensorflow as tf
    import gradio as gr
    import numpy as np
    import PIL

    logger.info("Python     : %s", sys.version.split()[0])
    logger.info("TensorFlow : %s", tf.__version__)
    logger.info("Gradio     : %s", gr.__version__)
    logger.info("NumPy      : %s", np.__version__)
    logger.info("Pillow     : %s", PIL.__version__)

    gpus = tf.config.list_physical_devices("GPU")
    logger.info("GPU        : %s", gpus if gpus else "не найден, используется CPU")

    from src.model_loader import check_models
    for name, found in check_models().items():
        mark = "OK" if found else "NOT FOUND"
        logger.info("[%s]  %s", mark, name)
        if not found:
            ok = False

    if not ok:
        logger.error("Один или несколько файлов весов не найдены — положи .keras в папку models/")
    return ok


def parse_args() -> argparse.Namespace:
    host_default = os.getenv("HOST", "127.0.0.1")
    port_default = int(os.getenv("PORT", "7860"))

    p = argparse.ArgumentParser(description="CIFAR-10 CNN Classifier")
    p.add_argument("--port",  type=int, default=port_default)
    p.add_argument("--host",  type=str, default=host_default)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 50)
    logger.info("  CIFAR-10 CNN Classifier — старт")
    logger.info("=" * 50)

    check_environment()

    from app.gradio_app import build_interface
    demo = build_interface()

    logger.info("Запуск на http://%s:%d  (share=%s)", args.host, args.port, args.share)

    try:
        demo.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            inbrowser=True,
        )
    except ValueError:
        # localhost недоступен — пробуем с публичной ссылкой
        logger.warning("localhost недоступен, запускаю с share=True ...")
        demo.launch(
            server_name=args.host,
            server_port=args.port,
            share=True,
            inbrowser=True,
        )
    except OSError as exc:
        logger.error("Не удалось запустить сервер: %s", exc)
        if "Cannot find empty port" in str(exc):
            logger.error(
                "Порт %d занят. Запусти с другим портом, например: python3 run.py --port 8080",
                args.port,
            )
        raise


if __name__ == "__main__":
    main()

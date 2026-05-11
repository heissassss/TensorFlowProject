"""
Gradio-интерфейс для классификатора CIFAR-10.

Намеренно НЕ используется gr.Label — он вызывает
TypeError в gradio_client при любой версии gradio 4.x на Python < 3.11.
Вместо него gr.HTML, который работает стабильно везде.
"""
import logging
import traceback

import gradio as gr

from src.config import MODEL_REGISTRY
from src.model_loader import load_model, check_models
from src.predictor import run_inference
from src.visualization import result_to_html, error_html, placeholder_html

logger = logging.getLogger(__name__)


def predict(image, model_name: str) -> str:
    """Обработчик кнопки — возвращает HTML-строку."""
    if image is None:
        return placeholder_html()
    try:
        model = load_model(model_name)
        _, top5 = run_inference(model, image)
        return result_to_html(top5)

    except FileNotFoundError as exc:
        logger.error(str(exc))
        return error_html(
            f"Файл модели не найден: <code>{exc}</code><br>"
            "Убедись, что .keras-файлы лежат в папке <code>models/</code>"
        )
    except Exception:
        tb = traceback.format_exc()
        logger.error(tb)
        return error_html("Внутренняя ошибка при инференсе:", tb)


def build_interface() -> gr.Blocks:
    model_choices = list(MODEL_REGISTRY.keys())

    with gr.Blocks(
        title="CIFAR-10 CNN Classifier",
        theme=gr.themes.Soft(),
    ) as demo:

        gr.Markdown("""
# 🖼️ CIFAR-10 CNN Classifier
**Практическая работа №2 — Продвинутое компьютерное зрение**

Загрузи изображение, выбери модель и нажми **Классифицировать**.
Поддерживается 10 классов: ✈️ самолёт · 🚗 авто · 🐦 птица · 🐱 кошка ·
🦌 олень · 🐶 собака · 🐸 лягушка · 🐴 лошадь · 🚢 корабль · 🚛 грузовик
        """)

        with gr.Row():
            # ── Левая колонка: ввод ──────────────────────────────────────────
            with gr.Column(scale=1):
                inp_image = gr.Image(
                    label="Изображение",
                    type="numpy",       # стабильнее "pil" во всех версиях gradio
                    height=280,
                )
                inp_model = gr.Radio(
                    choices=model_choices,
                    value=model_choices[0],
                    label="Модель",
                )
                btn = gr.Button(
                    "🔍 Классифицировать",
                    variant="primary",
                    size="lg",
                )

            # ── Правая колонка: вывод ────────────────────────────────────────
            with gr.Column(scale=1):
                out_html = gr.HTML(
                    value=placeholder_html(),
                    label="Результат",
                )

        # ── Обработчики событий ──────────────────────────────────────────────
        btn.click(
            fn=predict,
            inputs=[inp_image, inp_model],
            outputs=out_html,
        )
        # Автоклассификация при загрузке изображения
        inp_image.change(
            fn=predict,
            inputs=[inp_image, inp_model],
            outputs=out_html,
        )

        # ── Сравнительная таблица ────────────────────────────────────────────
        gr.Markdown("""
---
### Архитектуры моделей

| Модель | Ключевые слои | Параметры | Особенность |
|--------|--------------|-----------|-------------|
| **CNN Standard** | Conv→BN→ReLU (×6) + MaxPool + Dense | ~1.2М | Выше точность |
| **CNN Fast** | SeparableConv2D + GlobalAvgPool | ~200К | Выше FPS |

> **Совет:** модель обучена на изображениях 32×32 px.
> Лучший результат — на фото с одним крупным объектом и простым фоном.
        """)

    return demo

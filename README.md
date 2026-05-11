# CIFAR-10 CNN Classifier

> Практическая работа №2 — Продвинутое компьютерное зрение с TensorFlow

## Структура проекта

```
cifar10-demo/
├── src/
│   ├── config.py          # все константы (классы, пути, размеры)
│   ├── model_loader.py    # ленивая загрузка и кэш моделей
│   ├── predictor.py       # предобработка изображений, инференс
│   └── visualization.py   # генерация HTML-карточки с результатом
├── app/
│   └── gradio_app.py      # Gradio-интерфейс
├── models/
│   ├── cnn_standard.keras # веса точной модели
│   └── cnn_fast.keras     # веса быстрой модели
├── run.py                 # точка входа
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Быстрый старт

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить (откроет браузер автоматически)
python run.py

# Публичная ссылка (если localhost не открывается)
python run.py --share

# Другой порт
python run.py --port 8080
```

## Docker

```bash
docker compose up --build
# → http://localhost:7860
```

## Версии библиотек

| Библиотека | Версия |
|---|---|
| Python | 3.11 |
| TensorFlow | 2.20.0 |
| Gradio | ≥ 4.40 |
| NumPy | ≥ 1.26 |
| Pillow | ≥ 10.0 |

## Примечание о совместимости Gradio

`gr.Label` намеренно **не используется** — он вызывает
`TypeError: argument of type 'bool' is not iterable` в `gradio_client`
на Python < 3.11 из-за бага в генерации JSON-схемы.
Вместо него используется `gr.HTML`, который работает стабильно во всех версиях.

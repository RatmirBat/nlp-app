# 🧠 NLP Web App

Веб-приложение для анализа и обработки текста с использованием моделей Hugging Face.

## 🔗 Демо

👉 https://ratmirnlpwebapp.streamlit.app/

## 🚀 Возможности

- Анализ тональности текста
- Генерация текста по заданному началу
- Суммаризация (краткое изложение текста)
- Перефразирование текста
- Исправление текста
- Определение стиля текста
- Генерация заголовка

## Используемые модели

### Универсальные языковые модели

- Qwen 2.5 7B Instruct
- Mistral 7B Instruct
- Gemma 2 2B Instruct
- DeepSeek V4 Flash

### Специализированные модели

- RuBERT Russian Sentiment — анализ тональности
- RuT5 Sum Gazeta — суммаризация
- mT5 XLSum — суммаризация

## Ветки проекта

### main

Основная стабильная версия приложения.

Использует модель Qwen для выполнения задач обработки текста.

### model-comparison

Экспериментальная версия приложения.

Позволяет сравнивать результаты различных языковых моделей и специализированных моделей на одинаковых задачах.

## ⚙️ Установка и запуск

1. Клонировать репозиторий:

```bash
git clone https://github.com/RatmirBat/nlp-app.git
cd nlp-app
```

2. Установить зависимости:

```bash
pip install -r requirements.txt
```

3. Создать файл `.env`:

```env
HF_TOKEN=your_huggingface_token
```

4. Запустить приложение:

```bash
streamlit run app.py
```

## 🔑 Токен Hugging Face

Получить токен можно здесь:
https://huggingface.co/settings/tokens

## ☁️ Деплой

Приложение развернуто через Streamlit Community Cloud.

Для деплоя используется:

* GitHub репозиторий
* Secrets (для хранения HF_TOKEN)
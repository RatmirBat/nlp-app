import os
import re
import streamlit as st
from dotenv import load_dotenv
from langdetect import detect, DetectorFactory
from huggingface_hub import InferenceClient

# =====================================================
# CONFIG
# =====================================================

DetectorFactory.seed = 0
load_dotenv()

st.set_page_config(
    page_title="NLP Web App",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 NLP Web App")
st.caption(
    "Анализ тональности • Генерация • Суммаризация • "
    "Перефразирование • Исправление • Стиль • Заголовок"
)

HF_TOKEN = os.getenv("HF_TOKEN") or st.secrets.get("HF_TOKEN")

if not HF_TOKEN:
    st.error("❌ Не найден HF_TOKEN. Добавьте его в .env или Streamlit Secrets.")
    st.stop()


@st.cache_resource
def get_client():
    return InferenceClient(token=HF_TOKEN)


client = get_client()

# =====================================================
# MODELS
# =====================================================

CHAT_MODELS = {
    "Qwen 2.5 7B Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral 7B Instruct": "mistralai/Mistral-7B-Instruct-v0.2",
    "Gemma 2 2B Instruct": "google/gemma-2-2b-it",
    "DeepSeek V4 Flash": "deepseek-ai/DeepSeek-V4-Flash",
}

SENTIMENT_MODELS = {
    "Qwen 2.5 7B Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral 7B Instruct": "mistralai/Mistral-7B-Instruct-v0.2",
    "Gemma 2 2B Instruct": "google/gemma-2-2b-it",
    "DeepSeek V4 Flash": "deepseek-ai/DeepSeek-V4-Flash",
    "RuBERT Russian Sentiment": "seara/rubert-base-cased-russian-sentiment",
}

SUMMARY_MODELS = {
    **CHAT_MODELS,
    "RuT5 Sum Gazeta": "IlyaGusev/rut5_base_sum_gazeta",
    "mT5 XLSum": "csebuetnlp/mT5_multilingual_XLSum",
}


# =====================================================
# HELPERS
# =====================================================

def detect_lang(text: str) -> str:
    text = text.strip()

    if re.search(r"[а-яА-ЯёЁ]", text):
        return "ru"

    try:
        lang = detect(text)
        return "ru" if lang.startswith("ru") else "en"
    except Exception:
        return "en"


def clean_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()

    prefixes = [
        "Answer:",
        "Summary:",
        "In Russian:",
        "На русском:",
        "Ответ:",
        "Резюме:",
        "Краткое содержание:",
        "Исправленный текст:",
        "Перефразированный текст:",
        "Заголовок:",
        "Стиль:",
    ]

    for prefix in prefixes:
        if text.startswith(prefix):
            text = text.replace(prefix, "", 1).strip()

    text = re.sub(r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf]+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def normalize_sentiment(label: str) -> str:
    label = label.lower().strip()

    mapping = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
        "негатив": "negative",
        "нейтрально": "neutral",
        "позитив": "positive",
    }

    return mapping.get(label, "neutral")


def pretty_sentiment(label: str, lang: str) -> str:
    if lang == "ru":
        mapping = {
            "positive": "Позитив 😊",
            "neutral": "Нейтрально 😐",
            "negative": "Негатив 😡",
        }
    else:
        mapping = {
            "positive": "Positive 😊",
            "neutral": "Neutral 😐",
            "negative": "Negative 😡",
        }

    return mapping.get(label, label)


def select_model(label: str, models: dict, default_index: int = 0) -> str:
    model_name = st.selectbox(label, list(models.keys()), index=default_index)
    return models[model_name]

# =====================================================
# NLP FUNCTIONS
# =====================================================

def analyze_sentiment(text: str, model: str):
    lang = detect_lang(text)
    text = text[:3000]

    # Специализированная модель RuBERT
    if model == "seara/rubert-base-cased-russian-sentiment":
        try:
            result = client.text_classification(text, model=model)[0]
            label = normalize_sentiment(result["label"])
            return label, score, lang
        except Exception as e:
            return "neutral", lang

    # Prompt-based анализ через chat-модели
    if lang == "ru":
        prompt = f"""
Определи тональность текста.

Варианты:
- positive
- neutral
- negative

Правила:
- Официальные, новостные и информационные тексты без явных эмоций считай neutral.
- Не оценивай отдельные слова как негативные без общего негативного смысла.
- Верни ответ строго в формате:
label: positive/neutral/negative


Текст:
{text}
"""
    else:
        prompt = f"""
Detect the sentiment of the text.

Options:
- positive
- neutral
- negative

Rules:
- Official, news-like and informational texts without emotions should be neutral.
- Return strictly in this format:
label: positive/neutral/negative

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.0,
        )

        result = clean_text(response.choices[0].message.content).lower()

        if "positive" in result:
            label = "positive"
        elif "negative" in result:
            label = "negative"
        else:
            label = "neutral"

        score_match = re.search(r"score:\s*([0-9.]+)", result)
        score = float(score_match.group(1)) if score_match else 0.8

        return label, lang

    except Exception as e:
        return "neutral", lang


def generate_text(prompt: str, model: str):
    lang = detect_lang(prompt)

    if lang == "ru":
        full_prompt = f"""
Ты помощник по созданию текстов.

Продолжи следующий текст.

Правила:
- Пиши только на русском языке.
- Напиши 3-5 новых предложений.
- Сохрани стиль исходного текста.
- Не повторяй исходный текст.
- Верни только продолжение текста.

Текст:
{prompt}
"""
    else:
        full_prompt = f"""
You are a writing assistant.

Continue the following text.

Rules:
- Use only English.
- Write 3-5 new sentences.
- Keep the original style.
- Do not repeat the original text.
- Return only the continuation.

Text:
{prompt}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": full_prompt
                }
            ],
            max_tokens=350,
            temperature=0.65,
            top_p=0.9,
        )

        return clean_text(response.choices[0].message.content)

    except Exception:
        try:
            result = client.text_generation(
                prompt=full_prompt,
                model=model,
                max_new_tokens=350,
                temperature=0.65,
                top_p=0.9,
                return_full_text=False,
            )

            return clean_text(result)

        except Exception as e:
            return f"Ошибка генерации текста: {str(e)}"


def summarize_text(text: str, model: str):
    lang = detect_lang(text)

    text = text[:9000]

    # Специализированные модели суммаризации
    if model in [
        "IlyaGusev/rut5_base_sum_gazeta",
        "csebuetnlp/mT5_multilingual_XLSum",
    ]:
        try:
            result = client.summarization(
                text,
                model=model
            )

            if hasattr(result, "summary_text"):
                return clean_text(result.summary_text)

            if isinstance(result, dict):
                return clean_text(
                    result.get("summary_text", str(result))
                )

            if isinstance(result, list):
                return clean_text(
                    result[0].get(
                        "summary_text",
                        str(result[0])
                    )
                )

            return clean_text(str(result))

        except Exception as e:
            return f"Ошибка суммаризации: {str(e)}"

    # Универсальные LLM
    if lang == "ru":
        prompt = f"""
Сделай краткое содержание текста.

Правила:
- Пиши только на русском языке.
- Выдели главные идеи.
- Не копируй текст дословно.
- Не добавляй новую информацию.
- 3-5 предложений.
- Верни только краткое содержание.

Текст:
{text}
"""
    else:
        prompt = f"""
Summarize the text.

Rules:
- Keep only key ideas.
- Do not copy large fragments.
- Do not add new information.
- 3-5 sentences.
- Return only the summary.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=280,
            temperature=0.2,
            top_p=0.85,
        )

        return clean_text(
            response.choices[0].message.content
        )

    except Exception as e:
        return f"Ошибка суммаризации: {str(e)}"


def paraphrase_text(text: str, model: str):
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        full_prompt = f"""
Существенно перефразируй текст.

Правила:
- Пиши только на русском языке.
- Сохрани исходный смысл и все факты.
- Измени структуру предложений.
- Замени формулировки синонимами.
- Не оставляй большие фрагменты исходного текста без изменений.
- Не добавляй новую информацию.
- Не сокращай текст слишком сильно.
- Верни только перефразированный текст.

Текст:
{text}
"""
    else:
        full_prompt = f"""
Substantially paraphrase the text.

Rules:
- Use only English.
- Preserve the original meaning and all facts.
- Change sentence structure.
- Replace wording with synonyms.
- Do not leave large parts unchanged.
- Do not add new information.
- Do not shorten the text too much.
- Return only the paraphrased text.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": full_prompt}],
            max_tokens=650,
            temperature=0.45,
            top_p=0.9,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка перефразирования: {str(e)}"


def correct_text(text: str, model: str):
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        prompt = f"""
Исправь ошибки в тексте на русском языке.

Правила:
- Исправь орфографию, пунктуацию и грамматику.
- Сохрани смысл текста.
- Не добавляй новые факты.
- Не сокращай текст.
- Верни только исправленный текст.

Текст:
{text}
"""
    else:
        prompt = f"""
Correct the text in English.

Rules:
- Fix spelling, punctuation and grammar.
- Preserve the original meaning.
- Do not add new facts.
- Do not shorten the text.
- Return only the corrected text.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=450,
            temperature=0.1,
            top_p=0.8,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка исправления текста: {str(e)}"


def detect_text_style(text: str, model: str):
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        prompt = f"""
Определи стиль текста.

Возможные стили:
- научный
- официально-деловой
- публицистический
- разговорный
- художественный
- нейтральный

Правила:
- Ответь только на русском языке.
- Укажи стиль текста.

Текст:
{text}
"""
    else:
        prompt = f"""
Detect the style of the text.

Possible styles:
- academic
- formal
- journalistic
- conversational
- literary
- neutral

Rules:
- Answer only in English.
- Name the style.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=220,
            temperature=0.2,
            top_p=0.85,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка определения стиля: {str(e)}"


def generate_title(text: str, model: str):
    lang = detect_lang(text)
    text = text[:5000]

    if lang == "ru":
        full_prompt = f"""
Создай короткий информативный заголовок для текста.

Требования:
- Только русский язык.
- 3-8 слов.
- Без пояснений.
- Без рассуждений.
- Верни только заголовок.

Текст:
{text}
"""
    else:
        full_prompt = f"""
Create a short informative title for the text.

Requirements:
- Use only English.
- 3-8 words.
- No explanations.
- No reasoning.
- Return only the title.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": full_prompt}],
            max_tokens=80,
            temperature=0.2,
            top_p=0.85,
        )

        raw_result = response.choices[0].message.content.strip()
        result = clean_text(raw_result)

        if not result:
            result = re.sub(r"<think>.*?</think>", "", raw_result, flags=re.DOTALL).strip()

        if not result:
            return "Не удалось сгенерировать заголовок. Попробуйте другую модель."

        result = result.replace('"', "").replace("«", "").replace("»", "")
        result = result.split("\n")[0].strip()

        return result

    except Exception as e:
        return f"Ошибка генерации заголовка: {str(e)}"

# =====================================================
# SIDEBAR
# =====================================================

task = st.sidebar.selectbox(
    "Выберите функцию",
    [
        "Анализ тональности",
        "Генерация текста",
        "Суммаризация",
        "Перефразирование",
        "Исправление текста",
        "Определение стиля",
        "Генерация заголовка",
    ]
)

# =====================================================
# UI
# =====================================================

if task == "Анализ тональности":

    st.subheader("Анализ тональности")

    selected_model = select_model("Модель", SENTIMENT_MODELS)

    text = st.text_area(
        "Введите текст",
        height=180,
        placeholder="Например: Мне очень понравился этот фильм"
    )

    if st.button("Анализировать"):

        if text.strip():

            with st.spinner("⏳ Анализируем..."):
                label, lang = analyze_sentiment(text, selected_model)

            st.success("Готово!")
            st.write("Тональность:", pretty_sentiment(label, lang))

        else:
            st.warning("Введите текст.")


elif task == "Генерация текста":

    st.subheader("✍️ Генерация текста")

    selected_model = select_model("Модель", CHAT_MODELS)

    prompt = st.text_area(
        "Введите начало текста",
        height=180,
        placeholder="Например: Однажды в далёком будущем..."
    )

    if st.button("Сгенерировать"):

        if prompt.strip():

            with st.spinner("⏳ Генерация..."):
                result = generate_text(prompt, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Суммаризация":

    st.subheader("📄 Суммаризация текста")

    selected_model = select_model("Модель", SUMMARY_MODELS)

    text = st.text_area(
        "Вставьте длинный текст",
        height=260,
        placeholder="Вставьте статью, заметку или большой текст..."
    )

    if st.button("Сжать текст"):

        if text.strip():

            with st.spinner("⏳ Суммаризация..."):
                result = summarize_text(text, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Перефразирование":

    st.subheader("🔁 Перефразирование текста")

    selected_model = select_model("Модель", CHAT_MODELS)

    text = st.text_area(
        "Введите текст для перефразирования",
        height=240,
        placeholder="Введите текст, который нужно перефразировать..."
    )

    if st.button("Перефразировать"):

        if text.strip():

            with st.spinner("⏳ Перефразируем..."):
                result = paraphrase_text(text, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Исправление текста":

    st.subheader("📝 Исправление текста")

    selected_model = select_model("Модель", CHAT_MODELS)

    text = st.text_area(
        "Введите текст с ошибками",
        height=240,
        placeholder="Например: Я хочю исправить этот текс..."
    )

    if st.button("Исправить"):

        if text.strip():

            with st.spinner("⏳ Исправляем..."):
                result = correct_text(text, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Определение стиля":

    st.subheader("🎭 Определение стиля текста")

    selected_model = select_model("Модель", CHAT_MODELS)

    text = st.text_area(
        "Введите текст для анализа стиля",
        height=240,
        placeholder="Вставьте текст, стиль которого нужно определить..."
    )

    if st.button("Определить стиль"):

        if text.strip():

            with st.spinner("⏳ Анализируем стиль..."):
                result = detect_text_style(text, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Генерация заголовка":

    st.subheader("🏷️ Генерация заголовка")

    selected_model = select_model("Модель", CHAT_MODELS)

    text = st.text_area(
        "Введите текст для генерации заголовка",
        height=260,
        placeholder="Вставьте текст, для которого нужно создать заголовок..."
    )

    if st.button("Создать заголовок"):

        if text.strip():

            with st.spinner("⏳ Генерируем заголовок..."):
                result = generate_title(text, selected_model)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")
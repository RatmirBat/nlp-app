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

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SENTIMENT_MODELS = {
    "ru": "blanchefort/rubert-base-cased-sentiment",
    "en": "cardiffnlp/twitter-roberta-base-sentiment-latest",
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
    label = label.upper()

    mapping = {
        "LABEL_0": "negative",
        "LABEL_1": "neutral",
        "LABEL_2": "positive",
        "NEGATIVE": "negative",
        "NEUTRAL": "neutral",
        "POSITIVE": "positive",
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

# =====================================================
# NLP FUNCTIONS
# =====================================================

def analyze_sentiment(text: str):
    lang = detect_lang(text)
    text = text[:3000]

    if lang == "ru":
        prompt = f"""
Определи тональность текста.

Варианты:
- positive
- neutral
- negative

Правила:
- Официальные, новостные и информационные тексты без эмоций считай neutral.
- Не оценивай отдельные слова как негативные без общего негативного смысла.
- Верни ответ строго в формате:
label: positive/neutral/negative
score: число от 0 до 1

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
score: number from 0 to 1

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.0,
        )

        result = response.choices[0].message.content.lower()

        if "positive" in result:
            label = "positive"
        elif "negative" in result:
            label = "negative"
        else:
            label = "neutral"

        score_match = re.search(r"score:\s*([0-9.]+)", result)
        score = float(score_match.group(1)) if score_match else 0.8

        return label, round(score, 3), lang

    except Exception:
        return "neutral", 0.0, lang


def generate_text(prompt: str):
    lang = detect_lang(prompt)

    if lang == "ru":
        system_prompt = """
Ты русскоязычный помощник по созданию текстов.
Продолжай текст грамотно, связно и естественно.
Пиши только на русском языке.
"""
        user_prompt = f"""
Продолжи следующий текст.

Правила:
- Напиши 3-5 новых предложений.
- Сохрани стиль исходного текста.
- Не повторяй исходный текст.
- Не завершай ответ одним предложением.
- Не используй иностранные символы.

Текст:
{prompt}
"""
    else:
        system_prompt = """
You are an English writing assistant.
Continue the text clearly and naturally.
Use only English.
"""
        user_prompt = f"""
Continue the following text.

Rules:
- Write 3-5 new sentences.
- Keep the original style.
- Do not repeat the original text.
- Do not answer with only one sentence.

Text:
{prompt}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=350,
            temperature=0.65,
            top_p=0.9,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка генерации текста: {str(e)}"


def summarize_text(text: str):
    lang = detect_lang(text)
    text = text[:9000]

    if lang == "ru":
        prompt = f"""
Сделай краткое содержание текста.

Правила:
- Только русский язык.
- 4-6 предложений.
- Только ключевые идеи.
- Без лишних слов.
- Не добавляй факты, которых нет в тексте.

Текст:
{text}
"""
    else:
        prompt = f"""
Summarize the text.

Rules:
- Use only English.
- 4-6 sentences.
- Only key ideas.
- Do not add facts that are not in the text.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=280,
            temperature=0.2,
            top_p=0.85,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка суммаризации: {str(e)}"


def paraphrase_text(text: str):
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        system_prompt = """
Ты профессиональный редактор русского текста.
Твоя задача — существенно перефразировать текст, сохранив его смысл.
"""

        user_prompt = f"""
Существенно перефразируй текст.

Требования:
- Сохрани исходный смысл и все факты.
- Максимально измени структуру предложений.
- Замени повторяющиеся и очевидные формулировки синонимами.
- Не оставляй большие фрагменты исходного текста без изменений.
- Не добавляй новую информацию.
- Не сокращай текст слишком сильно.
- Стиль должен остаться нейтральным и грамотным.
- Верни только перефразированный текст.

Текст:
{text}
"""
    else:
        system_prompt = """
You are a professional English text editor.
Your task is to substantially paraphrase the text while preserving its meaning.
"""

        user_prompt = f"""
Substantially paraphrase the text.

Requirements:
- Preserve the original meaning and all facts.
- Change sentence structure as much as possible.
- Replace obvious wording with synonyms.
- Do not leave large parts unchanged.
- Do not add new information.
- Do not shorten the text too much.
- Keep the style neutral and clear.
- Return only the paraphrased text.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=650,
            temperature=0.45,
            top_p=0.9,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка перефразирования: {str(e)}"
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        prompt = f"""
Перефразируй текст на русском языке.

Правила:
- Сохрани исходный смысл.
- Измени формулировки.
- Сделай текст более грамотным и естественным.
- Не добавляй новые факты.
- Верни только перефразированный текст.

Текст:
{text}
"""
    else:
        prompt = f"""
Paraphrase the text in English.

Rules:
- Preserve the original meaning.
- Change the wording.
- Make the text clear and natural.
- Do not add new facts.
- Return only the paraphrased text.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=450,
            temperature=0.35,
            top_p=0.85,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка перефразирования: {str(e)}"


def correct_text(text: str):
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
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=450,
            temperature=0.1,
            top_p=0.8,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка исправления текста: {str(e)}"


def detect_text_style(text: str):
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
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=220,
            temperature=0.2,
            top_p=0.85,
        )

        return clean_text(response.choices[0].message.content)

    except Exception as e:
        return f"Ошибка определения стиля: {str(e)}"


def generate_title(text: str):
    lang = detect_lang(text)
    text = text[:5000]

    if lang == "ru":
        system_prompt = """
Ты редактор научных и информационных текстов.
Твоя задача — создавать точные и информативные заголовки.
"""

        user_prompt = f"""
Создай заголовок для текста.

Требования:
- Заголовок должен отражать основную тему текста.
- Используй нейтральный и информативный стиль.
- Не делай заголовок слишком общим.
- Не придумывай новых смыслов.
- Не используй кликбейт.
- Длина: 3-8 слов.
- Верни только заголовок.

Текст:
{text}
"""
    else:
        system_prompt = """
You are an editor of scientific and informational texts.
Your task is to create accurate and informative titles.
"""

        user_prompt = f"""
Create a title for the text.

Requirements:
- The title must reflect the main topic.
- Use a neutral and informative style.
- Do not make the title too generic.
- Do not invent new meanings.
- No clickbait.
- Length: 3-8 words.
- Return only the title.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=40,
            temperature=0.15,
            top_p=0.8,
        )

        result = clean_text(response.choices[0].message.content)

        # убираем кавычки и переносы
        result = result.replace('"', "").replace("«", "").replace("»", "")
        result = result.split("\n")[0].strip()

        return result

    except Exception as e:
        return f"Ошибка генерации заголовка: {str(e)}"
    lang = detect_lang(text)
    text = text[:6000]

    if lang == "ru":
        prompt = f"""
Придумай подходящий заголовок для текста.

Правила:
- Только русский язык.
- Заголовок должен быть кратким и понятным.
- Не используй кавычки.
- Не добавляй пояснения.
- Верни только один заголовок.

Текст:
{text}
"""
    else:
        prompt = f"""
Generate a suitable title for the text.

Rules:
- Use only English.
- The title must be short and clear.
- Do not use quotation marks.
- Do not add explanations.
- Return only one title.

Text:
{text}
"""

    try:
        response = client.chat_completion(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.35,
            top_p=0.85,
        )

        return clean_text(response.choices[0].message.content)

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

    text = st.text_area(
        "Введите текст",
        height=180,
        placeholder="Например: Мне очень понравился этот фильм"
    )

    if st.button("Анализировать"):

        if text.strip():

            with st.spinner("⏳ Анализируем..."):
                label, score, lang = analyze_sentiment(text)

            st.success("Готово!")

            st.write("Язык:", "Русский" if lang == "ru" else "English")
            st.write("Тональность:", pretty_sentiment(label, lang))
            st.write("Уверенность:", score)

        else:
            st.warning("Введите текст.")


elif task == "Генерация текста":

    st.subheader("✍️ Генерация текста")

    prompt = st.text_area(
        "Введите начало текста",
        height=180,
        placeholder="Например: Однажды в далёком будущем..."
    )

    if st.button("Сгенерировать"):

        if prompt.strip():

            with st.spinner("⏳ Генерация..."):
                result = generate_text(prompt)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Суммаризация":

    st.subheader("📄 Суммаризация текста")

    text = st.text_area(
        "Вставьте длинный текст",
        height=260,
        placeholder="Вставьте статью, заметку или большой текст..."
    )

    if st.button("Сжать текст"):

        if text.strip():

            with st.spinner("⏳ Суммаризация..."):
                result = summarize_text(text)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Перефразирование":

    st.subheader("🔁 Перефразирование текста")

    text = st.text_area(
        "Введите текст для перефразирования",
        height=240,
        placeholder="Введите текст, который нужно перефразировать..."
    )

    if st.button("Перефразировать"):

        if text.strip():

            with st.spinner("⏳ Перефразируем..."):
                result = paraphrase_text(text)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Исправление текста":

    st.subheader("📝 Исправление текста")

    text = st.text_area(
        "Введите текст с ошибками",
        height=240,
        placeholder="Например: Я хочю исправить этот текс..."
    )

    if st.button("Исправить"):

        if text.strip():

            with st.spinner("⏳ Исправляем..."):
                result = correct_text(text)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Определение стиля":

    st.subheader("🎭 Определение стиля текста")

    text = st.text_area(
        "Введите текст для анализа стиля",
        height=240,
        placeholder="Вставьте текст, стиль которого нужно определить..."
    )

    if st.button("Определить стиль"):

        if text.strip():

            with st.spinner("⏳ Анализируем стиль..."):
                result = detect_text_style(text)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")


elif task == "Генерация заголовка":

    st.subheader("🏷️ Генерация заголовка")

    text = st.text_area(
        "Введите текст для генерации заголовка",
        height=260,
        placeholder="Вставьте текст, для которого нужно создать заголовок..."
    )

    if st.button("Создать заголовок"):

        if text.strip():

            with st.spinner("⏳ Генерируем заголовок..."):
                result = generate_title(text)

            st.success("Готово!")
            st.write(result)

        else:
            st.warning("Введите текст.")
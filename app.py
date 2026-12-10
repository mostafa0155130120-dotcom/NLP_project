"""
COVID-19 Tweet Sentiment Analysis - Streamlit deployment
Models: Simple RNN, BiLSTM (Keras)  |  DistilBERT (Hugging Face Transformers)

Run locally:   streamlit run app.py
Expected folder layout (created by the notebook, Part 8):

saved_models/
  label_encoder.pkl
  keras_tokenizer.pkl
  sequence_config.json
  rnn_model.keras
  lstm_model.keras
  bert_sentiment_model/   (config.json, model.safetensors, tokenizer files ...)

NOTE: TF-IDF is NOT used anywhere in this app.
  RNN / LSTM : text -> preprocessing -> Keras tokenizer -> padding -> model
  DistilBERT : text -> light cleaning -> transformer tokenizer -> model
"""
import json
import pickle
import re
from functools import lru_cache
from pathlib import Path

import contractions
import emoji
import nltk
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent / "saved_models"
BERT_DIR = BASE_DIR / "bert_sentiment_model"

# --------------------------------------------------------------------------
# Text preprocessing (IDENTICAL to the notebook, Part 2)
# --------------------------------------------------------------------------
for _pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402
from nltk.tokenize import word_tokenize  # noqa: E402

lemmatizer = WordNetLemmatizer()
NEGATIONS = {"not", "no", "nor", "never"}          # negations are kept on purpose
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
HTML_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"@\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=None)
def lemmatize_word(word):
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos="v"), pos="n")


def preprocess_text(text):
    """Full cleaning used for the RNN / LSTM models."""
    text = str(text).lower()                                   # 1. lowercase
    text = URL_RE.sub(" ", text)                               # 2. URLs
    text = HTML_RE.sub(" ", text)                              # 3. HTML tags
    text = MENTION_RE.sub(" ", text)                           # 4. @mentions
    text = emoji.demojize(text, delimiters=(" ", " "))         # 5. emojis -> text
    text = contractions.fix(text)                              # 6. expand contractions
    text = text.replace("#", " ")                              # 7. drop '#', keep the word
    text = NON_ALPHA_RE.sub(" ", text)                         # 8. numbers + punctuation
    text = SPACE_RE.sub(" ", text).strip()                     # 9. extra spaces
    tokens = word_tokenize(text)                               # 10. tokenize
    tokens = [t for t in tokens if t not in STOP_WORDS]        # 11. stopwords (keep negations)
    tokens = [lemmatize_word(t) for t in tokens]               # 12. lemmatization
    return " ".join(tokens)


def light_clean(text):
    """Light cleaning for BERT / DistilBERT (same as the notebook)."""
    text = str(text)
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    return SPACE_RE.sub(" ", text).strip()


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_shared():
    with open(BASE_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open(BASE_DIR / "sequence_config.json") as f:
        config = json.load(f)
    return label_encoder, config


@st.cache_resource(show_spinner="Loading Keras model ...")
def load_keras(model_file):
    import tensorflow as tf  # imported first so the pickled Keras Tokenizer can be unpickled

    with open(BASE_DIR / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    model = tf.keras.models.load_model(BASE_DIR / model_file)
    return tokenizer, model


@st.cache_resource(show_spinner="Loading DistilBERT model ...")
def load_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(BERT_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BERT_DIR))
    model.eval()
    return tokenizer, model


# --------------------------------------------------------------------------
# Prediction functions
# --------------------------------------------------------------------------
def predict_keras(text, model_file, config):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    tokenizer, model = load_keras(model_file)
    cleaned = preprocess_text(text)                                  # preprocessing
    seq = tokenizer.texts_to_sequences([cleaned])                    # Keras tokenizer
    padded = pad_sequences(seq, maxlen=config["max_len"],            # padding
                           padding=config["padding"], truncating=config["truncating"])
    probs = model.predict(padded, verbose=0)[0]                      # model prediction
    return probs, cleaned


def predict_bert(text, config):
    import torch

    tokenizer, model = load_bert()
    cleaned = light_clean(text)
    enc = tokenizer(cleaned, return_tensors="pt", truncation=True,   # transformer tokenizer
                    max_length=config.get("bert_max_length", 128))
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return probs, cleaned


# --------------------------------------------------------------------------
# User interface
# --------------------------------------------------------------------------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="😷", layout="centered")
st.title("😷 COVID-19 Tweet Sentiment Analysis")
st.write("Type a tweet (or any text), pick a model and click **Predict**.")

MODELS = {
    "BERT / DistilBERT (fine-tuned)": "bert",
    "LSTM (BiLSTM)": "lstm_model.keras",
    "Simple RNN (baseline)": "rnn_model.keras",
}
EMOJI = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}

with st.sidebar:
    st.header("Settings")
    model_label = st.selectbox("Choose a model", list(MODELS.keys()))
    st.caption("RNN / LSTM: preprocessing -> Keras tokenizer -> padding -> model.\n\n"
               "BERT: transformer tokenizer -> model.\n\n"
               "No TF-IDF is used in this app.")

text = st.text_area(
    "Enter a tweet or any text",
    value="Panic buying at the supermarket again, shelves are empty and people are scared.",
    height=140,
)

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    elif not BASE_DIR.exists():
        st.error(f"Folder not found: {BASE_DIR}. Run the notebook (Part 8) and put `saved_models/` next to app.py.")
    else:
        try:
            label_encoder, config = load_shared()
            kind = MODELS[model_label]
            with st.spinner("Predicting ..."):
                if kind == "bert":
                    probs, cleaned = predict_bert(text, config)
                else:
                    probs, cleaned = predict_keras(text, kind, config)

            classes = list(label_encoder.classes_)
            best = int(np.argmax(probs))
            label = classes[best]

            st.subheader("Result")
            msg = f"{EMOJI.get(label, '')} Predicted sentiment: **{label}**"
            {"Positive": st.success, "Negative": st.error}.get(label, st.info)(msg)

            c1, c2 = st.columns(2)
            c1.metric("Predicted class", label)
            c2.metric("Confidence", f"{probs[best] * 100:.2f}%")
            st.progress(float(probs[best]))

            st.subheader("Class probabilities")
            prob_df = pd.DataFrame({"Sentiment": classes, "Probability": probs.astype(float)})
            st.bar_chart(prob_df.set_index("Sentiment"))
            show = prob_df.copy()
            show["Probability"] = (show["Probability"] * 100).round(2).astype(str) + " %"
            st.table(show.set_index("Sentiment"))

            with st.expander("Text seen by the model"):
                st.code(cleaned if cleaned else "(empty after cleaning)")
        except FileNotFoundError as err:
            st.error(f"A required model file is missing: {err}. Make sure the whole `saved_models/` folder is next to app.py.")
        except Exception as err:  # keep the UI alive and show the problem
            st.error(f"Prediction failed: {err}")

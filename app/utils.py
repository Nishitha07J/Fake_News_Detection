from functools import lru_cache
from pathlib import Path
import re
import string

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent


def resolve_artifact(filename: str) -> Path:
    """Locate a saved model artifact in models/ or the repository root."""
    candidates = [BASE_DIR / "models" / filename, BASE_DIR / filename]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}' in {BASE_DIR / 'models'} or {BASE_DIR}."
    )


def clean_text(text: str) -> str:
    """Normalize text to match the preprocessing used during training."""
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text.strip()


@lru_cache(maxsize=1)
def load_svm_pipeline():
    """Load the TF-IDF vectorizer and SVM classifier."""
    vectorizer = joblib.load(resolve_artifact("tfidf_vectorizer.pkl"))
    classifier = joblib.load(resolve_artifact("svm_tfidf_model.pkl"))
    return vectorizer, classifier


@lru_cache(maxsize=1)
def load_bert_pipeline():
    """Load the HuggingFace BERT encoder and Logistic Regression classifier."""
    import torch
    from transformers import BertModel, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_model = BertModel.from_pretrained("bert-base-uncased")
    bert_model.eval()
    classifier = joblib.load(resolve_artifact("logreg_bert_model.pkl"))
    return torch, tokenizer, bert_model, classifier


def predict_svm(text: str) -> tuple[int, float]:
    """Predict fake (0) or real (1) using TF-IDF + Linear SVM."""
    vectorizer, classifier = load_svm_pipeline()
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    prediction = int(classifier.predict(features)[0])
    confidence = float(classifier.predict_proba(features)[0][prediction])
    return prediction, confidence


def predict_bert(text: str) -> tuple[int, float]:
    """Predict fake (0) or real (1) using BERT CLS embeddings + Logistic Regression."""
    torch, tokenizer, bert_model, classifier = load_bert_pipeline()
    cleaned = clean_text(text)
    inputs = tokenizer(
        cleaned, return_tensors="pt", truncation=True, padding=True, max_length=128
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    cls_embedding = outputs.last_hidden_state[0][0].numpy().reshape(1, -1)
    prediction = int(classifier.predict(cls_embedding)[0])
    confidence = float(classifier.predict_proba(cls_embedding)[0][prediction])
    return prediction, confidence

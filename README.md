# Fake News Detection

An NLP and Machine Learning project that classifies news statements as **Real** or **Fake** using the **LIAR** dataset (12,791 statements mapped to binary labels: `true` / `mostly-true` / `half-true` → `1` Real; `barely-true` / `false` / `pants-fire` → `0` Fake).

## Approaches & Results

Evaluated on the 80/20 test split (`2,559` samples):

| Model | Accuracy | Macro F1 | Real F1 | Fake F1 |
|---|---|---|---|---|
| **TF-IDF + Linear SVM** (`ngram_range=(1, 2)`, `max_features=5000`) | **62%** | 0.60 | 0.67 | 0.54 |
| **BERT (`bert-base-uncased` CLS) + Logistic Regression** | **59%** | 0.58 | 0.65 | 0.51 |

## Project Structure

- `notebooks/01_data_preprocessing.ipynb` — Loads LIAR TSV splits, cleans text, maps binary labels, saves `data/processed/liar_cleaned.csv`.
- `notebooks/02_baseline_svm_tfidf.ipynb` — Trains and evaluates the TF-IDF + Linear SVM baseline.
- `notebooks/03_bert_embeddings.ipynb` — Extracts `bert-base-uncased` `[CLS]` embeddings and trains Logistic Regression.
- `notebooks/04_model_training_explainable_ai.ipynb` — Generates SHAP `LinearExplainer` explanations for BERT features.
- `app/app.py` & `app/utils.py` — Streamlit web app supporting both TF-IDF + SVM and BERT + Logistic Regression inference.

## Setup & Run

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

Or run `./run.sh`.

## License

MIT — see [LICENSE](LICENSE).

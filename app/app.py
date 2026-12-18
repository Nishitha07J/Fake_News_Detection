import streamlit as st

from utils import predict_bert, predict_svm

st.set_page_config(page_title="Fake News Detector", page_icon="🧠")

st.title("🧠 Fake News Detector")
st.markdown(
    "Enter a news statement or article below to classify it as **real or fake** "
    "with a confidence score."
)

model_choice = st.radio(
    "Model",
    options=["TF-IDF + Linear SVM (Fast)", "BERT + Logistic Regression"],
    horizontal=True,
)

user_input = st.text_area("Paste your news text here", height=200)

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            if model_choice.startswith("TF-IDF"):
                prediction, confidence = predict_svm(user_input)
            else:
                prediction, confidence = predict_bert(user_input)

        label = "REAL ✅" if prediction == 1 else "FAKE ❌"
        st.markdown(f"### 🧾 Prediction: **{label}**")
        st.markdown(f"#### 🔢 Confidence: {confidence * 100:.2f}%")

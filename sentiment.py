import streamlit as st
import pickle
import re

# PAGE CONFIG
st.set_page_config(
    page_title="Sentiment Analysis App",
    layout="centered"
)

st.title("🧠 Sentiment Analysis System")
st.caption("Abdullahi Salisu")

# LOAD MODEL (example)
@st.cache_resource
def load_model():
    with open("sentiment_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# TEXT CLEANING (example – use yours)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

# USER INPUT
user_input = st.text_area(
    "Enter text for sentiment analysis:",
    height=150,
    placeholder="Type or paste text here..."
)

# PREDICTION
if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        prediction = model.predict([cleaned])[0]

        if prediction == 1:
            st.success("✅ Positive Sentiment")
        else:
            st.error("❌ Negative Sentiment")

import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Load model
model = pickle.load(open("ticket_classifier.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]
    return " ".join(words)

def assign_priority(ticket):
    ticket = ticket.lower()
    high_keywords = ["urgent","outage","crash","unable","error","failed"]
    medium_keywords = ["payment","refund","invoice","billing"]
    if any(word in ticket for word in high_keywords):
        return "High"
    elif any(word in ticket for word in medium_keywords):
        return "Medium"
    return "Low"

st.title("Support Ticket Classification System")

ticket = st.text_area("Enter Support Ticket",height=150)

if st.button("Classify Ticket"):
    cleaned = preprocess_text(ticket)
    vector = vectorizer.transform([cleaned])
    category = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    results = pd.DataFrame({
        "Category": model.classes_,
        "Probability (%)": probabilities * 100
    })
    results = results.sort_values(
        by="Probability (%)",
        ascending=False
    )
    st.subheader("Prediction Details")
    st.dataframe(results)
    confidence = max(probabilities) * 100
    priority = assign_priority(ticket)
    st.success(f"Category: {category}")
    st.info(f"Priority: {priority}")
    st.write(f"Confidence Score: {confidence:.2f}%")
    st.progress(int(confidence))
    if confidence >= 90:
        confidence_level = "Very High"
    elif confidence >= 75:
        confidence_level = "High"
    elif confidence >= 60:
        confidence_level = "Moderate"
    else:
        confidence_level = "Low"

    st.write(f"Model Confidence Level: {confidence_level}")
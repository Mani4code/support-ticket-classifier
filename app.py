import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
 

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


model = joblib.load("models/model.pkl")
tfidf = joblib.load("models/tfidf.pkl")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    cleaned = []

    for word in words:

        if word not in stop_words:

            cleaned.append(lemmatizer.lemmatize(word))

    return " ".join(cleaned)

def predict_ticket(email):

    clean_email = preprocess(email)

    vector = tfidf.transform([clean_email])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = probability.max() * 100

    if confidence >= 60:
        status = "Auto Assigned ✅"
    else:
        status = "Needs Human Review ⚠️"

    return prediction, confidence, status


# ----------------------------------------
# Streamlit UI
# ----------------------------------------

st.set_page_config(
    page_title="AI Ticket Categorizer",
    page_icon="📧",
    layout="centered"
)

st.title("📧 AI Email / Ticket Categorizer")

st.write(
    "Automatically classify customer support emails using NLP and Logistic Regression."
)

st.divider()

email = st.text_area(
    "Enter Email",
    height=220,
    placeholder="Type customer email here..."
)

if st.button("Predict Category", use_container_width=True):

    if email.strip() == "":

        st.warning("Please enter an email.")

    else:

        category, confidence, status = predict_ticket(email)

        st.success("Prediction Completed")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Department", category)

        with col2:
            st.metric("Confidence", f"{confidence:.2f}%")

        if confidence >= 60:
            st.success(status)
        else:
            st.error(status)

        st.divider()

        st.subheader("Routing Decision")

        departments = {
            "Billing": "💳 Billing Department",
            "Technical": "💻 Technical Support",
            "HR": "👨‍💼 Human Resources",
            "General": "📞 General Support"
        }

        st.info(
            f"Route this ticket to: **{departments.get(category, category)}**"
        )

st.divider()

st.caption("Built using NLP • TF-IDF • Logistic Regression • Streamlit")


import re
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


print("Loading Model...")

model = joblib.load("models/model.pkl")

tfidf = joblib.load("models/tfidf.pkl")

print("Model Loaded Successfully!\n")

stop_words = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()


def preprocess(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)



def predict_ticket(email):

    clean_email = preprocess(email)

    vector = tfidf.transform([clean_email])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = max(probability) * 100

    if confidence < 60:

        status = "Needs Human Review"

    else:

        status = "Auto Assigned"

    return prediction, confidence, status

while True:

    print("\n" + "=" * 60)

    email = input("Enter Email (type 'exit' to quit):\n\n")

    if email.lower() == "exit":
        break

    category, confidence, status = predict_ticket(email)

    print("\nPrediction")
    print("-" * 30)

    print(f"Department : {category}")

    print(f"Confidence : {confidence:.2f}%")

    print(f"Status      : {status}")

print("\nThank You!")
# ==========================================
# AI Email Ticket Categorizer
# train.py
# ==========================================

import os
import re
import joblib
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# Download NLTK Resources
# ---------------------------------------

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# ---------------------------------------
# Create models folder
# ---------------------------------------

os.makedirs("models", exist_ok=True)

# ---------------------------------------
# Load Dataset
# ---------------------------------------

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_csv("data/tickets.csv")

print(df.head())

print("\nDataset Shape :", df.shape)

print("\nCategory Distribution")

print(df["Category"].value_counts())

# ---------------------------------------
# Combine Subject + Email
# ---------------------------------------

df["Text"] = df["Subject"] + " " + df["Email"]

# ---------------------------------------
# NLP Preprocessing
# ---------------------------------------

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


print("\nCleaning Text...\n")

df["Clean_Text"] = df["Text"].apply(preprocess)

print(df[["Text", "Clean_Text"]].head())

# ---------------------------------------
# Features & Labels
# ---------------------------------------

X = df["Clean_Text"]

y = df["Category"]

# ---------------------------------------
# Train Test Split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ---------------------------------------
# TF-IDF
# ---------------------------------------

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train = tfidf.fit_transform(X_train)

X_test = tfidf.transform(X_test)

print("\nVocabulary Size :", len(tfidf.vocabulary_))

print("Training Matrix :", X_train.shape)

print("Testing Matrix  :", X_test.shape)

# ---------------------------------------
# Train Logistic Regression
# ---------------------------------------

print("\nTraining Model...\n")

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear",
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed!")

# ---------------------------------------
# Predictions
# ---------------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

# ==========================================
# Model Evaluation
# ==========================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Accuracy Percentage : {accuracy * 100:.2f}%")

print("\nClassification Report\n")

print(classification_report(y_test, predictions))

print("\nConfusion Matrix\n")

cm = confusion_matrix(y_test, predictions)

print(cm)

# ==========================================
# Plot Confusion Matrix
# ==========================================

try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=model.classes_,
        yticklabels=model.classes_
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()
except Exception as exc:
    print("\nWarning: could not generate confusion matrix plot.")
    print("Reason:", exc)

# ==========================================
# Save Model
# ==========================================

joblib.dump(model, "models/model.pkl")

joblib.dump(tfidf, "models/tfidf.pkl")

print("\nModel saved successfully!")

print("TF-IDF Vectorizer saved successfully!")

# ==========================================
# Test with New Emails
# ==========================================

print("\n" + "=" * 60)
print("TESTING MODEL")
print("=" * 60)

sample_emails = [

    "My payment failed and money was deducted from my account.",

    "I forgot my password and cannot login.",

    "Need leave approval for tomorrow.",

    "What are your office timings?",

    "Please send my invoice immediately.",

    "The application crashes whenever I open it.",

    "Need my salary slip for last month.",

    "How can I download your software?"
]

sample_clean = [preprocess(email) for email in sample_emails]

sample_vector = tfidf.transform(sample_clean)

predicted_categories = model.predict(sample_vector)

confidence_scores = model.predict_proba(sample_vector)

print()

for i, email in enumerate(sample_emails):

    confidence = confidence_scores[i].max() * 100

    print("-" * 60)

    print("Email")

    print(email)

    print()

    print("Predicted Department :", predicted_categories[i])

    print(f"Confidence : {confidence:.2f}%")

print("-" * 60)

print("\nTraining Completed Successfully!")

print("\nSaved Files")

print("models/model.pkl")

print("models/tfidf.pkl")
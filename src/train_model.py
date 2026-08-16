import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PHISHING EMAIL DETECTION - MODEL TRAINING
# ============================================================

print("=" * 60)
print("       PHISHING EMAIL DETECTION MODEL")
print("=" * 60)
print()


# ============================================================
# LOAD DATASET
# ============================================================

data = pd.read_csv("data/emails.csv")

print(f"[+] Dataset loaded successfully")
print(f"[+] Total emails: {len(data)}")
print()


# ============================================================
# INPUT AND TARGET
# ============================================================

X = data["text"]
y = data["label"]


# ============================================================
# SPLIT DATASET
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


print(f"[+] Training samples: {len(X_train)}")
print(f"[+] Testing samples: {len(X_test)}")
print()


# ============================================================
# TEXT FEATURE EXTRACTION
# ============================================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)


X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)


print("[+] Text features extracted successfully")
print()


# ============================================================
# CREATE MACHINE LEARNING MODEL
# ============================================================

model = LogisticRegression(
    max_iter=1000
)


# ============================================================
# TRAIN MODEL
# ============================================================

model.fit(
    X_train_vectorized,
    y_train
)

print("[+] Model training completed")
print()


# ============================================================
# MAKE PREDICTIONS
# ============================================================

predictions = model.predict(
    X_test_vectorized
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Accuracy: {accuracy * 100:.2f}%")
print()


# ============================================================
# CONFUSION MATRIX
# ============================================================

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["safe", "phishing"]
)

print("CONFUSION MATRIX")
print("-" * 40)
print(matrix)
print()


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("CLASSIFICATION REPORT")
print("-" * 40)

print(
    classification_report(
        y_test,
        predictions
    )
)


# ============================================================
# SAVE MODEL AND VECTORIZER
# ============================================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/phishing_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)


print("=" * 60)
print("[+] Model saved:")
print("    models/phishing_model.pkl")

print("[+] Vectorizer saved:")
print("    models/tfidf_vectorizer.pkl")

print("=" * 60)
print("[+] Model training completed successfully.")
print("=" * 60)
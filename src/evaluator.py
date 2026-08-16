import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score
)


# ==========================================
# PHISHING EMAIL DETECTION - EVALUATOR
# ==========================================

print("=" * 70)
print("              MODEL EVALUATION")
print("=" * 70)

# ------------------------------------------
# Load dataset
# ------------------------------------------

data = pd.read_csv("data/emails.csv")

X = data["text"]
y = data["label"]

print()
print("[+] Dataset loaded successfully")
print(f"[+] Total emails: {len(data)}")

# ------------------------------------------
# Load trained model
# ------------------------------------------

model = joblib.load("models/phishing_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("[+] Trained model loaded")
print("[+] TF-IDF vectorizer loaded")

# ------------------------------------------
# Convert text into features
# ------------------------------------------

X_vectorized = vectorizer.transform(X)

# ------------------------------------------
# Make predictions
# ------------------------------------------

predictions = model.predict(X_vectorized)

# ------------------------------------------
# Accuracy
# ------------------------------------------

accuracy = accuracy_score(y, predictions)

print()
print("=" * 70)
print("                  EVALUATION RESULT")
print("=" * 70)

print()
print(f"Accuracy: {accuracy * 100:.2f}%")

# ------------------------------------------
# Confusion Matrix
# ------------------------------------------

matrix = confusion_matrix(
    y,
    predictions,
    labels=["safe", "phishing"]
)

print()
print("CONFUSION MATRIX")
print("-" * 50)
print(matrix)

# ------------------------------------------
# Classification Report
# ------------------------------------------

print()
print("CLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        y,
        predictions,
        labels=["safe", "phishing"]
    )
)

# ------------------------------------------
# Create graphical confusion matrix
# ------------------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Safe", "Phishing"]
)

display.plot()

plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()

# Save graph
plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print()
print("[+] Confusion matrix saved:")
print("    reports/confusion_matrix.png")

# Show graph
plt.show()

# ------------------------------------------
# Completion
# ------------------------------------------

print()
print("=" * 70)
print("[+] Model evaluation completed successfully.")
print("=" * 70)
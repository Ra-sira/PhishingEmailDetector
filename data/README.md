# Phishing Email Detection Model

A Machine Learning based Phishing Email Detection system developed using Python and Scikit-learn.

The system analyzes email text and classifies an email as either **PHISHING** or **SAFE**. It also performs additional security analysis such as suspicious keyword detection, URL detection, risk scoring, and confusion matrix evaluation.

---

## Project Overview

Phishing emails are fraudulent messages designed to trick users into revealing sensitive information such as passwords, banking details, payment information, or account credentials.

This project uses Natural Language Processing (NLP) and Machine Learning techniques to automatically detect potentially malicious emails.

The system:

- Loads a dataset containing phishing and legitimate emails.
- Converts email text into numerical features using TF-IDF.
- Trains a Logistic Regression machine learning model.
- Classifies new emails as Phishing or Safe.
- Calculates model accuracy.
- Generates a confusion matrix.
- Generates a classification report.
- Detects suspicious URLs.
- Detects suspicious keywords.
- Calculates a security risk score.
- Provides a final security warning.

---

## Features

### 1. Email Classification

The trained Machine Learning model classifies emails into:

- `PHISHING`
- `SAFE`

### 2. TF-IDF Feature Extraction

The project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert email text into numerical features that can be processed by the Machine Learning model.

### 3. Machine Learning Model

The project uses:

**Logistic Regression**

for binary classification of phishing and legitimate emails.

### 4. URL Detection

The system scans email text for URLs and reports detected links.

Example:

```text
https://example.com/login
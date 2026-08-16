import re
import joblib


# ============================================================
# PHISHING EMAIL DETECTOR
# ML + URL + SUSPICIOUS KEYWORD ANALYSIS
# ============================================================

MODEL_PATH = "models/phishing_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"


# ============================================================
# SUSPICIOUS KEYWORDS
# ============================================================

SUSPICIOUS_KEYWORDS = [
    "urgent",
    "verify",
    "verification",
    "suspended",
    "account suspended",
    "password",
    "click here",
    "login",
    "confirm",
    "security alert",
    "bank",
    "payment",
    "limited time",
    "winner",
    "prize",
    "claim",
    "refund",
    "reset password",
]


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("              PHISHING EMAIL DETECTOR")
print("=" * 60)
print()

print("Paste the email text below.")
print("Type END on a new line when finished.")
print()


# ============================================================
# GET EMAIL INPUT
# ============================================================

email_lines = []

while True:
    line = input()

    if line.strip().upper() == "END":
        break

    email_lines.append(line)


email_text = " ".join(email_lines)


# ============================================================
# EMPTY INPUT CHECK
# ============================================================

if not email_text.strip():
    print()
    print("[-] No email text entered.")
    exit()


# ============================================================
# MACHINE LEARNING PREDICTION
# ============================================================

email_vectorized = vectorizer.transform([email_text])

prediction = model.predict(email_vectorized)[0]


# ============================================================
# URL DETECTION
# ============================================================

url_pattern = r"https?://[^\s]+|www\.[^\s]+"

urls = re.findall(
    url_pattern,
    email_text,
    flags=re.IGNORECASE
)


# ============================================================
# SUSPICIOUS KEYWORD DETECTION
# ============================================================

email_lower = email_text.lower()

found_keywords = []

for keyword in SUSPICIOUS_KEYWORDS:
    if keyword.lower() in email_lower:
        found_keywords.append(keyword)


# ============================================================
# RISK SCORE
# ============================================================

risk_score = 0


# ML prediction
if prediction == "phishing":
    risk_score += 2


# Suspicious keywords
risk_score += min(len(found_keywords), 4)


# URLs
if len(urls) > 0:
    risk_score += 1


# ============================================================
# FINAL CLASSIFICATION
# ============================================================

if risk_score >= 3:
    final_prediction = "PHISHING"
    risk_level = "HIGH"

elif risk_score >= 1:
    final_prediction = "SUSPICIOUS"
    risk_level = "MEDIUM"

else:
    final_prediction = "SAFE"
    risk_level = "LOW"


# ============================================================
# DISPLAY RESULT
# ============================================================

print()
print("=" * 60)
print("                     RESULT")
print("=" * 60)

print()
print(f"ML Prediction       : {prediction.upper()}")
print(f"Final Classification: {final_prediction}")
print(f"Risk Level          : {risk_level}")
print(f"Risk Score          : {risk_score}/7")


# ============================================================
# URL ANALYSIS
# ============================================================

print()
print("URL ANALYSIS")
print("-" * 40)

if urls:
    print(f"[!] URLs detected: {len(urls)}")

    for url in urls:
        print(f"    - {url}")
else:
    print("[+] No URLs detected.")


# ============================================================
# KEYWORD ANALYSIS
# ============================================================

print()
print("SUSPICIOUS KEYWORD ANALYSIS")
print("-" * 40)

if found_keywords:
    print(f"[!] Suspicious keywords found: {len(found_keywords)}")

    for keyword in found_keywords:
        print(f"    - {keyword}")
else:
    print("[+] No suspicious keywords detected.")


# ============================================================
# FINAL MESSAGE
# ============================================================

print()

if final_prediction == "PHISHING":

    print("[!] WARNING: This email appears to be PHISHING.")
    print("[!] Avoid clicking links or providing sensitive information.")

elif final_prediction == "SUSPICIOUS":

    print("[!] WARNING: This email is SUSPICIOUS.")
    print("[!] Verify the sender before taking any action.")

else:

    print("[+] This email appears to be SAFE.")


print()
print("=" * 60)
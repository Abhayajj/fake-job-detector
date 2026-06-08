import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

print("\n[INFO] Loading dataset...")
df = pd.read_csv("fake_job_postings.csv")

# Keep only relevant columns
df = df[['title', 'location', 'company_profile', 'description', 'requirements', 'benefits', 'fraudulent']]

# Fill missing text fields
for col in ['title', 'location', 'company_profile', 'description', 'requirements', 'benefits']:
    df[col] = df[col].fillna('')

# Combine all text columns into one for better context
df['text'] = (
    df['title'] + ' ' +
    df['location'] + ' ' +
    df['company_profile'] + ' ' +
    df['description'] + ' ' +
    df['requirements'] + ' ' +
    df['benefits']
)

# Clean text helper (identical to app.py)
def clean_text(text):
    if not isinstance(text, str):
        text = ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

scam_words = [
    "pay", "fee", "visa", "processing", "guaranteed", "money",
    "limited slots", "registration", "charges", "100% job",
    "abroad", "consultancy", "apply fast", "offer letter",
    "hiring partner", "deposit", "transfer", "western union"
]

def has_scam_keyword(s):
    s = s.lower()
    return int(any(k in s for k in scam_words))

print("\n[INFO] Cleaning text...")
df['text'] = df['text'].apply(clean_text)

# Features and labels
X = df['text']
y = df['fraudulent']

# Split
print("\n[INFO] Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF
print("\n[INFO] Vectorizing text...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Calculate scam_flag columns
print("\n[INFO] Adding scam keyword feature...")
scam_flags_train = np.array([has_scam_keyword(text) for text in X_train]).reshape(-1, 1)
scam_flags_test = np.array([has_scam_keyword(text) for text in X_test]).reshape(-1, 1)

# Stack features
from scipy.sparse import hstack
X_train_comb = hstack([X_train_vec, scam_flags_train])
X_test_comb = hstack([X_test_vec, scam_flags_test])

# Model
print("\n[INFO] Training Logistic Regression model (with TF-IDF + Scam Flag)...")
model = LogisticRegression(max_iter=300)
model.fit(X_train_comb, y_train)

# Evaluation
y_pred = model.predict(X_test_comb)
print("\n[SUCCESS] Training completed successfully!")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n[INFO] Model and vectorizer saved as model.pkl and vectorizer.pkl")

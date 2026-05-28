import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

print("\n📦 Loading dataset...")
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

# Clean text
def clean_text(text):
    text = re.sub(r'http\S+', '', text)       # remove URLs
    text = re.sub(r'[^a-zA-Z ]', '', text)    # keep only letters
    text = text.lower()
    return text

print("\n🧹 Cleaning text...")
df['text'] = df['text'].apply(clean_text)

# Features and labels
X = df['text']
y = df['fraudulent']

# Split
print("\n📊 Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF
print("\n🔠 Vectorizing text...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
print("\n🤖 Training Logistic Regression model...")
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# Evaluation
y_pred = model.predict(X_test_vec)
print("\n✅ Training completed successfully!")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n💾 Model and vectorizer saved as model.pkl and vectorizer.pkl")

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Load CSV dataset
data = pd.read_csv("fake_job_postings.csv")

# Fill missing values
data.fillna("", inplace=True)

# Combine important text columns
data["text"] = (
    data["title"] + " " +
    data["description"] + " " +
    data["company_profile"] + " " +
    data["requirements"] + " " +
    data["benefits"]
)

X = data["text"]
y = data["fraudulent"]   # 0 = Real, 1 = Fake

# Vectorization
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
X_vec = vectorizer.fit_transform(X).toarray()

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_vec)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save trained files
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model trained successfully using CSV dataset")

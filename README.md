# 🔍 Fake Recruitment Post Detection System

A machine learning and natural language processing (NLP) application designed to identify and flag fraudulent job postings. Built with Python and Streamlit, it allows users (especially job seekers) to paste a job description or upload csv lists to verify listing safety.

---

## 🌟 Key Features

- **Real-Time Classification:** Paste a job title, description, and requirements to immediately check if the listing is Real or Fake.
- **Machine Learning Pipeline:** Employs TF-IDF Vectorization and classification models (Random Forest, Logistic Regression) to detect linguistic patterns typical of employment scams.
- **Log Analytics:** Keeps user logs (`user_logs.txt`) and stores checked emails/listings for auditing and security tracking.
- **Intuitive UI:** An easy-to-use Streamlit dashboard complete with interactive FAQ guides.

---

## 🛠️ Technology Stack

- **Language:** Python 3.8+
- **Web App Interface:** Streamlit
- **Machine Learning & NLP:** Scikit-learn, NLTK, Pandas, Pickle (for model/vectorizer serialization)

---

## 📁 Repository Structure

```text
fake-job-detector/
├── .streamlit/             # Streamlit design theme configurations
├── templates/              # Optional HTML structures
├── app.py                  # Streamlit frontend dashboard application
├── train_model.py          # ML training script utilizing TF-IDF and classification
├── train_model_v2.py       # Updated training models with scaler logic
├── model.pkl               # Serialized classifier model
├── vectorizer.pkl          # Serialized TF-IDF text vectorizer
├── scaler.pkl              # Pickled feature scaling configuration
├── jobs_dataset.csv        # Sample job rows
└── requirement.txt         # Project dependencies list
```

---

## ⚙️ Local Setup Guide

### 1. Installation
1. Navigate to the project directory:
   ```bash
   cd fake-job-detector
   ```
2. Create and activate a python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the required libraries:
   ```bash
   pip install -r requirement.txt
   ```

### 2. Training the Model (Optional)
If you want to retrain the classifier on your dataset:
```bash
python train_model_v2.py
```

### 3. Run the Dashboard
Start the Streamlit application:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🤝 Contributing
Open issues, propose model changes (e.g. BERT embeddings), or submit PRs to enhance detection accuracy.

---

*Built with ❤️ by Abhay Gupta. Securing recruitment safety for job seekers.*

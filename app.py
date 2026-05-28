# app.py
import streamlit as st

import pickle
import re, os, io, math
import requests
from bs4 import BeautifulSoup
from PIL import Image
import numpy as np
from scipy.spatial.distance import cdist
from pymongo import MongoClient, errors
from datetime import datetime


# ---------- Config ----------
MONGO_URI = "mongodb://localhost:27017"  # you provided this
DB_NAME = "fake_job_detector"
COL_USERS = "users"
COL_CHECKS = "checks"

# ---------- Load ML artifacts ----------
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("faq_vectorizer.pkl", "rb") as f:
    faq_vectorizer = pickle.load(f)
with open("faq_data.pkl", "rb") as f:
    faq_store = pickle.load(f)
faq_questions = faq_store["questions"]
faq_answers = faq_store["answers"]
faq_vecs = faq_store["vecs"]

# ---------- Helpers ----------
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

email_free_re = re.compile(r"(gmail|yahoo|hotmail|outlook|rediff|aol)\.")

def extract_emails(text):
    return list(set(re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text)))

def extract_text_from_url(url, timeout=8):
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible)"}
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        # Remove scripts/styles
        for s in soup(["script", "style", "noscript", "svg"]):
            s.extract()
        # Try common selectors for job descriptions
        candidates = []
        # Title
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # meta description
        meta_desc = ""
        m = soup.find("meta", {"name":"description"}) or soup.find("meta", {"property":"og:description"})
        if m and m.get("content"):
            meta_desc = m.get("content").strip()

        # article / job posting main containers heuristic
        main_text = ""
        article = soup.find("article")
        if article:
            main_text = article.get_text(" ", strip=True)
        else:
            # fallback: long paragraphs
            ps = soup.find_all("p")
            long_ps = [p.get_text(" ", strip=True) for p in ps if len(p.get_text(strip=True)) > 80]
            main_text = " ".join(long_ps)

        # combine
        combined = " ".join([title, meta_desc, main_text])
        combined = combined.strip()
        if not combined:
            combined = soup.get_text(" ", strip=True)

        # extract first image (logo/offer)
        img_url = None
        img = soup.find("img")
        if img and img.get("src"):
            img_url = img.get("src")
            # make absolute
            img_url = requests.compat.urljoin(url, img_url)

        return {
            "title": title,
            "meta_desc": meta_desc,
            "text": combined,
            "img_url": img_url
        }
    except Exception as e:
        return {"error": str(e)}

def verify_email_domain(email):
    domain = email.split("@")[-1].lower()
    # free email check
    if email_free_re.search(domain):
        return {"domain": domain, "free_domain": True, "mx": None}
    # MX lookup (DNSpython)
    try:
        import dns.resolver
        answers = dns.resolver.resolve(domain, 'MX', raise_on_no_answer=False)
        mx = [r.exchange.to_text() for r in answers] if answers else []
        return {"domain": domain, "free_domain": False, "mx": mx}
    except Exception:
        return {"domain": domain, "free_domain": False, "mx": None}

def predict_text(text):
    cleaned = clean_text(text)
    scam_flag = has_scam_keyword(cleaned)
    X_text = vectorizer.transform([cleaned])
    # ensure same feature order: vectorizer features then scam_flag as last col
    X_comb = np.hstack([X_text.toarray(), np.array([[scam_flag]])])
    pred = model.predict(X_comb)[0]
    proba = model.predict_proba(X_comb)[0]
    # model was trained with 1=fake, 0=real
    return {"prediction": int(pred), "prob_fake": float(proba[1]), "prob_real": float(proba[0])}

# FAQ chatbot semantic search
def chatbot_answer(question):
    q = clean_text(question)
    qv = faq_vectorizer.transform([q])
    # compute cosine similarity to faq_vecs (sparse)
    # convert to dense arrays for small sizes
    qarr = qv.toarray()
    faq_arr = faq_vecs.toarray()
    # cosine similarity via dot / norms
    dot = np.dot(qarr, faq_arr.T)[0]
    qnorm = np.linalg.norm(qarr)
    faq_norms = np.linalg.norm(faq_arr, axis=1)
    denom = (qnorm * faq_norms) + 1e-9
    cosine = dot / denom
    idx = int(np.argmax(cosine))
    score = float(cosine[idx])
    if score < 0.1:
        # fallback generic
        return "I couldn't find an exact FAQ match — general advice: never pay for job offers, verify company website and HR email, and check LinkedIn profiles."
    return faq_answers[idx]

# ---------- MongoDB setup ----------
use_mongo = True
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    client.server_info()  # trigger
    db = client[DB_NAME]
    users_col = db[COL_USERS]
    checks_col = db[COL_CHECKS]
    print("Connected to MongoDB.")
except Exception as e:
    use_mongo = False
    print("MongoDB connection failed — logging will use CSV fallback.", e)
    # fallback CSV logfile
    import csv
    LOG_CSV = "checks_log.csv"
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp","user_email","url","title","prediction","prob_fake","emails"])

# ---------- UI (Streamlit) ----------
st.set_page_config(page_title="Fake Job Detector", layout="wide")
st.markdown("""
<style>
body { background-color: #0b1220; color: #cfd8dc; }
.stApp { background-color: #0b1220; color: #cfd8dc; }
.sidebar .sidebar-content { background: #061021; color: #cfd8dc; }
.header { color: #ffffff; }
.card { background: #0f1724; padding: 12px; border-radius: 8px; box-shadow: 0 6px 18px rgba(0,0,0,0.5); }
</style>
""", unsafe_allow_html=True)

st.title("🕵️‍♂️ Fake Job Detector — URL & Content Analyzer")
st.markdown("Paste a job post **URL** or fill the fields. The system scrapes the page, extracts text and emails, runs ML & rule checks, and logs your check.")

# Sidebar: user email
st.sidebar.header("User (for logging)")
user_email = st.sidebar.text_input("Your email (will be logged)", value="")
if st.sidebar.button("Save my email"):
    if user_email.strip():
        rec = {"email": user_email.strip(), "timestamp": datetime.utcnow()}
        if use_mongo:
            users_col.insert_one(rec)
            st.sidebar.success("Saved to MongoDB.")
        else:
            # fallback: append to local file
            with open("user_emails.csv", "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.utcnow()},{user_email}\n")
            st.sidebar.success("Saved locally.")

# Main inputs
col1, col2 = st.columns([3,1])
with col1:
    url = st.text_input("🔗 Paste job post URL (or leave empty to paste job text below):")
with col2:
    if st.button("Scrape & Analyze URL"):
        pass

st.markdown("**Or paste job contents manually**")
title_input = st.text_input("Job Title (optional)")
desc_input = st.text_area("Job Description (optional)", height=220)
contact_email_input = st.text_input("Contact Email (optional)")

analyze_button = st.button("Analyze (URL or manual)")

if analyze_button:
    # Determine source of text
    if url:
        st.info("Scraping URL...")
        scraped = extract_text_from_url(url)
        if "error" in scraped:
            st.error("Error scraping URL: " + scraped["error"])
        else:
            title = scraped.get("title","")
            meta = scraped.get("meta_desc","")
            body_text = scraped.get("text","")
            img_url = scraped.get("img_url", None)
            st.markdown("### Extracted Title")
            st.write(title)
            st.markdown("### Extracted Snippet")
            st.write(body_text[:1000] + ("..." if len(body_text) > 1000 else ""))
            if img_url:
                st.image(img_url, caption="First image found on page", use_column_width=True)
            # extract emails from scraped
            extracted_emails = extract_emails(body_text)
            st.markdown("### Emails found on page")
            st.write(extracted_emails if extracted_emails else "No emails found")
            # choose contact email from extracted or manual
            chosen_email = contact_email_input.strip() if contact_email_input.strip() else (extracted_emails[0] if extracted_emails else "")
            # create combined text
            combined_text = " ".join([title, meta, body_text])
            # predict
            pred_res = predict_text(combined_text)
            label = "Fake" if pred_res["prediction"] == 1 else "Real"
            st.markdown(f"## Prediction: **{label}**")
            st.markdown(f"- Probability fake: **{pred_res['prob_fake']*100:.2f}%**")
            st.markdown(f"- Probability real: **{pred_res['prob_real']*100:.2f}%**")
            # email checks
            if chosen_email:
                st.markdown("### Contact Email Check")
                emv = verify_email_domain(chosen_email)
                st.write(emv)
            # log the check
            rec = {
                "timestamp": datetime.utcnow(),
                "user_email": user_email,
                "url": url,
                "title": title,
                "prediction": int(pred_res["prediction"]),
                "prob_fake": float(pred_res["prob_fake"]),
                "extracted_emails": extracted_emails
            }
            if use_mongo:
                checks_col.insert_one(rec)
            else:
                import csv
                with open("checks_log.csv", "a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow([rec["timestamp"], rec["user_email"], rec["url"], rec["title"], rec["prediction"], rec["prob_fake"], ";".join(rec["extracted_emails"])])
    else:
        # manual path
        if not (title_input.strip() or desc_input.strip()):
            st.warning("Please provide a URL or paste job title/description.")
        else:
            title = title_input.strip()
            body_text = desc_input.strip()
            combined_text = " ".join([title, body_text])
            pred_res = predict_text(combined_text)
            label = "Fake" if pred_res["prediction"] == 1 else "Real"
            st.markdown(f"## Prediction: **{label}**")
            st.markdown(f"- Probability fake: **{pred_res['prob_fake']*100:.2f}%**")
            if contact_email_input.strip():
                emv = verify_email_domain(contact_email_input.strip())
                st.markdown("### Contact Email Check")
                st.write(emv)
            # log
            rec = {
                "timestamp": datetime.utcnow(),
                "user_email": user_email,
                "url": url or None,
                "title": title,
                "prediction": int(pred_res["prediction"]),
                "prob_fake": float(pred_res["prob_fake"]),
                "extracted_emails": extract_emails(body_text)
            }
            if use_mongo:
                checks_col.insert_one(rec)
            else:
                import csv
                with open("checks_log.csv", "a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow([rec["timestamp"], rec["user_email"], rec["url"], rec["title"], rec["prediction"], rec["prob_fake"], ";".join(rec["extracted_emails"])])

st.markdown("---")
st.subheader("💬 Job Safety Chatbot (Local ML based)")
q = st.text_input("Ask about job safety, emails, or offer letters:")
if st.button("Get Answer"):
    if q.strip():
        ans = chatbot_answer(q)
        st.info(ans)

st.caption("Logs are saved to MongoDB (if available) or to local CSV fallback. Running on localhost.")

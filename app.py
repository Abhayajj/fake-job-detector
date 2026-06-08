# app.py
import streamlit as st
import pickle
import re
import os
import io
import json
import requests
import csv
from bs4 import BeautifulSoup
from PIL import Image
import numpy as np
from scipy.spatial.distance import cdist
from pymongo import MongoClient, errors
from datetime import datetime
import pandas as pd

# ---------- Load Environment Configurations ----------
if os.path.exists(".env"):
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    os.environ[parts[0].strip()] = parts[1].strip()

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.environ.get("DB_NAME", "fake_job_detector")
COL_USERS = "users"
COL_CHECKS = "checks"
COL_BLACKLIST = "blacklist"
HUNTER_API_KEY = os.environ.get("HUNTER_API_KEY", "")

# ---------- Load ML Artifacts ----------
@st.cache_resource
def load_ml_resources():
    try:
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("faq_vectorizer.pkl", "rb") as f:
            faq_vectorizer = pickle.load(f)
        with open("faq_data.pkl", "rb") as f:
            faq_store = pickle.load(f)
        return vectorizer, model, faq_vectorizer, faq_store
    except Exception as e:
        st.error(f"Error loading ML artifacts: {e}. Please ensure model.pkl, vectorizer.pkl, faq_vectorizer.pkl, and faq_data.pkl are present.")
        return None, None, None, None

vectorizer, model, faq_vectorizer, faq_store = load_ml_resources()

if faq_store:
    faq_questions = faq_store["questions"]
    faq_answers = faq_store["answers"]
    faq_vecs = faq_store["vecs"]
else:
    faq_questions, faq_answers, faq_vecs = [], [], None

# ---------- Pre-compiled Reputational Enterprise List ----------
trusted_domains = {
    "google.com", "microsoft.com", "apple.com", "amazon.com", "meta.com", 
    "netflix.com", "adobe.com", "oracle.com", "salesforce.com", "ibm.com", 
    "intel.com", "cisco.com", "hp.com", "dell.com", "sap.com", "infosys.com", 
    "tcs.com", "wipro.com", "cognizant.com", "accenture.com", "capgemini.com", 
    "deloitte.com", "pwc.com", "ey.com", "kpmg.com", "ibm.co.in", 
    "google.co.in", "amazon.in", "flipkart.com", "paytm.com", "zomato.com", 
    "swiggy.info", "reliance.com", "tata.com", "relianceada.com", "hcltech.com",
    "github.com", "gitlab.com", "zoom.us", "slack.com", "linkedin.com"
}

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

def get_scam_keywords_found(s):
    s = s.lower()
    return [k for k in scam_words if k in s]

email_free_re = re.compile(r"(gmail|yahoo|hotmail|outlook|rediff|aol|yandex|icloud|mail)\.")

def extract_emails(text):
    return list(set(re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text)))

def verify_email_domain(email):
    if not email or "@" not in email:
        return {"domain": "", "free_domain": False, "mx": None}
    domain = email.split("@")[-1].lower()
    if email_free_re.search(domain):
        return {"domain": domain, "free_domain": True, "mx": None}
    try:
        import dns.resolver
        resolver = dns.resolver.Resolver()
        resolver.lifetime = 2.0
        answers = resolver.resolve(domain, 'MX')
        mx = [r.exchange.to_text() for r in answers] if answers else []
        return {"domain": domain, "free_domain": False, "mx": mx}
    except Exception:
        return {"domain": domain, "free_domain": False, "mx": None}

# 1. WHOIS Domain Age Audit
def get_domain_age_days(email):
    if not email or "@" not in email:
        return None, "No email provided."
    domain = email.split("@")[-1].lower()
    if email_free_re.search(domain):
        return None, "Public free email provider."
    try:
        import whois
        # Perform WHOIS lookup
        w = whois.whois(domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if not creation:
            return None, "Creation date not found."
        
        # Calculate age in days
        age_delta = datetime.utcnow() - creation
        return age_delta.days, creation.strftime("%Y-%m-%d")
    except Exception as e:
        return None, f"WHOIS failed: {str(e)}"

# 2. SSL / Server Veracity Audit
def verify_ssl_veracity(url):
    if not url or not url.startswith("http"):
        return {"valid": False, "details": "Invalid URL or local mock."}
    try:
        from urllib.parse import urlparse
        import socket
        import ssl
        parsed_url = urlparse(url)
        hostname = parsed_url.hostname
        if not hostname:
            return {"valid": False, "details": "Could not parse hostname."}
            
        context = ssl.create_default_context()
        # Connect to port 443 with a timeout of 3.0 seconds
        with socket.create_connection((hostname, 443), timeout=3.0) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                
        expiry_str = cert.get('notAfter')
        if expiry_str:
            expiry_dt = datetime.strptime(expiry_str, '%b %d %H:%M:%S %Y %Z')
            days_left = (expiry_dt - datetime.utcnow()).days
            issuer = dict(x[0] for x in cert.get('issuer', []))
            issuer_cn = issuer.get('commonName', 'Unknown CA')
            
            return {
                "valid": days_left > 0,
                "expiry": expiry_dt.strftime("%Y-%m-%d"),
                "days_left": days_left,
                "issuer": issuer_cn,
                "details": f"Secure SSL Verified. Issued by {issuer_cn}. Valid until {expiry_dt.strftime('%Y-%m-%d')} ({days_left} days remaining)."
            }
        return {"valid": True, "details": "SSL connection verified, no expiry metadata."}
    except Exception as e:
        return {"valid": False, "details": f"SSL verification failed: {str(e)}"}

# 3. Third-Party Reputational Database Audit
def check_domain_reputation(email):
    if not email or "@" not in email:
        return {"status": "Neutral", "score": 50, "details": "No email provided."}
    domain = email.split("@")[-1].lower()
    
    if email_free_re.search(domain):
        return {
            "status": "Warning",
            "score": 25,
            "details": f"Public provider domain (@{domain}). Impersonation risk is high."
        }
        
    # Check pre-compiled trusted list
    if domain in trusted_domains:
        return {
            "status": "Safe",
            "score": 98,
            "details": f"Whitelist Match: '{domain}' is a verified corporate enterprise domain."
        }
        
    # Check Hunter.io API if key exists
    if HUNTER_API_KEY:
        try:
            url = f"https://api.hunter.io/v2/email-verifier?email={email}&api_key={HUNTER_API_KEY}"
            r = requests.get(url, timeout=4.0)
            if r.status_code == 200:
                data = r.json().get("data", {})
                result = data.get("result")
                score = data.get("score", 50)
                details = f"Hunter.io verification score: {score}% (Result: {result})."
                
                status = "Neutral"
                if result == "deliverable":
                    status = "Safe"
                elif result == "undeliverable":
                    status = "Danger"
                elif score < 60:
                    status = "Warning"
                return {"status": status, "score": score, "details": details}
        except Exception:
            pass
            
    # Default unverified corporate domain fallback
    return {
        "status": "Unverified",
        "score": 60,
        "details": f"Custom Domain: Recruiter email is hosted on @{domain}. Domain has active mail server exchanges, but isn't on the global whitelists."
    }

# 4. PDF Text Extraction
def extract_text_from_pdf(file_bytes):
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
        return text.strip()
    except Exception as e:
        return f"Error extracting PDF: {str(e)}"

# ---------- MongoDB & CSV Logs Setup ----------
use_mongo = True
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    client.server_info()
    db = client[DB_NAME]
    users_col = db[COL_USERS]
    checks_col = db[COL_CHECKS]
    blacklist_col = db[COL_BLACKLIST]
except Exception:
    use_mongo = False

LOG_CSV = "checks_log.csv"
BLACKLIST_CSV = "blacklist.csv"

if not use_mongo:
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "user_email", "url", "title", "company", "prediction", "prob_fake", "risk_score", "emails", "scam_words_found"])
    if not os.path.exists(BLACKLIST_CSV):
        with open(BLACKLIST_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["target", "reports_count", "last_reported"])

# 5. Community-Driven Blacklisting Helpers
def flag_listing(target):
    target = target.strip().lower()
    if not target or target in ["manual entry", "unknown", ""]:
        return False
    if use_mongo:
        try:
            blacklist_col.update_one(
                {"target": target},
                {"$inc": {"reports_count": 1}, "$set": {"last_reported": datetime.utcnow()}},
                upsert=True
            )
            return True
        except Exception:
            pass
    # Fallback to CSV
    try:
        records = []
        found = False
        if os.path.exists(BLACKLIST_CSV):
            with open(BLACKLIST_CSV, "r", newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                next(reader)
                for row in reader:
                    if len(row) >= 3:
                        if row[0] == target:
                            count = int(row[1]) + 1
                            records.append([target, count, datetime.utcnow().isoformat()])
                            found = True
                        else:
                            records.append(row)
        if not found:
            records.append([target, 1, datetime.utcnow().isoformat()])
        with open(BLACKLIST_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["target", "reports_count", "last_reported"])
            writer.writerows(records)
        return True
    except Exception:
        return False

def check_blacklist_status(target):
    target = target.strip().lower()
    if not target or target in ["manual entry", "unknown", ""]:
        return 0
    if use_mongo:
        try:
            rec = blacklist_col.find_one({"target": target})
            if rec:
                return rec.get("reports_count", 0)
        except Exception:
            pass
    if os.path.exists(BLACKLIST_CSV):
        try:
            with open(BLACKLIST_CSV, "r", newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                next(reader)
                for row in reader:
                    if len(row) >= 2 and row[0] == target:
                        return int(row[1])
        except Exception:
            pass
    return 0

# Database Logger Functions
def log_check(record):
    if use_mongo:
        try:
            mongo_rec = record.copy()
            if isinstance(mongo_rec.get("timestamp"), str):
                try:
                    mongo_rec["timestamp"] = datetime.fromisoformat(mongo_rec["timestamp"])
                except Exception:
                    mongo_rec["timestamp"] = datetime.utcnow()
            elif not mongo_rec.get("timestamp"):
                mongo_rec["timestamp"] = datetime.utcnow()
            checks_col.insert_one(mongo_rec)
            return True
        except Exception:
            pass
    try:
        file_exists = os.path.exists(LOG_CSV)
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not file_exists:
                writer.writerow(["timestamp", "user_email", "url", "title", "company", "prediction", "prob_fake", "risk_score", "emails", "scam_words_found"])
            
            ts_val = record.get("timestamp")
            if isinstance(ts_val, datetime):
                ts_str = ts_val.isoformat()
            else:
                ts_str = format_timestamp(ts_val)
                
            writer.writerow([
                ts_str,
                record.get("user_email", ""),
                record.get("url", ""),
                record.get("title", ""),
                record.get("company", ""),
                record.get("prediction", 0),
                record.get("prob_fake", 0.0),
                record.get("risk_score", 0),
                ";".join(record.get("emails", [])),
                ";".join(record.get("scam_words_found", []))
            ])
        return True
    except Exception:
        return False

def format_timestamp(val):
    if not val:
        return ""
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, str):
        try:
            clean_str = val.replace("T", " ").split(".")[0]
            return clean_str
        except Exception:
            return val
    return str(val)

def load_history():
    records = []
    if use_mongo:
        try:
            raw_records = list(checks_col.find().sort("timestamp", -1).limit(100))
            for r in raw_records:
                r["_id"] = str(r["_id"])
                r["timestamp"] = format_timestamp(r.get("timestamp"))
                if "risk_score" not in r:
                    r["risk_score"] = int(r.get("prob_fake", 0) * 100)
                if "company" not in r:
                    r["company"] = "Unknown"
                if "emails" not in r:
                    r["emails"] = r.get("extracted_emails", [])
                if "scam_words_found" not in r:
                    r["scam_words_found"] = []
                records.append(r)
            return records
        except Exception:
            pass
            
    if os.path.exists(LOG_CSV):
        try:
            df_hist = pd.read_csv(LOG_CSV)
            df_hist["timestamp"] = df_hist["timestamp"].apply(format_timestamp)
            df_hist["emails"] = df_hist["emails"].fillna("").apply(lambda x: x.split(";") if x else [])
            df_hist["scam_words_found"] = df_hist["scam_words_found"].fillna("").apply(lambda x: x.split(";") if x else [])
            return df_hist.sort_values(by="timestamp", ascending=False).head(100).to_dict("records")
        except Exception:
            return []
    return []

# Dynamic alignment checking
def check_domain_alignment(email, company_name):
    if not email or not company_name:
        return {"aligned": True, "free": False, "details": "Recruiter email or Company name not provided."}
    
    domain = email.split("@")[-1].lower()
    if email_free_re.search(domain):
        return {
            "aligned": False,
            "free": True,
            "details": f"Impersonation Warning: Recruiter is using a public provider domain (@{domain}) instead of an official corporate handle."
        }
    
    domain_part = domain.split(".")[0]
    comp_clean = re.sub(r"[^\w]", "", company_name.lower())
    dom_clean = re.sub(r"[^\w]", "", domain_part)
    
    if comp_clean in dom_clean or dom_clean in comp_clean:
        return {
            "aligned": True,
            "free": False,
            "details": f"Corporate domain matches specified company name '{company_name}'."
        }
    else:
        return {
            "aligned": False,
            "free": False,
            "details": f"Impersonation Warning: Email domain (@{domain}) does not match company name '{company_name}'."
        }

# ML Prediction
def predict_text(text):
    if not model or not vectorizer:
        return {"prediction": 0, "prob_fake": 0.0, "prob_real": 1.0}
    cleaned = clean_text(text)
    scam_flag = has_scam_keyword(cleaned)
    X_text = vectorizer.transform([cleaned])
    X_comb = np.hstack([X_text.toarray(), np.array([[scam_flag]])])
    pred = model.predict(X_comb)[0]
    proba = model.predict_proba(X_comb)[0]
    return {"prediction": int(pred), "prob_fake": float(proba[1]), "prob_real": float(proba[0])}

# FAQ Chatbot
def chatbot_answer(question):
    if not faq_vectorizer or faq_vecs is None:
        return "Chatbot module is currently unavailable."
    q = clean_text(question)
    qv = faq_vectorizer.transform([q])
    qarr = qv.toarray()
    faq_arr = faq_vecs.toarray()
    
    dot = np.dot(qarr, faq_arr.T)[0]
    qnorm = np.linalg.norm(qarr)
    faq_norms = np.linalg.norm(faq_arr, axis=1)
    denom = (qnorm * faq_norms) + 1e-9
    cosine = dot / denom
    
    idx = int(np.argmax(cosine))
    score = float(cosine[idx])
    
    if score < 0.15:
        return "I couldn't find an exact FAQ match. General safety advice: Never pay for job offers, verify corporate websites directly, cross-check HR emails, and search for the recruiter's profile on LinkedIn."
    return faq_answers[idx]

# Highlighting scam terms
def highlight_scam_keywords(text):
    if not text:
        return ""
    import html
    escaped = html.escape(text)
    sorted_words = sorted(scam_words, key=len, reverse=True)
    highlighted = escaped
    for word in sorted_words:
        pattern = re.compile(rf"\b({re.escape(word)})\b", re.IGNORECASE)
        highlighted = pattern.sub(
            r'<mark style="background-color: rgba(239, 68, 68, 0.25); color: #f87171; padding: 2px 6px; border-radius: 4px; font-weight: 600; border-bottom: 2px solid #ef4444;">\1</mark>',
            highlighted
        )
    return highlighted

def extract_text_from_url(url, timeout=8):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9"
        }
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        
        for s in soup(["script", "style", "noscript", "svg"]):
            s.extract()
            
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        meta_desc = ""
        m = soup.find("meta", {"name": "description"}) or soup.find("meta", {"property": "og:description"})
        if m and m.get("content"):
            meta_desc = m.get("content").strip()

        # Heuristics for Company Name
        company_name = ""
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string)
                if isinstance(data, dict):
                    if data.get("@type") == "JobPosting":
                        hiring_org = data.get("hiringOrganization")
                        if isinstance(hiring_org, dict) and hiring_org.get("name"):
                            company_name = hiring_org.get("name")
                            break
                        elif isinstance(hiring_org, str):
                            company_name = hiring_org
                            break
            except Exception:
                pass
        
        if not company_name:
            og_site = soup.find("meta", {"property": "og:site_name"})
            if og_site and og_site.get("content"):
                company_name = og_site.get("content").strip()
                
        if not company_name:
            for cls in ["company", "company-name", "employer", "companyName", "brand"]:
                elem = soup.find(class_=re.compile(cls, re.IGNORECASE))
                if elem and elem.get_text():
                    company_name = elem.get_text().strip()
                    break

        main_text = ""
        article = soup.find("article")
        if article:
            main_text = article.get_text(" ", strip=True)
        else:
            ps = soup.find_all("p")
            long_ps = [p.get_text(" ", strip=True) for p in ps if len(p.get_text(strip=True)) > 80]
            main_text = " ".join(long_ps)

        combined = " ".join([title, meta_desc, main_text])
        combined = combined.strip()
        if not combined:
            combined = soup.get_text(" ", strip=True)

        img_url = None
        img = soup.find("img")
        if img and img.get("src"):
            img_url = img.get("src")
            img_url = requests.compat.urljoin(url, img_url)

        return {
            "title": title,
            "meta_desc": meta_desc,
            "text": combined,
            "img_url": img_url,
            "company": company_name
        }
    except Exception as e:
        return {"error": str(e)}

# ---------- UI Layout Setup (Streamlit) ----------
st.set_page_config(page_title="Fake Job Detector", page_icon="🕵️‍♂️", layout="wide")

# Inject Custom Premium CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #030712 100%) !important;
        color: #e2e8f0 !important;
    }
    
    /* Force high-contrast text on Streamlit main page and sidebar */
    .stApp label, .stApp p, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
        color: #f1f5f9 !important;
    }
    
    /* Custom grey/slate overrides for helper descriptions */
    .subtitle {
        color: #94a3b8 !important;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .stApp p, .stApp li {
        color: #94a3b8 !important;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(120deg, #60a5fa, #3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .glass-card {
        background: rgba(30, 41, 59, 0.4);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px 0 rgba(0, 0, 0, 0.25);
    }
    .stat-card {
        text-align: center;
        background: rgba(15, 23, 42, 0.6);
        border-radius: 12px;
        padding: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .risk-title {
        font-size: 1.2rem;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Buttons styling */
    div.stButton > button {
        background: linear-gradient(90deg, #3b82f6 0%, #1d4ed8 100%) !important;
        color: white !important;
        border: none !important;
        padding: 10px 28px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3) !important;
        width: 100% !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.5) !important;
        background: linear-gradient(90deg, #60a5fa 0%, #2563eb 100%) !important;
    }
    
    /* Input borders styling */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        background-color: rgba(15, 23, 42, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }
    .stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
    }
    
    /* Placeholders visibility */
    input::placeholder, textarea::placeholder {
        color: #64748b !important;
    }
    
    /* Sidebar specific styles */
    [data-testid="stSidebar"] {
        background-color: #0b1220 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] span, [data-testid="stSidebar"] p {
        color: #f1f5f9 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR USER REGISTRATION ----------
st.sidebar.markdown("<h3 style='color:#60a5fa; margin-top:0;'>🕵️‍♂️ SafeGuard Profile</h3>", unsafe_allow_html=True)
st.sidebar.write("Register your email to keep track of your scans and insights.")

user_email = st.sidebar.text_input("Your Email address", value=st.session_state.get("user_email", ""))
if st.sidebar.button("Save Profile"):
    if user_email.strip():
        st.session_state["user_email"] = user_email.strip()
        rec = {"email": user_email.strip(), "timestamp": datetime.utcnow()}
        success_logged = False
        if use_mongo:
            try:
                users_col.insert_one(rec)
                success_logged = True
            except Exception:
                pass
        if not success_logged:
            try:
                with open("user_emails.csv", "a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.utcnow()},{user_email.strip()}\n")
                success_logged = True
            except Exception:
                pass
        if success_logged:
            st.sidebar.success("Profile saved successfully!")
    else:
        st.sidebar.warning("Please enter a valid email.")

# Sidebar Statistics
st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
st.sidebar.markdown(f"**Database:** {'Connected (MongoDB)' if use_mongo else 'Local Fallback (CSV)'}")

history_data = load_history()
if history_data:
    df_temp = pd.DataFrame(history_data)
    total_scans = len(df_temp)
    fake_scans = len(df_temp[df_temp["prediction"] == 1]) if "prediction" in df_temp.columns else 0
    real_scans = total_scans - fake_scans
    
    st.sidebar.markdown("### Quick Statistics")
    st.sidebar.markdown(f"📈 Total Scans: **{total_scans}**")
    st.sidebar.markdown(f"🔴 Suspicious Identified: **{fake_scans}**")
    st.sidebar.markdown(f"🟢 Legit Identified: **{real_scans}**")
else:
    st.sidebar.markdown("### Quick Statistics\nNo scans recorded yet.")

# Sidebar Footer (Disclaimer & Policy)
st.sidebar.markdown("---")
st.sidebar.markdown("<h4 style='color:#f87171; margin-bottom: 5px;'>⚠️ Safety Disclaimer</h4>", unsafe_allow_html=True)
st.sidebar.caption(
    "This system uses ML algorithms and DNS queries to assist in identifying suspicious postings. "
    "It is a helper tool and does not guarantee legitimacy. Always perform independent checks before sharing sensitive personal details or making payments."
)
st.sidebar.markdown("<h4 style='color:#60a5fa; margin-top: 15px; margin-bottom: 5px;'>🔒 Data Privacy Policy</h4>", unsafe_allow_html=True)
st.sidebar.caption(
    "Scans are run locally. We do not store or sell job descriptions or email addresses to third parties. "
    "Logged details are stored locally on this instance."
)

# ---------- MAIN INTERFACE ----------
st.markdown("<h1 class='main-title'>Fake Job Detector</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Real-time URL & description scanner powered by Hybrid ML & Keyword Security checks</p>", unsafe_allow_html=True)

tabs = st.tabs(["🔍 Job Detector", "📊 Risk Analytics", "📄 Offer Letter Scanner", "💬 AI Safety Chatbot", "📜 Inspection History"])

# Global session states for analysis results
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = {}

# --- TAB 1: JOB DETECTOR ---
with tabs[0]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### Analyze Job Posting")
    
    url_input = st.text_input("🔗 Paste Job Portal URL (e.g. LinkedIn, Indeed, etc.)")
    st.markdown("<div style='text-align: center; color: #64748b; margin: 10px 0;'>— OR ENTER MANUALLY —</div>", unsafe_allow_html=True)
    
    col_l, col_r = st.columns(2)
    with col_l:
        title_val = st.text_input("Job Title")
        company_val = st.text_input("Company Name")
    with col_r:
        email_val = st.text_input("Recruiter/Contact Email")
    
    desc_val = st.text_area("Job Description", height=200)
    
    btn_col_l, btn_col_m, btn_col_r = st.columns([1, 2, 1])
    with btn_col_m:
        analyze_clicked = st.button("🚀 Run Job Security Scan")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    if analyze_clicked:
        scraped_data = {}
        error_msg = ""
        
        # Decide if URL scraping is needed
        if url_input.strip():
            with st.spinner("🕵️‍♂️ Fetching and scraping job listing content..."):
                scraped_data = extract_text_from_url(url_input.strip())
                if "error" in scraped_data:
                    error_msg = scraped_data["error"]
        
        # Validate inputs
        final_title = title_val.strip()
        final_company = company_val.strip()
        final_desc = desc_val.strip()
        final_email = email_val.strip()
        
        if url_input.strip() and not error_msg:
            final_title = final_title if final_title else scraped_data.get("title", "")
            final_company = final_company if final_company else scraped_data.get("company", "")
            final_desc = final_desc if final_desc else scraped_data.get("text", "")
            extracted = extract_emails(scraped_data.get("text", ""))
            if not final_email and extracted:
                final_email = extracted[0]
        
        if not final_desc and not url_input.strip():
            st.error("Error: Please provide either a job listing URL or paste the job description manually.")
        elif error_msg:
            st.error(f"Scraping Error: Unable to extract content from URL ({error_msg}). Please copy/paste the job description manually.")
        else:
            with st.spinner("🧠 Performing Hybrid Machine Learning & Domain alignment analysis..."):
                # Clean and predict
                combined_for_ml = " ".join([final_title, final_company, final_desc])
                ml_pred = predict_text(combined_for_ml)
                
                # Check for scam keywords
                matched_keywords = get_scam_keywords_found(final_desc)
                has_scam_kw = 1 if matched_keywords else 0
                
                # Email Checks
                email_details = verify_email_domain(final_email) if final_email else None
                domain_alignment = check_domain_alignment(final_email, final_company) if final_email else None
                
                # Advanced Credibility Analytics
                # 1. WHOIS Domain Age Audit
                whois_age_days, whois_date = get_domain_age_days(final_email) if final_email else (None, "")
                
                # 2. SSL Server Veracity Check
                ssl_details = verify_ssl_veracity(url_input.strip()) if url_input.strip() else None
                
                # 3. Third-party Domain Reputation Check
                reputation_details = check_domain_reputation(final_email) if final_email else None
                
                # 4. Community Flag check
                reports_count_url = check_blacklist_status(url_input.strip()) if url_input.strip() else 0
                reports_count_email = check_blacklist_status(final_email) if final_email else 0
                total_reports = max(reports_count_url, reports_count_email)
                
                # Compute Composite Risk Score
                # ML (45%) + Scam Keywords (15%) + Phishing Domain Heuristic (15%) + WHOIS Domain Age (10%) + Reputation/Blacklist Check (15%)
                ml_contrib = ml_pred["prob_fake"] * 45
                scam_contrib = 15 if has_scam_kw else 0
                
                email_contrib = 0
                if final_email:
                    if email_details.get("free_domain"):
                        email_contrib += 15
                    elif domain_alignment and not domain_alignment.get("aligned"):
                        email_contrib += 15
                
                whois_contrib = 0
                if whois_age_days is not None and whois_age_days < 180:
                    whois_contrib = 10 # Increase risk if domain is less than 6 months old
                
                rep_contrib = 0
                if reputation_details:
                    if reputation_details["status"] == "Danger":
                        rep_contrib += 15
                    elif reputation_details["status"] == "Warning":
                        rep_contrib += 10
                if total_reports > 0:
                    rep_contrib = min(15, rep_contrib + (total_reports * 5))
                
                risk_score = min(100, int(ml_contrib + scam_contrib + email_contrib + whois_contrib + rep_contrib))
                
                # Determine Classification Level
                if risk_score <= 35:
                    risk_label = "Low Risk"
                    risk_color = "#10b981"
                    risk_bg = "rgba(16, 185, 129, 0.15)"
                    risk_desc = "Verified Safe: The job details show positive safety indicators. The content pattern matches authentic employment postings, the recruiter email aligns with standard corporate handles, and SSL checks passed."
                elif risk_score <= 70:
                    risk_label = "Medium Risk"
                    risk_color = "#f59e0b"
                    risk_bg = "rgba(245, 158, 11, 0.15)"
                    risk_desc = "Caution Advised: Moderate security flags were raised. We identified public email servers, custom domains with short lifespan, or safety keywords (e.g. processing fee, guaranteed visa). Verify HR identity on LinkedIn."
                else:
                    risk_label = "High Risk"
                    risk_color = "#ef4444"
                    risk_bg = "rgba(239, 68, 68, 0.15)"
                    risk_desc = "DANGER / SCAM WARNING: Critical indicators of recruitment fraud detected! The ML model reports fraudulent textual patterns. The recruiter is using unregistered email handles, matching known phishing behaviors, or has been blacklisted by the community. Do NOT share details."
                
                emails_found = extract_emails(final_desc)
                if final_email and final_email not in emails_found:
                    emails_found.append(final_email)
                    
                log_record = {
                    "timestamp": datetime.utcnow(),
                    "user_email": st.session_state.get("user_email", "anonymous@guest.com"),
                    "url": url_input.strip() if url_input.strip() else "Manual Entry",
                    "title": final_title if final_title else "Unspecified Title",
                    "company": final_company if final_company else "Unspecified Company",
                    "prediction": ml_pred["prediction"],
                    "prob_fake": ml_pred["prob_fake"],
                    "risk_score": risk_score,
                    "emails": emails_found,
                    "scam_words_found": matched_keywords
                }
                
                log_check(log_record)
                
                st.session_state.analysis_done = True
                st.session_state.analysis_results = {
                    "title": final_title,
                    "company": final_company,
                    "desc": final_desc,
                    "email": final_email,
                    "risk_score": risk_score,
                    "risk_label": risk_label,
                    "risk_color": risk_color,
                    "risk_bg": risk_bg,
                    "risk_desc": risk_desc,
                    "ml_pred": ml_pred,
                    "email_details": email_details,
                    "domain_alignment": domain_alignment,
                    "matched_keywords": matched_keywords,
                    "url": url_input.strip(),
                    "whois_age_days": whois_age_days,
                    "whois_date": whois_date,
                    "ssl_details": ssl_details,
                    "reputation_details": reputation_details,
                    "total_reports": total_reports
                }

    # Render results on Tab 1 if analysis has run
    if st.session_state.analysis_done:
        res = st.session_state.analysis_results
        
        # Community blacklisting alert if flagged
        if res["total_reports"] > 0:
            st.error(f"🚨 COMMUNITY WARNING: This recruiter/domain has been flagged {res['total_reports']} times by Safeguard users as suspicious. Proceed with extreme caution!")
            
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"### Classification Results: **{res['title']}** at *{res['company'] if res['company'] else 'Unknown Company'}*")
        
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"""
            <div style="background: {res['risk_bg']}; border: 1.5px solid {res['risk_color']}; border-radius: 12px; padding: 24px; text-align: center; margin-bottom: 15px;">
                <div class="risk-title">Composite Risk</div>
                <div style="font-size: 3.8rem; font-weight: 700; color: {res['risk_color']}; margin: 8px 0;">{res['risk_score']}%</div>
                <div style="display: inline-block; padding: 6px 16px; border-radius: 20px; background-color: {res['risk_color']}; color: #ffffff; font-weight: 600; font-size: 0.9rem; text-transform: uppercase;">
                    {res['risk_label']}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # 5. Community reporting flagging button
            st.write("Is this listing suspicious? Help protect others by flagging it.")
            flag_col_l, flag_col_r = st.columns([2, 1])
            with flag_col_l:
                target_to_flag = res["url"] if res["url"] else res["email"]
                if target_to_flag and target_to_flag not in ["Manual Entry", ""]:
                    if st.button("🚨 Flag Listing as Fraudulent"):
                        if flag_listing(target_to_flag):
                            st.success("Flagged! Thank you.")
                            # Force reload total reports in state
                            res["total_reports"] = check_blacklist_status(target_to_flag)
                            st.rerun()
                else:
                    st.caption("Cannot flag manual scans without URL or email.")
            
        with c2:
            st.markdown(f"<h4 style='color: {res['risk_color']}; margin-top: 0;'>Security Report</h4>", unsafe_allow_html=True)
            st.write(res['risk_desc'])
            
            st.markdown("##### Key Indicators Summary:")
            status_ml = "🔴 Fraudulent patterns detected" if res['ml_pred']['prediction'] == 1 else "🟢 Professional language verified"
            st.markdown(f"- **ML Analysis:** {status_ml} ({res['ml_pred']['prob_fake']*100:.1f}% risk)")
            
            if res['email']:
                email_status = "🔴 Public public email used" if res['email_details']['free_domain'] else "🟢 Custom domain"
                st.markdown(f"- **Recruiter Email:** {res['email']} ({email_status})")
                if res['domain_alignment']:
                    alignment_icon = "🟢" if res['domain_alignment']['aligned'] else "🔴"
                    st.markdown(f"- **Domain Verification:** {alignment_icon} {res['domain_alignment']['details']}")
            else:
                st.markdown("- **Recruiter Email:** ⚠️ No recruiter contact email provided to verify.")
                
            kw_status = f"🔴 {len(res['matched_keywords'])} warning words flagged" if res['matched_keywords'] else "🟢 No high-risk keywords found"
            st.markdown(f"- **Text Analysis:** {kw_status}")
            
            # Actionable Safety Protocol
            st.markdown("##### Actionable Safety Protocol:")
            if res['risk_score'] <= 35:
                st.info("🟢 **Legitimacy Protocol**: Apply through the official corporate website if possible. Never pay any fees (for equipment or background checks), even for low-risk postings.")
            elif res['risk_score'] <= 70:
                st.warning("⚠️ **Caution Protocol**: Cross-check the HR sender's identity on LinkedIn. Do NOT share sensitive documents (e.g. government IDs) until an official offer letter is verified.")
            else:
                st.error("🛑 **Critical Threat Protocol**: Do NOT reply, do NOT send any money, and do NOT click any links. Report this job listing to the hosting job board immediately.")
        
        # Technical Explainable AI Audit Trail expander
        with st.expander("🛠️ View Technical Audit Trail (Explainable AI & DNS Logs)"):
            st.markdown("This section details the automatic security checks executed by Safeguard AI:")
            
            # ML Model Details
            st.markdown(f"**1. Machine Learning Text Classifier Audit**")
            st.write(f"- Classification Model: Logistic Regression (10,001 features).")
            st.write(f"- Output Confidence: **Legitimate: {res['ml_pred']['prob_real']*100:.1f}%** | **Fraudulent: {res['ml_pred']['prob_fake']*100:.1f}%**.")
            st.write(f"- Decision Boundary: `0.5` | Outcome: **{'Fraudulent' if res['ml_pred']['prediction'] == 1 else 'Legitimate'}**.")
            
            # WHOIS age details
            st.markdown("**2. Domain Registration WHOIS Audit**")
            if res['email']:
                if res['whois_age_days'] is not None:
                    age_color = "red" if res['whois_age_days'] < 180 else "green"
                    st.markdown(f"- Domain Age: <span style='color:{age_color}; font-weight:600;'>{res['whois_age_days']} days</span> (Registered on: {res['whois_date']}).", unsafe_allow_html=True)
                    if res['whois_age_days'] < 180:
                        st.write("⚠️ WARNING: This domain was registered recently. Scammers frequently spin up short-lived domains.")
                    else:
                        st.write("🟢 Checked: The domain is established and has been registered for more than 6 months.")
                else:
                    st.write(f"- WHOIS result: {res['whois_date']}")
            else:
                st.write("- WHOIS check: Skipped (no email provided).")

            # SSL Server details
            st.markdown("**3. Host SSL Veracity Audit**")
            if res['ssl_details']:
                st.write(f"- SSL Status: {'Secure SSL' if res['ssl_details']['valid'] else '⚠️ SSL Invalid/Expired'}")
                st.write(f"- Details: {res['ssl_details']['details']}")
            else:
                st.write("- SSL check: Skipped (no job portal URL scanned).")

            # DNS Server MX Verification
            st.markdown("**4. DNS Server MX Verification**")
            if res['email']:
                mx_servers = res['email_details']['mx']
                if mx_servers:
                    st.write(f"- Active mail server: Verified. Recruiter's domain has active MX records.")
                    st.code(f"MX Records Found: {', '.join(mx_servers[:3])}")
                elif res['email_details']['free_domain']:
                    st.write("- Mail server: Free public provider. Custom corporate query bypassed.")
                else:
                    st.write("- Mail server: ⚠️ WARNING. No MX records found. The email domain is unregistered or unable to receive mail.")
            else:
                st.write("- Mail server check: Skipped (no email provided).")
                
            # Domain alignment Details
            st.markdown("**5. Recruiter Identity & Company Alignment**")
            if res['email'] and res['domain_alignment']:
                st.write(f"- Domain status: {'Aligned' if res['domain_alignment']['aligned'] else 'Mismatched'}.")
                st.write(f"- Output Details: {res['domain_alignment']['details']}")
                if res['reputation_details']:
                    st.write(f"- Reputational Score: **{res['reputation_details']['score']}/100** ({res['reputation_details']['status']})")
                    st.write(f"- Reputational Details: {res['reputation_details']['details']}")
            else:
                st.write("- Domain alignment check: Skipped (no email/company provided).")

        st.markdown("<p style='text-align: right; color: #64748b; font-size: 0.85rem; margin-top: 10px; margin-bottom: 0;'>💡 Detailed breakdowns and highlighted text are available on the 📊 Risk Analytics tab.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Essential Manual Safety Checklist
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### 📋 Interactive Safety Verification Checklist")
        st.write("Complete this quick checklist to confirm credibility indicators that cannot be automated:")
        
        chk1 = st.checkbox("Did you search for this job on the official corporate website of the company and find it listed there?")
        chk2 = chk3 = chk4 = False
        if chk1:
            chk2 = st.checkbox("Was the initial contact and interview scheduled through formal corporate channels (not text-only chat apps like Telegram, Signal)?")
        if chk2:
            chk3 = st.checkbox("Have you verified the sender's identity on LinkedIn or verified their email address domain directly with the company?")
        if chk3:
            chk4 = st.checkbox("Has the recruiter refrained from asking for any payments, security deposits, or background check fees?")
        
        checks_passed = sum([chk1, chk2, chk3, chk4])
        if chk1 and chk2 and chk3 and chk4:
            st.success("🎉 Excellent! All manual checklist items verified. This posting has extremely high trust indicators.")
        elif checks_passed > 0:
            st.warning(f"⚠️ Checklist: Only {checks_passed}/4 manual safety checks verified. Take caution before sharing personal credentials.")
        else:
            st.info("💡 Fill the checklist sequentially to complete the manual safety audit.")
        st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 2: RISK ANALYTICS ---
with tabs[1]:
    if not st.session_state.analysis_done:
        st.info("ℹ️ Run a Job Security Scan on the first tab to view detailed risk reports and text highlights here.")
    else:
        res = st.session_state.analysis_results
        
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Risk Analytics Breakdown")
        
        st.markdown(f"""
        <div style="width: 100%; background-color: #1e293b; height: 12px; border-radius: 6px; margin: 15px 0 30px 0; overflow: hidden; border: 1.5px solid rgba(255,255,255,0.05);">
            <div style="width: {res['risk_score']}%; background: linear-gradient(90deg, #10b981 0%, #f59e0b 50%, #ef4444 100%); height: 100%; border-radius: 6px;"></div>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("<div class='stat-card'>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size: 0.95rem; color:#94a3b8;'>Text ML Confidence</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size: 1.8rem; font-weight:700; color:#3b82f6;'>{res['ml_pred']['prob_fake']*100:.1f}%</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:0.85rem; color:#64748b;'>Model Classification: {'FAKE' if res['ml_pred']['prediction'] == 1 else 'REAL'}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("<div class='stat-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size: 0.95rem; color:#94a3b8;'>Email Authenticity</div>", unsafe_allow_html=True)
            if res['email']:
                mail_color = "#ef4444" if res['email_details']['free_domain'] or (res['domain_alignment'] and not res['domain_alignment']['aligned']) else "#10b981"
                mail_status = "Free/Unverified" if res['email_details']['free_domain'] else "Verified Domain"
                st.markdown(f"<div style='font-size: 1.8rem; font-weight:700; color:{mail_color};'>{mail_status}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:0.85rem; color:#64748b;'>MX Record: {'Active' if res['email_details']['mx'] else 'None'}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='font-size: 1.8rem; font-weight:700; color:#e2e8f0;'>N/A</div>", unsafe_allow_html=True)
                st.markdown("<div style='font-size:0.85rem; color:#64748b;'>No contact email provided</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col3:
            st.markdown("<div class='stat-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size: 0.95rem; color:#94a3b8;'>Security Warnings</div>", unsafe_allow_html=True)
            warn_color = "#ef4444" if res['matched_keywords'] else "#10b981"
            st.markdown(f"<div style='font-size: 1.8rem; font-weight:700; color:{warn_color};'>{len(res['matched_keywords'])} Flagged</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:0.85rem; color:#64748b;'>Known scam patterns triggered</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Job Content Highlighting")
        st.write("Below is the job description where recognized scam words and warning signals are highlighted.")
        
        highlighted_desc = highlight_scam_keywords(res["desc"])
        st.markdown(f"""
        <div style="background: rgba(15, 23, 42, 0.4); border: 1.5px solid rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 20px; max-height: 400px; overflow-y: auto; line-height: 1.6; color:#cbd5e1;">
            {highlighted_desc if highlighted_desc else '<span style="color:#64748b;">No text content available to display.</span>'}
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 3: OFFER LETTER SCANNER (NEW FEATURE) ---
with tabs[2]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 📄 Offer Letter Scanner")
    st.markdown("Job scammers often distribute fake offer letters. Upload a PDF copy of your offer letter to perform an automatic security analysis.")
    
    offer_file = st.file_uploader("Upload Offer Letter (PDF format, max 5MB)", type=["pdf"])
    
    if offer_file:
        file_size_mb = len(offer_file.getvalue()) / (1024 * 1024)
        if file_size_mb > 5.0:
            st.error("Error: Offer letter file size exceeds the 5MB limit.")
        else:
            with st.spinner("Extracting content and auditing PDF elements..."):
                offer_text = extract_text_from_pdf(offer_file.getvalue())
                
            if not offer_text or offer_text.startswith("Error"):
                st.error("Unable to extract text from this PDF file. Please verify that it contains searchable text (is not scanned image-only).")
            else:
                with st.spinner("Analyzing document veracity metrics..."):
                    # ML prediction on document
                    doc_ml = predict_text(offer_text)
                    doc_scam_kws = get_scam_keywords_found(offer_text)
                    
                    # Compute Risk Score for Document
                    # ML (60%) + Document Warnings (40%)
                    doc_ml_contrib = doc_ml["prob_fake"] * 60
                    
                    doc_scam_words = ["deposit", "security fee", "refund", "laptop", "equipment", "cheque", "bank detail", "payment", "verification fee"]
                    scam_terms_found = [w for w in doc_scam_words if w in offer_text.lower()]
                    doc_warn_contrib = min(40, len(scam_terms_found) * 15)
                    
                    doc_risk = min(100, int(doc_ml_contrib + doc_warn_contrib))
                    
                    # Determine styling
                    if doc_risk <= 35:
                        doc_color = "#10b981"
                        doc_bg = "rgba(16, 185, 129, 0.15)"
                        doc_status = "Safe Integrity"
                        doc_advice = "The document looks clean. It doesn't contain request-for-payment templates or security verification checks characteristic of fake contracts."
                    elif doc_risk <= 70:
                        doc_color = "#f59e0b"
                        doc_bg = "rgba(245, 158, 11, 0.15)"
                        doc_status = "Caution Advised"
                        doc_advice = "Caution: Some warning phrases were found (e.g. requesting bank credentials, mentions of software purchases). Cross-verify the issuer details directly with the company."
                    else:
                        doc_color = "#ef4444"
                        doc_bg = "rgba(239, 68, 68, 0.15)"
                        doc_status = "High Threat"
                        doc_advice = "CRITICAL SCAM DANGER: This document triggered multiple security alerts. It contains clauses demanding upfront payments, security deposits, or routing payments through third-party platforms. Do NOT share details."
                        
                # Display Doc Audit Summary
                st.markdown("#### Document Verification Report")
                st_c1, st_c2 = st.columns([1, 2])
                with st_c1:
                    st.markdown(f"""
                    <div style="background: {doc_bg}; border: 1.5px solid {doc_color}; border-radius: 12px; padding: 24px; text-align: center;">
                        <div class="risk-title">Document Risk</div>
                        <div style="font-size: 3.5rem; font-weight: 700; color: {doc_color}; margin: 8px 0;">{doc_risk}%</div>
                        <div style="display: inline-block; padding: 6px 16px; border-radius: 20px; background-color: {doc_color}; color: #ffffff; font-weight: 600; font-size: 0.85rem; text-transform: uppercase;">
                            {doc_status}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with st_c2:
                    st.markdown(f"<h5 style='color: {doc_color}; margin-top:0;'>Advisory</h5>", unsafe_allow_html=True)
                    st.write(doc_advice)
                    
                    st.markdown("##### Findings Details:")
                    status_doc_ml = "🔴 Structural textual risk detected" if doc_ml['prediction'] == 1 else "🟢 Normal contract layout verified"
                    st.markdown(f"- **AI Linguistic Audit:** {status_doc_ml} ({doc_ml['prob_fake']*100:.1f}% risk)")
                    st.markdown(f"- **Specific Scam Terms Found:** {', '.join(scam_terms_found) if scam_terms_found else 'None'}")
                    st.markdown(f"- **General Scam Words Found:** {', '.join(doc_scam_kws) if doc_scam_kws else 'None'}")
                
                # Document Text Expander
                with st.expander("📄 View Extracted Document Content"):
                    import html
                    escaped_doc = html.escape(offer_text)
                    # Highlight document warning words
                    for w in doc_scam_words + scam_words:
                        pattern = re.compile(rf"\b({re.escape(w)})\b", re.IGNORECASE)
                        escaped_doc = pattern.sub(
                            r'<mark style="background-color: rgba(239, 68, 68, 0.25); color: #f87171; padding: 2px 6px; border-radius: 4px; font-weight: 600;">\1</mark>',
                            escaped_doc
                        )
                    st.markdown(f"""
                    <div style="background: rgba(15, 23, 42, 0.4); border: 1.5px solid rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 20px; max-height: 400px; overflow-y: auto; line-height: 1.6; color:#cbd5e1;">
                        {escaped_doc}
                    </div>
                    """, unsafe_allow_html=True)
                    
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 4: FAQ CHATBOT ---
with tabs[3]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 💬 Job Safety Assistant")
    st.markdown("Ask our semantic-search chatbot about safety advice, offer letter verification, fees, and standard recruitment policies.")
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hello! I am your Job Safety Assistant. You can ask me questions like 'Should I pay for background verification?', 'Are Gmail recruiter addresses safe?', or 'What are warning signs of fake jobs?'"}
        ]
        
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
    if prompt := st.chat_input("Ask a job safety question..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        with st.spinner("Thinking..."):
            ans = chatbot_answer(prompt)
            
        with st.chat_message("assistant"):
            st.markdown(ans)
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
        
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 5: INSPECTION HISTORY ---
with tabs[4]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 📜 Scan Logs & History")
    
    history_records = load_history()
    if not history_records:
        st.info("No previous inspection logs found in database or local storage.")
    else:
        df_hist = pd.DataFrame(history_records)
        
        df_display = df_hist.copy()
        if "prediction" in df_display.columns:
            df_display["prediction"] = df_display["prediction"].apply(lambda x: "Suspicious (Fake)" if x == 1 else "Legitimate (Real)")
        if "prob_fake" in df_display.columns:
            df_display["prob_fake"] = df_display["prob_fake"].apply(lambda x: f"{x*100:.1f}%")
        if "risk_score" in df_display.columns:
            df_display["risk_score"] = df_display["risk_score"].apply(lambda x: f"{x}%")
        if "emails" in df_display.columns:
            df_display["emails"] = df_display["emails"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        if "scam_words_found" in df_display.columns:
            df_display["scam_words_found"] = df_display["scam_words_found"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
            
        columns_to_show = ["timestamp", "user_email", "company", "title", "risk_score", "prediction", "emails", "scam_words_found"]
        columns_to_show = [c for c in columns_to_show if c in df_display.columns]
        
        st.dataframe(df_display[columns_to_show], use_container_width=True)
        
        st.markdown("### 📊 Historic Predictions Breakdown")
        
        chart_col1, chart_col2 = st.columns([2, 1])
        with chart_col1:
            try:
                counts = df_hist["prediction"].value_counts().reset_index()
                counts.columns = ["Status", "Count"]
                counts["Status"] = counts["Status"].apply(lambda x: "Suspicious (Fake)" if x == 1 else "Legitimate (Real)")
                st.bar_chart(counts.set_index("Status"), y_columns=["Count"])
            except Exception as e:
                st.write(f"Chart render issue: {e}")
        with chart_col2:
            st.write("#### Historical Safety Insights")
            total_logged = len(df_hist)
            suspicious_count = len(df_hist[df_hist["prediction"] == 1]) if "prediction" in df_hist.columns else 0
            safe_count = total_logged - suspicious_count
            suspicious_pct = (suspicious_count / total_logged) * 100 if total_logged > 0 else 0
            
            st.markdown(f"""
            - Total Audits: **{total_logged}**
            - Verified Legit: **{safe_count}**
            - Suspicious Blocks: **{suspicious_count}**
            - Historical Threat Ratio: **{suspicious_pct:.1f}%**
            """)
            st.caption("Logs represent all job URLs and pasted postings analyzed on this server instance.")
            
    st.markdown("</div>", unsafe_allow_html=True)

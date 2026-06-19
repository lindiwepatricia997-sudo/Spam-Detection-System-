import streamlit as st
import joblib
import numpy as np
import re
from PIL import Image
import PyPDF2
import pytesseract

# -----------------------------
# 🔥 OCR CONFIG (IMPORTANT FIX)
# -----------------------------
# Since your CMD shows tesseract works, we use system PATH version
pytesseract.pytesseract.tesseract_cmd = "tesseract"

# -----------------------------
# LOAD MODEL + VECTORIZER
# -----------------------------
model = joblib.load("scam_detector_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
def extract_url_features(text):

    urls = re.findall(r'(https?://\S+)', text)
    url = urls[0] if urls else ""

    features = [
        len(url),
        url.count("."),
        url.count("-"),
        url.count("/"),
        int("https" in url),
        int("login" in url),
        int("verify" in url),
        int("secure" in url),
        int("account" in url),
        int("update" in url),
        int("bank" in url),
        int("confirm" in url),
        int("free" in url)
    ]

    return np.array(features).reshape(1, -1)

# -----------------------------
# TEXT EXTRACTION
# -----------------------------
def extract_pdf_text(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

def extract_image_text(image):
    try:
        return pytesseract.image_to_string(image)
    except Exception as e:
        return f"OCR Error: {e}"

# -----------------------------
# SESSION STATE
# -----------------------------
if "step" not in st.session_state:
    st.session_state.step = 1

if "input_type" not in st.session_state:
    st.session_state.input_type = None

if "text_data" not in st.session_state:
    st.session_state.text_data = ""

# -----------------------------
# UI STYLE
# -----------------------------
st.set_page_config(page_title="AI Scam Detector", layout="centered")

st.markdown("""
<style>
.main-title {
    font-size:40px;
    color:#2E86C1;
    text-align:center;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# STEP 1
# -----------------------------
if st.session_state.step == 1:

    st.markdown('<div class="main-title">🛡 AI Scam Detection System</div>', unsafe_allow_html=True)

    st.write("""
Detect:
✔ Scam messages  
✔ Phishing links  
✔ Fake emails  
✔ Fraud documents  
""")

    if st.button("Start ➜"):
        st.session_state.step = 2
        st.rerun()

# -----------------------------
# STEP 2
# -----------------------------
elif st.session_state.step == 2:

    st.title("Choose Input Type")

    st.session_state.input_type = st.radio(
        "Select input:",
        ["Text / Email / Message", "PDF Document", "Image Screenshot"]
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Next ➜"):
            st.session_state.step = 3
            st.rerun()

    with col2:
        if st.button("⬅ Back"):
            st.session_state.step = 1
            st.rerun()

# -----------------------------
# STEP 3
# -----------------------------
elif st.session_state.step == 3:

    st.title("Provide Content")

    text_data = ""

    if st.session_state.input_type == "Text / Email / Message":
        text_data = st.text_area("Paste message", height=200)

    elif st.session_state.input_type == "PDF Document":
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded:
            text_data = extract_pdf_text(uploaded)

    elif st.session_state.input_type == "Image Screenshot":
        uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
        if uploaded:
            image = Image.open(uploaded)
            st.image(image)
            text_data = extract_image_text(image)

    if st.button("Analyse 🔎"):

        if not text_data.strip():
            st.warning("Please provide content.")
        else:
            st.session_state.text_data = text_data
            st.session_state.step = 4
            st.rerun()

    if st.button("⬅ Back"):
        st.session_state.step = 2
        st.rerun()

# -----------------------------
# STEP 4 — RESULT
# -----------------------------
elif st.session_state.step == 4:

    st.title("Analysis Result")

    text = st.session_state.text_data.lower()

    # TF-IDF features
    text_features = vectorizer.transform([text]).toarray()

    # URL features
    url_features = extract_url_features(text)

    # Combine features
    final_features = np.hstack((url_features, text_features))

    # Prediction
    model_prob = model.predict_proba(final_features)[0][1]

    # Keyword boost
    suspicious_words = [
        "urgent","verify","account","bank","login","password",
        "click","free","win","prize","confirm","update"
    ]

    found_words = [w for w in suspicious_words if w in text]
    keyword_score = len(found_words) * 0.08

    final_prob = min(model_prob + keyword_score, 1.0)

    # -----------------------------
    # DISPLAY
    # -----------------------------
    st.write("### Confidence Score:", round(final_prob, 3))

    if final_prob < 0.3:
        st.success("✅ SAFE")
        label = "SAFE"

    elif final_prob < 0.6:
        st.warning("⚠ SUSPICIOUS")
        label = "SUSPICIOUS"

    else:
        st.error("🚨 SCAM DETECTED")
        label = "SCAM"

    # -----------------------------
    # EXPLANATION
    # -----------------------------
    st.write("---")
    st.subheader("Why this result?")

    if found_words:
        st.write("Suspicious words detected:")
        st.write(", ".join(found_words))

    if label == "SAFE":
        st.info("No strong scam indicators detected.")

    elif label == "SUSPICIOUS":
        st.warning("Some suspicious patterns detected.")

    else:
        st.error("Strong scam indicators detected.")

    # -----------------------------
    # DEBUG
    # -----------------------------
    with st.expander("Technical Details"):
        st.write("Model Score:", round(model_prob, 3))
        st.write("Keyword Score:", round(keyword_score, 3))

    if st.button("Start Again"):
        st.session_state.step = 1
        st.rerun()
# filename: app.py

import streamlit as st
import pickle
import numpy as np

# --- Load Models (Keeping exact paths) ---
with open("naive_bayes_model.pkl", "rb") as file:
    loaded_model_sample_01 = pickle.load(file) 
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# --- Page Configuration ---
st.set_page_config(
    page_title="Spam Detector Pro",
    page_icon="🛡️",
    layout="centered"
)

# --- Custom Styling for a Premium, Rich UI ---
st.markdown("""
    <style>
    /* Global Background Adjustments & Font Settings */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    }
    
    /* Header Card Styling */
    .header-container {
        background: #ffffff;
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-title {
        font-size: 2.75rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    .subtitle {
        font-size: 1.15rem;
        color: #64748b;
        font-weight: 400;
    }
    
    /* Result Cards */
    .result-card-spam {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 6px solid #ef4444;
        padding: 1.5rem;
        border-radius: 12px;
        margin-top: 1rem;
    }
    .result-card-ham {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 6px solid #22c55e;
        padding: 1.5rem;
        border-radius: 12px;
        margin-top: 1rem;
    }
    .result-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .result-title-spam { color: #991b1b; }
    .result-title-ham { color: #166534; }
    
    .result-desc {
        font-size: 0.95rem;
        color: #475569;
    }
    
    /* Custom Styling for standard elements */
    div[data-testid="stForm"] {
        border: none !important;
        padding: 0 !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Session State Management for Clear Action ---
if "email_text" not in st.session_state:
    st.session_state["email_text"] = ""

# --- Header Section ---
st.markdown("""
    <div class="header-container">
        <div class="main-title">🛡️ AI Email Spam Detector</div>
        <div class="subtitle">Secure your inbox using cutting-edge Naive Bayes Algorithm(NAIVE)</div>
    </div>
""", unsafe_allow_html=True)

# --- Input Section (Text or File) ---
st.subheader("📥 Input Your Email")

# File uploader feature
uploaded_file = st.file_uploader(
    "Upload an email file (.txt)", 
    type=["txt"], 
    help="Upload a raw text file of the email content."
)

# Overwrite session state text if a file is uploaded
if uploaded_file is not None:
    try:
        st.session_state["email_text"] = uploaded_file.read().decode("utf-8")
        st.toast("📄 File uploaded successfully!", icon="✅")
    except Exception as e:
        st.error(f"Error reading file: {e}")

# Controlled text area using state key
email = st.text_area(
    "Or paste text manually below:",
    key="email_text",
    height=220,
    placeholder="Paste your email content here to analyze..."
)

# --- Action Buttons Layout ---
col1, col2, _ = st.columns([1.2, 1.2, 2])

with col1:
    predict = st.button("🔍 Analyze Email", type="primary", use_container_width=True)

with col2:
    clear = st.button("🗑️ Clear Dashboard", use_container_width=True)

if clear:
    st.session_state["email_text"] = ""
    st.rerun()

# --- Prediction & Metrics Section ---
if predict:
    if not email.strip():
        st.warning("⚠️ Please enter some email text or upload a file first.")
    else:
        # Transform the input text
        vector = vectorizer.transform([email])
        
        # Predict class
        prediction = loaded_model_sample_01.predict(vector)[0]
        
        # Calculate Confidence Percentage
        try:
            probabilities = loaded_model_sample_01.predict_proba(vector)[0]
            confidence = probabilities[prediction] * 100
        except AttributeError:
            decision_val = loaded_model_sample_01.decision_function(vector)[0]
            confidence = (1 / (1 + np.exp(-abs(decision_val)))) * 100

        st.markdown("---")
        st.markdown("### 📊 Analysis Dashboard")
        
        # Containerized metrics layout
        res_col1, res_col2 = st.columns([2, 1])
        
        with res_col1:
            # Reverted back to 1 = Spam. If your model outputs 1, it's Spam.
            if prediction == 1: 
                st.markdown("""
                    <div class="result-card-spam">
                        <div class="result-title result-title-spam">🚨 SPAM DETECTED</div>
                        <div class="result-desc">This email exhibits high-risk linguistic patterns, suspicious trigger words, or formatting traits common in phishing or unsolicited marketing operations.</div>
                    </div>
                """, unsafe_allow_html=True)
                is_spam = True
            else:
                st.markdown("""
                    <div class="result-card-ham">
                        <div class="result-title result-title-ham">✅ HAM (SAFE)</div>
                        <div class="result-desc">This text exhibits patterns matching legitimate communications. It appears safe to land directly into your primary inbox folder.</div>
                    </div>
                """, unsafe_allow_html=True)
                is_spam = False
                
        with res_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.metric(
                label="Prediction Confidence", 
                value=f"{confidence:.2f}%",
                delta="High Certainty" if confidence > 85 else "Moderate Certainty"
            )

        # Clean structured progress bar container
        st.markdown("<br>", unsafe_allow_html=True)
        progress_color = "#ef4444" if is_spam else "#22c55e"
        
        # Inject custom dynamic color into progress bar
        st.markdown(f"""
            <style>
                div[data-testid="stProgress"] > div > div > div > div {{
                    background-color: {progress_color} !important;
                }}
            </style>
        """, unsafe_allow_html=True)
        
        st.progress(int(confidence))

        # --- Hidden Diagnostic Tool for You ---
        with st.expander("🛠️ Developer Diagnostics (Click to expand)"):
            st.write(f"**Raw Model Output (Integer):** `{prediction}`")
            st.write("If normal emails output `0` and spam outputs `1`, this app configuration is 100% correct.")
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

# ── PAGE CONFIG ──────────────────────────────────────
st.set_page_config(
    page_title="TrustAware Diagnostics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0a0e1a;
        color: #e8edf5;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1e2d45;
    }
    
    /* Cards */
    .custom-card {
        background-color: #111827;
        border: 1px solid #1e2d45;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    /* Prediction result - malignant */
    .result-malignant {
        background-color: rgba(255,107,107,0.1);
        border: 1px solid rgba(255,107,107,0.3);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    
    /* Prediction result - benign */
    .result-benign {
        background-color: rgba(0,201,167,0.1);
        border: 1px solid rgba(0,201,167,0.3);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    
    /* Metric cards */
    .metric-card {
        background-color: #1a2236;
        border: 1px solid #1e2d45;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    /* Warning box */
    .warning-box {
        background-color: rgba(255,209,102,0.08);
        border: 1px solid rgba(255,209,102,0.3);
        border-radius: 8px;
        padding: 1rem;
        color: #ffd166;
    }
    
    /* Title styling */
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #00c9a7;
        margin-bottom: 0;
    }
    
    .sub-title {
        color: #6b7a99;
        font-size: 0.9rem;
        margin-top: 0;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Button styling */
    .stButton > button {
        background-color: #00c9a7;
        color: #0a0e1a;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #00e5c6;
        color: #0a0e1a;
    }
    
    /* Selectbox */
    .stSelectbox > div > div {
        background-color: #1a2236;
        border: 1px solid #1e2d45;
        color: #e8edf5;
    }

    /* Divider */
    hr {
        border-color: #1e2d45;
    }
</style>
""", unsafe_allow_html=True)


# ── LOAD MODEL ───────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)


# ── SIDEBAR ──────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 TrustAware")
    st.markdown("*AI-powered breast cancer detection*")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🏠 Home", "📊 Dataset Detection", "📋 Model Metrics", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Model status
    if model_loaded:
        st.success("✅ Model loaded")
        st.caption(f"Type: {type(model).__name__}")
    else:
        st.error("❌ Model not found")
    
    st.markdown("---")
    st.caption("TrustAware Diagnostics v1.0")
    st.caption("Breast Cancer Detection Portal")


# ════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════
if page == "🏠 Home":
    
    st.markdown("---")
    col1, col2, col3 = st.columns([1,2,1])
    
    with col2:
        st.markdown("""
        <div style='text-align:center; padding: 2rem 0;'>
            <div style='font-size: 4rem;'>🔬</div>
            <h1 style='color: #00c9a7; font-size: 2.5rem; margin: 0.5rem 0;'>TrustAware Diagnostics</h1>
            <p style='color: #6b7a99; font-size: 1rem; margin-bottom: 2rem;'>
                AI-powered breast cancer detection portal
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Feature cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='custom-card'>
            <h3>📊 Dataset Detection</h3>
            <p style='color:#6b7a99;'>Upload a patient CSV file, select a patient and get instant AI diagnosis with confidence scores.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='custom-card'>
            <h3>📋 Model Metrics</h3>
            <p style='color:#6b7a99;'>View accuracy, precision, recall and F1 score of the trained model on your test dataset.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='custom-card'>
            <h3>🛡️ Trust Aware</h3>
            <p style='color:#6b7a99;'>Every prediction comes with a reliability score and warning so clinicians can make informed decisions.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#6b7a99; font-size:0.85rem;'>
        Navigate using the sidebar to get started
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════
# PAGE: DATASET DETECTION
# ════════════════════════════════════════════════════
elif page == "📊 Dataset Detection":
    
    st.markdown("<h2 style='color:#00c9a7;'>📊 Dataset Detection</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#6b7a99;'>Upload your patient CSV and run diagnosis on any record</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    if not model_loaded:
        st.error(f"Model could not be loaded: {model_error}")
        st.stop()
    
    # Upload CSV
    uploaded_file = st.file_uploader(
        "Upload Patient CSV",
        type=["csv"],
        help="CSV must have: Name (col 0), 30 features (cols 1-30), expected_label (col 31)"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, header=0)
            
            # Validate
            if df.shape[1] < 32:
                st.error(f"CSV must have at least 32 columns. Found {df.shape[1]}.")
                st.stop()
            
            st.success(f"✅ {uploaded_file.name} loaded — {len(df)} patients found")
            
            # Patient selector
            patient_names = df.iloc[:, 0].tolist()
            selected = st.selectbox(
                "Select Patient",
                options=range(len(patient_names)),
                format_func=lambda x: patient_names[x]
            )
            
            st.markdown("---")
            
            # Run diagnosis button
            if st.button("🔍 Run Diagnosis"):
                
                row = df.iloc[selected]
                features = row.iloc[1:31].values.astype(float)
                expected_label = int(row.iloc[31])
                
                # Validate features
                if len(features) != 30:
                    st.error("Could not extract 30 features from this row.")
                    st.stop()
                
                if np.isnan(features).any():
                    st.error("Some feature values are missing or not numbers.")
                    st.stop()
                
                # Run prediction with spinner
                with st.spinner("Analysing patient data..."):
                    time.sleep(0.8)  # small delay for effect
                    
                    features_array = features.reshape(1, -1)
                    prediction = int(model.predict(features_array)[0])
                    
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(features_array)[0]
                        confidence = round(float(max(proba)) * 100, 2)
                    else:
                        confidence = 100.0
                    
                    if confidence >= 85:
                        reliability = "High"
                    elif confidence >= 65:
                        reliability = "Medium"
                    else:
                        reliability = "Low"
                    
                    if prediction != expected_label:
                        warning = "⚠️ Prediction does not match expected label. Please review manually."
                    elif confidence < 65:
                        warning = "⚠️ Low confidence score. Consider manual review."
                    else:
                        warning = ""
                
                # ── DISPLAY RESULTS ──────────────────
                st.markdown("### Diagnosis Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.markdown("""
                        <div class='result-malignant'>
                            <h2 style='color:#ff6b6b; margin:0;'>❌ Malignant</h2>
                            <p style='color:#6b7a99; margin:0;'>Cancer detected</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class='result-benign'>
                            <h2 style='color:#00c9a7; margin:0;'>✅ Benign</h2>
                            <p style='color:#6b7a99; margin:0;'>No cancer detected</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    exp_text = "❌ Malignant (1)" if expected_label == 1 else "✅ Benign (0)"
                    match = "✅ Match" if prediction == expected_label else "❌ Mismatch"
                    match_color = "#00c9a7" if prediction == expected_label else "#ff6b6b"
                    
                    st.markdown(f"""
                    <div class='custom-card'>
                        <p style='color:#6b7a99; margin:0; font-size:0.8rem;'>EXPECTED LABEL</p>
                        <p style='margin:0.3rem 0; font-weight:700;'>{exp_text}</p>
                        <p style='color:#6b7a99; margin:0; font-size:0.8rem;'>RESULT</p>
                        <p style='margin:0.3rem 0; color:{match_color}; font-weight:700;'>{match}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Metrics row
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <p style='color:#6b7a99; font-size:0.75rem; margin:0;'>CONFIDENCE</p>
                        <h3 style='color:#00c9a7; margin:0.3rem 0;'>{confidence}%</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    rel_color = "#00c9a7" if reliability == "High" else "#ffd166" if reliability == "Medium" else "#ff6b6b"
                    st.markdown(f"""
                    <div class='metric-card'>
                        <p style='color:#6b7a99; font-size:0.75rem; margin:0;'>RELIABILITY</p>
                        <h3 style='color:{rel_color}; margin:0.3rem 0;'>{reliability}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <p style='color:#6b7a99; font-size:0.75rem; margin:0;'>PATIENT</p>
                        <h3 style='color:#e8edf5; margin:0.3rem 0; font-size:1rem;'>{patient_names[selected]}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Warning
                if warning:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(f"""
                    <div class='warning-box'>{warning}</div>
                    """, unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"Error reading CSV: {str(e)}")


# ════════════════════════════════════════════════════
# PAGE: MODEL METRICS
# ════════════════════════════════════════════════════
elif page == "📋 Model Metrics":
    
    st.markdown("<h2 style='color:#00c9a7;'>📋 Model Performance Metrics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#6b7a99;'>Upload your test CSV to evaluate model performance</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    if not model_loaded:
        st.error("Model could not be loaded.")
        st.stop()
    
    uploaded_file = st.file_uploader(
        "Upload Test CSV to evaluate",
        type=["csv"],
        help="Same format: Name, 30 features, expected_label",
        key="metrics_upload"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, header=0)
            
            if df.shape[1] < 32:
                st.error(f"CSV must have at least 32 columns. Found {df.shape[1]}.")
                st.stop()
            
            X = df.iloc[:, 1:31].values.astype(float)
            y_true = df.iloc[:, 31].values.astype(int)
            
            with st.spinner("Evaluating model..."):
                time.sleep(0.5)
                y_pred = model.predict(X)
            
            acc  = round(accuracy_score(y_true, y_pred) * 100, 2)
            prec = round(precision_score(y_true, y_pred, zero_division=0) * 100, 2)
            rec  = round(recall_score(y_true, y_pred, zero_division=0) * 100, 2)
            f1   = round(f1_score(y_true, y_pred, zero_division=0) * 100, 2)
            
            st.markdown("### Overall Performance")
            
            col1, col2, col3, col4 = st.columns(4)
            
            metrics = [
                ("ACCURACY", acc, "#00c9a7"),
                ("PRECISION", prec, "#6c8ebf"),
                ("RECALL", rec, "#ffd166"),
                ("F1 SCORE", f1, "#ff6b6b"),
            ]
            
            for col, (label, value, color) in zip([col1,col2,col3,col4], metrics):
                with col:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <p style='color:#6b7a99; font-size:0.75rem; margin:0;'>{label}</p>
                        <h2 style='color:{color}; margin:0.3rem 0;'>{value}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("---")
            
            # Confusion Matrix
            st.markdown("### Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)
            
            col1, col2 = st.columns(2)
            with col1:
                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual Benign (0)", "Actual Malignant (1)"],
                    columns=["Predicted Benign (0)", "Predicted Malignant (1)"]
                )
                st.dataframe(cm_df, use_container_width=True)
            
            with col2:
                tn, fp, fn, tp = cm.ravel()
                st.markdown(f"""
                <div class='custom-card'>
                    <p><span style='color:#00c9a7;'>✅ True Positives (TP):</span> {tp} — Correctly identified Malignant</p>
                    <p><span style='color:#00c9a7;'>✅ True Negatives (TN):</span> {tn} — Correctly identified Benign</p>
                    <p><span style='color:#ff6b6b;'>❌ False Positives (FP):</span> {fp} — Benign predicted as Malignant</p>
                    <p><span style='color:#ff6b6b;'>❌ False Negatives (FN):</span> {fn} — Malignant predicted as Benign</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Per patient results table
            st.markdown("### Per Patient Results")
            results_df = df.copy()
            results_df["Predicted"] = y_pred
            results_df["Expected"] = y_true
            results_df["Match"] = results_df["Predicted"] == results_df["Expected"]
            results_df["Match"] = results_df["Match"].map({True: "✅ Correct", False: "❌ Wrong"})
            
            display_df = results_df.iloc[:, [0, -3, -2, -1]]
            display_df.columns = ["Patient", "Predicted", "Expected", "Result"]
            display_df["Predicted"] = display_df["Predicted"].map({1: "Malignant", 0: "Benign"})
            display_df["Expected"] = display_df["Expected"].map({1: "Malignant", 0: "Benign"})
            
            st.dataframe(display_df, use_container_width=True, height=300)
        
        except Exception as e:
            st.error(f"Error: {str(e)}")


# ════════════════════════════════════════════════════
# PAGE: ABOUT
# ════════════════════════════════════════════════════
elif page == "ℹ️ About":
    
    st.markdown("<h2 style='color:#00c9a7;'>ℹ️ About TrustAware Diagnostics</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("""
    <div class='custom-card'>
        <h3>What is TrustAware Diagnostics?</h3>
        <p style='color:#6b7a99;'>
        TrustAware Diagnostics is an AI-powered breast cancer detection portal built as a final year prototype. 
        It uses a trained machine learning model (Random Forest / Logistic Regression) on the Wisconsin Breast Cancer Dataset 
        to classify tumours as Malignant or Benign based on 30 clinical features.
        </p>
    </div>
    
    <div class='custom-card'>
        <h3>How it works</h3>
        <p style='color:#6b7a99;'>
        1. Upload a CSV file with patient records<br>
        2. Select a patient from the dropdown<br>
        3. The model analyses 30 tumour features<br>
        4. Returns prediction with confidence score and reliability rating<br>
        5. Warns clinician if prediction is uncertain or mismatches expected label
        </p>
    </div>
    
    <div class='custom-card'>
        <h3>CSV Format Required</h3>
        <p style='color:#6b7a99;'>
        Column 0: Patient Name<br>
        Columns 1-30: Numeric tumour features<br>
        Column 31: Expected label (0 = Benign, 1 = Malignant)
        </p>
    </div>
    """, unsafe_allow_html=True)
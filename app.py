"""
SYNAPTIQ — Interpretable Alzheimer's Detection
Full Streamlit UI — 5 Pages
"""
   
from sklearn import base
from streamlit_mic_recorder import mic_recorder
import tempfile
import speech_recognition as sr
from pydub import AudioSegment
from pydub import AudioSegment
AudioSegment.converter = r"C:\Users\shiva\Downloads\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe"


AudioSegment.ffprobe = r"C:\Users\shiva\Downloads\ffmpeg-8.1.1-essentials_build\bin\ffprobe.exe"
# ADD THIS LINE
from streamlit_mic_recorder import mic_recorder
from pydub import AudioSegment
from dotenv import load_dotenv
import tempfile

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os, sys, warnings
warnings.filterwarnings('ignore')
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("api_key"))
import streamlit as st

# =========================
# USER DATABASE (DEMO)
# =========================
USERS = {
    "doctor": "1234",
    "admin": "admin123",
    "patient": "test"
}

# =========================
# SESSION STATE INIT
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

# =========================
# LOGIN SCREEN (CARD UI)
# =========================
def login_ui():

    st.markdown("## 🧠 Synaptiq AI Health System")

    st.markdown("### 🔐 Secure Login Portal")

    st.write("Enter your credentials to access the AI diagnostic dashboard.")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        with st.container():

            st.markdown("### 👤 Login Card")

            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")

            st.markdown("---")

            login_btn = st.button("🚀 Access System")

            if login_btn:

                if username in USERS and USERS[username] == password:

                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.success("Login successful. Redirecting...")
                    st.rerun()

                else:
                    st.error("Invalid credentials. Try again.")

# =========================
# LOGOUT UI (SIDEBAR)
# =========================
def logout_ui():

    st.sidebar.markdown("### 🧠 Synaptiq Panel")

    st.sidebar.success(f"Logged in as: {st.session_state.username}")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

# =========================
# AUTH GATE
# =========================
if not st.session_state.logged_in:

    login_ui()
    st.stop()

else:

    logout_ui()

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="SYNAPTIQ",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme state ────────────────────────────────────────────────
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

from theme import get_colors, get_css
t = get_colors('dark' if st.session_state.dark_mode else 'light')

# ── Custom CSS (theme-aware) ───────────────────────────────────
st.markdown(get_css(t), unsafe_allow_html=True)
st.markdown("""
<style>

/* MAIN GLASS CARD */
.glass-card {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);

    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.15);

    padding: 1.5rem;
    margin-bottom: 1rem;

    box-shadow:
        0 8px 32px rgba(0,0,0,0.25),
        inset 0 1px 1px rgba(255,255,255,0.08);

    transition: all 0.35s ease;
}

/* HOVER EFFECT */
.glass-card:hover {
    transform: translateY(-6px) scale(1.01);

    border: 1px solid rgba(56,189,248,0.5);

    box-shadow:
        0 12px 40px rgba(56,189,248,0.25),
        0 0 20px rgba(139,92,246,0.2);

    cursor: pointer;
}

/* CARD TITLE */
.glass-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: white;
    margin-bottom: 0.5rem;
}

/* CARD TEXT */
.glass-text {
    color: #cbd5e1;
    font-size: 0.9rem;
    line-height: 1.6;
}

</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# MODEL LOADING (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from ml.generate_dataset import load_oasis_dataset, prepare_oasis
    from ml.data_loader      import preprocess, split_data
    from ml.preprocessing    import normalize, apply_pca, apply_lda
    from ml.models           import (train_random_forest, train_all_svm_kernels,
                                     train_voting_ensemble, apply_smote)
    from ml.evaluation       import evaluate_model

    df_raw = load_oasis_dataset(save_path='data/oasis_longitudinal.csv')
    df     = prepare_oasis(df_raw)
    X, y, le = preprocess(df, target_col='Group', merge_converted=True)
    feature_names = list(X.columns)
    class_names   = list(le.classes_)

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    X_tr_sc, X_te_sc, scaler = normalize(X_train, X_test, method='standard')
    X_bal, y_bal = apply_smote(X_tr_sc, y_train.values)

    rf   = train_random_forest(X_bal, y_bal, tune=False)
    svms = train_all_svm_kernels(X_bal, y_bal)
    ens  = train_voting_ensemble(X_bal, y_bal)

    X_tr_pca, X_te_pca, pca = apply_pca(X_tr_sc, X_te_sc, n_components=2)
    X_tr_lda, X_te_lda, lda = apply_lda(X_tr_sc, X_te_sc, y_train.values, n_components=2)

    results = {}
    for name, mdl in {'Random Forest': rf, **svms, 'Voting Ensemble': ens}.items():
        results[name] = evaluate_model(mdl, X_te_sc, y_test,
                                       model_name=name, class_names=class_names)
    return {
        'rf': rf, 'svms': svms, 'ensemble': ens,
        'scaler': scaler, 'le': le,
        'feature_names': feature_names, 'class_names': class_names,
        'X_train': X_tr_sc, 'y_train': y_train.values,
        'X_test':  X_te_sc,  'y_test':  y_test.values,
        'X_tr_pca': X_tr_pca, 'X_tr_lda': X_tr_lda,
        'results': results, 'df': df,
    }


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding:1rem 0 1.5rem 0;'>
        <div style='font-size:2.5rem;'>🧠</div>
        <div style='font-size:1.2rem; font-weight:700; color:{t['txt']};'>SYNAPTIQ</div>
        <div style='font-size:0.75rem; color:{t['txt2']}; margin-top:0.2rem;'>Alzheimer's Detection System</div>
    </div>
    """, unsafe_allow_html=True)

    st.toggle("🌙 Dark Mode", key="dark_mode")

    page = st.radio("Navigation", [
    "🏠  Home",
    "🔬 Patient Diagnosis",
    "🧠 Risk Timeline",
    "💬 AI Chatbot",
    "🎤 Voice Assistant",
    "🧩 Cognitive Games",
    "📊  Model Analytics",
    "📈  Visualizations"
], label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"""
    <div style='padding:0.8rem; background:{t['card']}; border-radius:8px; border:1px solid {t['border2']}; margin-bottom:0.8rem;'>
        <div style='font-size:0.7rem; color:{t['txt2']}; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.4rem;'>Dataset</div>
        <div style='color:{t['txt']}; font-size:0.85rem; font-weight:500;'>OASIS Longitudinal</div>
        <div style='color:{t['txt2']}; font-size:0.75rem;'>373 clinical records</div>
    </div>
    <div style='padding:0.8rem; background:{t['card']}; border-radius:8px; border:1px solid {t['border2']}; margin-bottom:0.8rem;'>
        <div style='font-size:0.7rem; color:{t['txt2']}; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.4rem;'>Best Accuracy</div>
        <div style='color:{t['green']}; font-size:1.2rem; font-weight:700;'>96.00%</div>
        <div style='color:{t['txt2']}; font-size:0.75rem;'>Voting Ensemble</div>
    </div>
   
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════════════════════
with st.spinner("🧠 Loading Synaptiq AI models..."):
    pipe = load_pipeline()


# ══════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════
if page == "🏠  Home":



    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800;900&family=JetBrains+Mono:wght@500&display=swap');

    .hero-card {
    position: relative;
    margin: 1.25rem 0 2rem 0;
    padding: 2.75rem 2.25rem;
    border-radius: 24px;
    background:
        radial-gradient(1200px 400px at 0% 0%, rgba(99,102,241,0.18), transparent 60%),
        radial-gradient(900px 350px at 100% 100%, rgba(16,185,129,0.16), transparent 60%),
        linear-gradient(135deg, #0b1220 0%, #111a2e 60%, #0b1220 100%);
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow:
        0 20px 60px -20px rgba(0,0,0,0.6),
        inset 0 1px 0 rgba(255,255,255,0.06);
    overflow: hidden;
    font-family: 'Inter', sans-serif;
}

.hero-card::before {
    content: "";
    position: absolute;
    inset: -2px;
    background: conic-gradient(from 180deg at 50% 50%,
        rgba(99,102,241,0.35), rgba(16,185,129,0.25),
        rgba(168,85,247,0.30), rgba(99,102,241,0.35));
    filter: blur(40px);
    opacity: 0.35;
    z-index: 0;
    animation: spin 18s linear infinite;
}

.hero-card > * { position: relative; z-index: 1; }

@keyframes spin { to { transform: rotate(360deg); } }

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #93c5fd;
    background: rgba(59,130,246,0.10);
    border: 1px solid rgba(59,130,246,0.25);
    padding: 0.35rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 1.1rem;
}
.hero-eyebrow .dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #22c55e; box-shadow: 0 0 12px #22c55e;
    animation: pulse 1.6s ease-in-out infinite;
}
@keyframes pulse { 50% { opacity: 0.4; } }

.hero-title {
    font-size: clamp(2.1rem, 4.2vw, 3.2rem);
    font-weight: 900;
    line-height: 1.05;
    letter-spacing: -0.02em;
    background: linear-gradient(120deg, #ffffff 0%, #c7d2fe 45%, #6ee7b7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.6rem 0;
}

.hero-sub {
    font-size: 1.05rem;
    color: #cbd5e1;
    max-width: 640px;
    line-height: 1.55;
    margin-bottom: 1.5rem;
}

.badge-row { display: flex; flex-wrap: wrap; gap: 0.55rem; }

.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.45rem 0.85rem;
    border-radius: 10px;
    backdrop-filter: blur(8px);
    border: 1px solid transparent;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.badge:hover { transform: translateY(-2px); }

.badge-green {
    color: #6ee7b7;
    background: rgba(16,185,129,0.10);
    border-color: rgba(16,185,129,0.30);
    box-shadow: 0 0 0 1px rgba(16,185,129,0.05), 0 8px 24px -12px rgba(16,185,129,0.6);
}
.badge-blue {
    color: #93c5fd;
    background: rgba(59,130,246,0.10);
    border-color: rgba(59,130,246,0.30);
}
.badge-purple {
    color: #d8b4fe;
    background: rgba(168,85,247,0.10);
    border-color: rgba(168,85,247,0.30);
}
</style>

<div class="hero-card">
    <div class="hero-eyebrow"><span class="dot"></span> AI · Neuroimaging · Live</div>
    <div class="hero-title">🧠 Synaptiq AI</div>
    <div class="hero-sub">Synaptiq is an intelligent and interpretable medical decision-support system designed for the early detection of Alzheimer’s disease using machine learning and Generative AI.</div>
    <div class="badge-row">
        <span class="badge badge-green">✓ Medical Grade · 96%</span>
        <span class="badge badge-blue">◆ GEN AI Project</span>
        <span class="badge badge-purple">❖ OASIS Dataset</span>
    </div>
</div>
""", unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (val, label) in zip([c1,c2,c3,c4,c5], [
        ("96.00%","Best Accuracy"), ("0.9629","Precision"),
        ("0.9600","Recall"),        ("0.9599","F1-Score"), ("373","Clinical Records")
    ]):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 0.9])

    with left:
        st.markdown('<div class="section-header">System Architecture</div>', unsafe_allow_html=True)
        for icon, title, desc in [
            ("📋","Clinical Input",       "Age · MMSE · CDR · nWBV · Gender · EDUC · SES · eTIV · ASF"),
            ("⚙️","Preprocessing",        "Missing value imputation · Gender encoding · Z-score normalization"),
            ("🔬","Feature Engineering",  "Cognitive Index · CDR-MMSE Product · Brain Volume Ratio · 6 derived features"),
            ("⚖️","SMOTE Balancing",      "Synthetic minority oversampling on training set only"),
            ("🌲","ML Models",            "Random Forest · SVM (Linear/RBF/Poly) · Voting Ensemble"),
            ("📊","Evaluation",           "Accuracy · Precision · Recall · F1 · ROC/AUC · Confusion Matrix"),
            ("💡","Explainability",       "Feature importance ranking · Per-patient risk breakdown"),
        ]:
            st.markdown(f"""
            <div style='display:flex;align-items:flex-start;gap:0.8rem;
                        background:{t['card']};border:1px solid {t['border2']};
                        border-radius:10px;padding:0.75rem 1rem;margin-bottom:0.45rem;'>
                <div style='font-size:1.2rem;min-width:26px;'>{icon}</div>
                <div>
                    <div style='color:{t['txt']};font-weight:600;font-size:0.88rem;'>{title}</div>
                    <div style='color:{t['txt2']};font-size:0.77rem;margin-top:0.1rem;'>{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
        models_d = ['Voting Ensemble','Random Forest','SVM Linear','SVM Polynomial','SVM RBF']
        accs_d   = [96.00, 94.67, 94.67, 94.67, 90.67]
        colors_d = [t['blue'],t['green'],t['purple'],t['orange'],t['pink']]
        fig = go.Figure(go.Bar(
            x=accs_d, y=models_d, orientation='h',
            marker=dict(color=colors_d),
            text=[f"{v:.1f}%" for v in accs_d],
            textposition='outside', textfont=dict(color=t['txt'], size=11),
        ))
        fig.add_vline(x=93, line_dash="dash", line_color=t['orange'],
                      annotation_text="Clinical Threshold 93%",
                      annotation_font_color=t['orange'], annotation_font_size=10)
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=t['txt'], family='Inter'),
            xaxis=dict(range=[80,100], gridcolor=t['grid'], ticksuffix='%'),
            yaxis=dict(gridcolor=t['grid']),
            margin=dict(l=10,r=60,t=10,b=10), height=260, showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">CI2018 Units Covered</div>', unsafe_allow_html=True)
        for unit, desc in [
            ("Unit I",  "ML Basics, Data Types, Train/Test Split"),
            ("Unit II", "Normalization, K-Fold CV, PCA, LDA"),
            ("Unit III","Confusion Matrix, ROC/AUC, Precision, Recall, F1"),
            ("Unit IV", "Gradient Descent, Bias-Variance, Regularization"),
            ("Unit V",  "SVM (3 kernels), Random Forest, Feature Importance"),
        ]:
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;align-items:center;
                        padding:0.45rem 0.8rem;background:{t['card']};border-radius:8px;
                        margin-bottom:0.3rem;border:1px solid {t['border2']};'>
                <span style='color:{t['blue']};font-weight:600;font-size:0.82rem;'>{unit}</span>
                <span style='color:{t['txt2']};font-size:0.77rem;'>{desc}</span>
            </div>""", unsafe_allow_html=True)
    
# ══════════════════════════════════════════════════════════════
# PAGE 2 — PATIENT DIAGNOSIS
# ══════════════════════════════════════════════════════════════
elif page == "🔬 Patient Diagnosis":

    st.markdown(f"""
    <div style='background:linear-gradient(135deg,{t['hero1']},{t['hero2']});
                border:1px solid {t['border']};border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.6rem;font-weight:700;color:{t['txt']};'>🔬 Patient Diagnosis</div>
        <div style='color:{t['txt2']};margin-top:0.3rem;'>Enter clinical measurements to get an Alzheimer's risk prediction with explanation.</div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1.1])

    with left:
        st.markdown('<div class="section-header">Clinical Parameters</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            age    = st.slider("Age (years)", 60, 98, 75)
            mmse   = st.slider("MMSE Score", 0, 30, 27, help="Mini-Mental State Examination. Normal: 27-30")
            educ   = st.slider("Education (years)", 6, 23, 14)
        with c2:
            cdr    = st.selectbox("CDR Rating", [0.0, 0.5, 1.0, 2.0],
                                  help="Clinical Dementia Rating. 0=None, 0.5=Questionable, 1=Mild, 2=Moderate")
            ses    = st.selectbox("Socioeconomic Status", [1,2,3,4,5], index=1)
            gender = st.selectbox("Gender", ["Male","Female"])
        c3, c4 = st.columns(2)
        with c3:
            etiv = st.number_input("eTIV (mm³)", 1100, 2000, 1480,
                                   help="Estimated Total Intracranial Volume")
            nwbv = st.number_input("nWBV", 0.64, 0.84, 0.73, step=0.001, format="%.3f",
                                   help="Normalized Whole Brain Volume")
        with c4:
            asf  = st.number_input("ASF", 0.88, 1.59, 1.20, step=0.001, format="%.3f",
                                   help="Atlas Scaling Factor")

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔍  Run Diagnosis", use_container_width=True)

        st.markdown('<div class="section-header">Clinical Reference</div>', unsafe_allow_html=True)
        for name, desc in [
            ("MMSE Score", "27–30 = Normal · 21–26 = Mild · 10–20 = Moderate · <10 = Severe"),
            ("CDR Rating", "0 = None · 0.5 = Questionable · 1 = Mild · 2 = Moderate"),
            ("nWBV",       "Normal: 0.72–0.84 · Lower values indicate brain atrophy"),
        ]:
            st.markdown(f'<div class="info-box"><h4>{name}</h4><p>{desc}</p></div>',
                        unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-header">Diagnosis Result</div>', unsafe_allow_html=True)

        if predict_btn:
            from sklearn.impute import SimpleImputer
            gender_enc = 1 if gender == "Male" else 0
            cog_idx  = mmse * (1 - cdr * 0.5)
            cdr_mmse = cdr * (30 - mmse)
            mmse_diff= mmse - (cdr * 10)
            age_mmse = age / (mmse + 1)
            bvr      = nwbv / (etiv / 1000)
            age_nwbv = age * (1 - nwbv)

            feat_arr = np.array([gender_enc, age, educ, ses, mmse, cdr, etiv, nwbv, asf,
                                 cog_idx, cdr_mmse, mmse_diff, age_mmse, bvr, age_nwbv]).reshape(1,-1)
            imp = SimpleImputer(strategy='median')
            imp.fit(pipe['X_train'])
            feat_scaled = pipe['scaler'].transform(imp.transform(feat_arr))

            model    = pipe['ensemble']
            proba    = model.predict_proba(feat_scaled)[0]
            pred_idx = int(np.argmax(proba))
            pred_cls = pipe['class_names'][pred_idx]
            # STORE RESULTS FOR TIMELINE PAGE
            conf     = proba[pred_idx] * 100
           # SAVE RESULT FOR TIMELINE PAGE
            st.session_state["prediction_done"] = True
            st.session_state["risk_confidence"] = conf
            st.session_state["prediction_class"] = pred_cls
            st.session_state["mmse_value"] = mmse
            st.session_state["cdr_value"] = cdr
            if pred_cls == 'Demented':
                st.markdown(f"""
                <div class="result-demented">
                    <div style='font-size:1.6rem;font-weight:700;color:{t['red']};'>⚠️ Alzheimer's Risk Detected</div>
                    <div style='font-size:2.8rem;font-weight:800;color:{t['red']};margin:0.5rem 0;'>{conf:.1f}%</div>
                    <div style='color:{t['txt2']};'>Confidence · Voting Ensemble</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-nondemented">
                    <div style='font-size:1.6rem;font-weight:700;color:{t['green']};'>✅ No Dementia Detected</div>
                    <div style='font-size:2.8rem;font-weight:800;color:{t['green']};margin:0.5rem 0;'>{conf:.1f}%</div>
                    <div style='color:{t['txt2']};'>Confidence · Voting Ensemble</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba[0]*100,
                title={'text':"Dementia Risk %",'font':{'color':t['txt'],'size':13}},
                number={'suffix':'%','font':{'color':t['txt'],'size':26}},
                gauge={
                    'axis':{'range':[0,100],'tickcolor':t['txt2']},
                    'bar':{'color':t['red'] if proba[0]>0.5 else t['green']},
                    'bgcolor':t['gbg'],'bordercolor':t['border'],
                    'steps':[
                        {'range':[0,30],'color':t['glow']},
                        {'range':[30,60],'color':t['gmid']},
                        {'range':[60,100],'color':t['ghigh']},
                    ],
                    'threshold':{'line':{'color':t['orange'],'width':3},'thickness':0.8,'value':50}
                }
            ))
            fig_g.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', font=dict(color=t['txt']),
                height=210, margin=dict(l=20,r=20,t=30,b=10)
            )
            st.plotly_chart(fig_g, use_container_width=True)
            if pred_cls == 'Demented':
                risk_result = "Demented"
            else: 
                risk_result = "Non-Demented"

            prompt = f"""
            You are an expert neurological healthcare AI assistant.

            The patient prediction result is:
            {risk_result}

            Generate:
            1. Explanation of the condition
            2. Possible symptoms
            3. Lifestyle precautions
            4. Recommended next steps

            Keep response simple, professional, and healthcare-oriented.
            """

            chat_completion = client.chat.completions.create(
                messages=[
              {
            "role": "user",
            "content": prompt,
              }
             ],
            model="llama-3.1-8b-instant",
    )

            ai_response = chat_completion.choices[0].message.content

            st.subheader("🧠 AI Clinical Insight")
            st.write(ai_response)
           
            

            # Feature contributions
            st.markdown('<div class="section-header">Key Clinical Factors</div>', unsafe_allow_html=True)
            importances = pipe['rf'].feature_importances_
            feat_names  = pipe['feature_names']
            top_idx     = np.argsort(importances)[::-1][:6]
            for idx in top_idx:
                imp_pct = importances[idx] * 100
                bar_w   = min(int(imp_pct * 3), 100)
                st.markdown(f"""
                <div style='display:flex;align-items:center;gap:0.8rem;
                            padding:0.45rem 0.8rem;background:{t['card']};
                            border-radius:8px;margin-bottom:0.3rem;border:1px solid {t['border2']};'>
                    <div style='color:{t['txt']};font-size:0.82rem;min-width:145px;font-weight:500;'>{feat_names[idx]}</div>
                    <div style='flex:1;background:{t['border2']};border-radius:4px;height:7px;'>
                        <div style='width:{bar_w}%;background:linear-gradient(90deg,{t['blue']},{t['purple']});height:7px;border-radius:4px;'></div>
                    </div>
                    <div style='color:{t['blue']};font-size:0.82rem;font-weight:600;min-width:38px;text-align:right;'>{imp_pct:.1f}%</div>
                </div>""", unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div style='background:{t['card']};border:1px dashed {t['border']};border-radius:12px;
                        padding:3rem;text-align:center;color:{t['txt2']};'>
                <div style='font-size:3rem;margin-bottom:1rem;'>🩺</div>
                <div style='font-size:1rem;font-weight:500;color:{t['txt']};'>Enter Patient Data</div>
                <div style='font-size:0.85rem;margin-top:0.5rem;'>
                    Fill in the clinical parameters on the left<br>and click Run Diagnosis
                </div>
            </div>""", unsafe_allow_html=True)
# ══════════════════════════════════════════════════════════════
# PAGE — chatbot
# ══════════════════════════════════════════════════════════════

import streamlit as st
from groq import Groq

client = Groq(api_key=os.getenv("api_key"))

# =========================
# SESSION STATE INIT
# =========================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =========================
# LANGUAGE SELECTION
# =========================
elif page == "💬 AI Chatbot":
    st.title("🌍 Synaptiq Multilingual AI Chatbot")

    language = st.selectbox(
    "Choose language / भाषा चुनें /ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ / زبان منتخب کریں / மொழியைத் தேர்ந்தெடுக்கவும்",
    ["English", "Hindi", "Kannada", "Urdu", "Tamil", "Auto Detect"]
)


    def get_system_prompt(lang):

        base = """
You are Synaptiq, an AI healthcare assistant specialized in Alzheimer’s disease.
Respond clearly, simply, and medically accurate.
Keep answers short and easy to understand.
"""

        if lang == "Hindi":
            base += "\nRespond in Hindi."
        elif lang == "Kannada":
            base += "\nRespond in Kannada."
        elif lang == "Tamil":
            base += "\nRespond in Tamil."
        elif lang == "Urdu":
            base += "\nRespond in Urdu."
        elif lang == "Auto Detect":
            base += "\nDetect user language and respond in the same language."

        return base

# =========================
# DISPLAY CHAT HISTORY
# =========================
    for role, msg in st.session_state.chat_history:

        with st.chat_message(role):
            st.write(msg)

# =========================
# USER INPUT
# =========================
    user_input = st.chat_input("Ask Synaptiq anything about memory, brain health, or symptoms...")

    if user_input:

    # show user message
        st.chat_message("user").write(user_input)
        st.session_state.chat_history.append(("user", user_input))

    # build messages
        messages = [
        {"role": "system", "content": get_system_prompt(language)}
    ]

        for role, msg in st.session_state.chat_history:
            messages.append({"role": role, "content": msg})

    # =========================
    # AI RESPONSE
    # =========================
        with st.chat_message("assistant"):

            with st.spinner("🧠 Thinking..."):

                response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages
            )

                reply = response.choices[0].message.content

                st.write(reply)

        st.session_state.chat_history.append(("assistant", reply))
# ══════════════════════════════════════════════════════════════
# PAGE — RISK TIMELINE
# ══════════════════════════════════════════════════════════════
elif page == "🧠 Risk Timeline":

    # =======================
    # CHECK DATA
    # =======================
    if "prediction_done" not in st.session_state:
        st.warning("⚠ Please complete Patient Diagnosis first.")

    else:

        conf = st.session_state["risk_confidence"]
        mmse = st.session_state["mmse_value"]
        cdr = st.session_state["cdr_value"]

        # =======================
        # STAGE LOGIC
        # =======================
        if mmse >= 27:
            stage = 1
            stage_name = "No Cognitive Decline"
            stage_color = "🟢"

        elif mmse >= 24:
            stage = 2
            stage_name = "Very Mild Cognitive Decline"
            stage_color = "🔵"

        elif mmse >= 20:
            stage = 3
            stage_name = "Mild Cognitive Decline"
            stage_color = "🟡"

        elif mmse >= 15:
            stage = 4
            stage_name = "Moderate Cognitive Decline"
            stage_color = "🟠"

        elif mmse >= 10:
            stage = 5
            stage_name = "Moderately Severe Decline"
            stage_color = "🟠"

        elif mmse >= 5:
            stage = 6
            stage_name = "Severe Cognitive Decline"
            stage_color = "🔴"

        else:
            stage = 7
            stage_name = "Very Severe Cognitive Decline"
            stage_color = "🔴"

        # =======================
        # HEADER
        # =======================
        st.markdown("## 🧠 Cognitive Assessment Report")
        st.subheader(stage_name)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk Confidence", f"{conf:.1f}%")
        c2.metric("MMSE Score", mmse)
        c3.metric("CDR Rating", cdr)
        c4.metric("Stage", f"{stage}/7")

        st.divider()

        # =======================
        # SLIDER
        # =======================
        st.markdown("## 📊 Cognitive Progression Axis")

        labels = [
            "No Decline",
            "Very Mild",
            "Mild",
            "Moderate",
            "Moderately Severe",
            "Severe",
            "Very Severe"
        ]

        selected_stage = st.slider(
            "Move through cognitive stages",
            1, 7, stage
        )

        st.progress(selected_stage / 7)

        # =======================
        # AXIS (NO HTML - STREAMLIT ONLY)
        # =======================

        cols = st.columns(7)

        for i in range(7):

            with cols[i]:

                if i + 1 < selected_stage:
                    st.success(f"{i+1}\n{labels[i]}")

                elif i + 1 == selected_stage:
                    st.info(f"{i+1}\n➡ {labels[i]}")

                else:
                    st.write(f"{i+1}\n{labels[i]}")

        # =======================
        # AI INTERPRETATION
        # =======================
        st.markdown("### 🧠 AI Interpretation")

        if selected_stage < stage:
            st.success("Simulated earlier cognitive state than prediction.")

        elif selected_stage == stage:
            st.info("Matches AI predicted stage.")

        else:
            st.warning("Simulated progression into higher risk stage.")

        # =======================
        # SUMMARY
        # =======================
        st.markdown("### 🔬 AI Diagnosis Summary")

        st.write(f"""
The patient is classified as **{stage_name}**.

This interactive axis allows exploration of cognitive decline from Stage 1 to Stage 7,
based on MMSE-driven machine learning prediction.

Recommended: continuous monitoring and early intervention.
""")
# ══════════════════════════════════════════════════════════════
# PAGE 3 — MODEL ANALYTICS
# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
# PAGE 4 — VOICE ASSISTANT
# ══════════════════════════════════════════════════════════════

elif page == "🎤 Voice Assistant":

    import tempfile
    from groq import Groq

    client = Groq(api_key=os.getenv("api_key")) # your API key

    # =======================
    # HEADER
    # =======================
    st.markdown("""
    <div style="
        padding:22px;
        border-radius:18px;
        background:linear-gradient(135deg,#0f172a,#111827);
        border:1px solid rgba(255,255,255,0.08);
        margin-bottom:20px;
    ">
        <h2 style="color:white;margin:0;">🎤 Synaptiq Voice Assistant</h2>
        <p style="color:#94a3b8;margin-top:8px;">
            Speak naturally — AI will transcribe and analyze your input in real time
        </p>
    </div>
    """, unsafe_allow_html=True)

    # =======================
    # RECORDING
    # =======================
    st.markdown("### 🎙️ Voice Input")

    audio = mic_recorder(
        start_prompt="🎙️ Start Recording",
        stop_prompt="⏹️ Stop Recording",
        just_once=True
    )

    status = st.empty()

    # =======================
    # PROCESS AUDIO
    # =======================
    if audio:

        status.info("⏳ Processing voice input...")

        # Save audio
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(audio["bytes"])
            temp_path = f.name

        # =======================
        # TRANSCRIPTION
        # =======================
        with open(temp_path, "rb") as file:

            transcription = client.audio.transcriptions.create(
                file=file,
                model="whisper-large-v3"
            )

        voice_text = transcription.text

        status.success("✅ Speech successfully recognized")

        # =======================
        # TRANSCRIPT BOX (HIGH CONTRAST)
        # =======================
        st.markdown("### 📝 Recognized Speech")

        st.markdown(f"""
        <div style="
            padding:18px;
            border-radius:16px;
            background:#0b1220;
            border:1px solid rgba(255,255,255,0.15);
            color:#e5e7eb;
            font-size:1.05rem;
            line-height:1.7;
        ">
            {voice_text}
        </div>
        """, unsafe_allow_html=True)

        # =======================
        # AI PROCESSING
        # =======================
        with st.spinner("🧠 Synaptiq is analyzing your query..."):

            prompt = f"""
You are Synaptiq, an AI healthcare assistant specialized in Alzheimer's disease.

Respond clearly, professionally, and in simple medical language:

{voice_text}
"""

            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
            )

            ai_response = chat_completion.choices[0].message.content

        # =======================
        # AI RESPONSE BOX (CLEAR + STRONG CONTRAST)
        # =======================
        st.markdown("### 🧠 AI Response")

        st.markdown(f"""
        <div style="
            padding:20px;
            border-radius:18px;
            background:linear-gradient(135deg,#0f172a,#111827);
            border:1px solid rgba(255,255,255,0.12);
            color:#f1f5f9;
            font-size:1.05rem;
            line-height:1.8;
            box-shadow:0 0 25px rgba(0,0,0,0.35);
        ">
            {ai_response}
        </div>
        """, unsafe_allow_html=True)

    else:

        st.info("🎧 Click Start Recording to begin interacting with Synaptiq AI Assistant")
#==============game=============
# ══════════════════════════════════════════════════════════════
# PAGE — AI COGNITIVE GAMES
# ══════════════════════════════════════════════════════════════

elif page == "🧩 Cognitive Games":


    import random
    import time

    st.markdown(f"""
    <div style='
        background:linear-gradient(135deg,{t['hero1']},{t['hero2']});
        padding:2rem;
        border-radius:20px;
        border:1px solid {t['border']};
        margin-bottom:2rem;
    '>

    <div style='font-size:2rem;
                font-weight:800;
                color:{t['txt']};'>
        🧠 AI Cognitive Memory Game
    </div>

    <div style='margin-top:0.7rem;
                color:{t['txt2']};
                font-size:1rem;
                line-height:1.7;'>

        This AI-powered memory exercise helps improve:

        ✅ Short-term memory
        ✅ Pattern recognition
        ✅ Cognitive focus
        ✅ Brain stimulation
        


        Match all identical cards before the timer ends.
    </div>

    </div>
    """, unsafe_allow_html=True)

    # ==========================================================
    # GAME SETUP
    # ==========================================================

    emojis = ["🍎","🍇","🚗","🎵","🧠","🌟","🐶","⚽"]
    cards = emojis * 2
    random.shuffle(cards)

    # ==========================================================
    # SESSION STATE
    # ==========================================================

    if "game_cards" not in st.session_state:
        st.session_state.game_cards = cards

    if "revealed" not in st.session_state:
        st.session_state.revealed = [True] * 16

    if "matched" not in st.session_state:
        st.session_state.matched = [False] * 16

    if "selected" not in st.session_state:
        st.session_state.selected = []

    if "game_started" not in st.session_state:
        st.session_state.game_started = False

    if "preview_done" not in st.session_state:
        st.session_state.preview_done = False

    if "attempts" not in st.session_state:
        st.session_state.attempts = 0

    if "score" not in st.session_state:
        st.session_state.score = 0

    # ==========================================================
    # START BUTTON
    # ==========================================================

    if not st.session_state.game_started:

        if st.button("▶ Start Memory Challenge"):

            st.session_state.game_started = True
            st.session_state.preview_done = False
            st.rerun()

    # ==========================================================
    # PREVIEW PHASE
    # ==========================================================

    if st.session_state.game_started and not st.session_state.preview_done:

        st.info("🕒 Memorize the cards!")

        cols = st.columns(4)

        for i in range(16):

            with cols[i % 4]:

                st.markdown(f"""
                <div style='
                    height:90px;
                    border-radius:18px;
                    background:linear-gradient(135deg,#2563eb,#7c3aed);
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-size:2rem;
                    color:white;
                    margin-bottom:15px;
                '>
                    {st.session_state.game_cards[i]}
                </div>
                """, unsafe_allow_html=True)

        time.sleep(5)

        st.session_state.revealed = [False] * 16
        st.session_state.preview_done = True

        st.rerun()

    # ==========================================================
    # MAIN GAME
    # ==========================================================

    if st.session_state.preview_done:


        
        cols = st.columns(4)

        for i in range(16):

            with cols[i % 4]:

                show = (
                    st.session_state.revealed[i]
                    or st.session_state.matched[i]
                )

                label = (
                    st.session_state.game_cards[i]
                    if show
                    else "❓"
                )

                if st.button(label, key=f"card_{i}"):

                    if (
                        not st.session_state.revealed[i]
                        and not st.session_state.matched[i]
                        and len(st.session_state.selected) < 2
                    ):

                        st.session_state.revealed[i] = True
                        st.session_state.selected.append(i)

                        st.rerun()

        # ======================================================
        # CHECK MATCH
        # ======================================================

        if len(st.session_state.selected) == 2:

            i1, i2 = st.session_state.selected

            st.session_state.attempts += 1

            if (
                st.session_state.game_cards[i1]
                == st.session_state.game_cards[i2]
            ):

                st.session_state.matched[i1] = True
                st.session_state.matched[i2] = True

                st.session_state.score += 1

            else:

                time.sleep(0.00000005)

                st.session_state.revealed[i1] = False
                st.session_state.revealed[i2] = False

            st.session_state.selected = []

            st.rerun()

    # ==========================================================
    # WIN MESSAGE
    # ==========================================================

    if st.session_state.score == 8:

        st.balloons()

        st.success("🎉 Excellent! You matched all memory cards.")

        if st.button("🔄 Play Again"):

            for key in [
                "game_cards",
                "revealed",
                "matched",
                "selected",
                "game_started",
                "preview_done",
                "attempts",
                "score"
            ]:
                del st.session_state[key]

            st.rerun()
            # ======================================
            # GEN AI PROMPT
            # ======================================
elif page == "📊  Model Analytics":

    st.markdown(f"""
    <div style='background:linear-gradient(135deg,{t['hero1']},{t['hero2']});
                border:1px solid {t['border']};border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.6rem;font-weight:700;color:{t['txt']};'>📊 Model Analytics</div>
        <div style='color:{t['txt2']};margin-top:0.3rem;'>Detailed performance metrics, confusion matrices and ROC curves for all models.</div>
    </div>
    """, unsafe_allow_html=True)

    results     = pipe['results']
    class_names = pipe['class_names']
    X_test      = pipe['X_test']
    y_test      = pipe['y_test']
    all_models  = {'Random Forest': pipe['rf'], **pipe['svms'], 'Voting Ensemble': pipe['ensemble']}

    # Summary table
    st.markdown('<div class="section-header">Performance Summary</div>', unsafe_allow_html=True)
    rows = []
    for name, r in results.items():
        rows.append({
            'Model': name,
            'Accuracy': f"{r['accuracy']*100:.2f}%",
            'Precision': f"{r['precision']:.4f}",
            'Recall': f"{r['recall']:.4f}",
            'F1-Score': f"{r['f1']:.4f}",
            'Grade': '🟢 Excellent' if r['accuracy']>=0.95 else ('🟡 Good' if r['accuracy']>=0.93 else '🔵 Acceptable')
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Grouped bar chart
    st.markdown('<div class="section-header">Metrics Comparison</div>', unsafe_allow_html=True)
    model_names = list(results.keys())
    fig_bar = go.Figure()
    for vals, name, color in [
        ([results[m]['accuracy']  for m in model_names], 'Accuracy',  t['blue']),
        ([results[m]['precision'] for m in model_names], 'Precision', t['green']),
        ([results[m]['recall']    for m in model_names], 'Recall',    t['orange']),
        ([results[m]['f1']        for m in model_names], 'F1-Score',  t['purple']),
    ]:
        fig_bar.add_trace(go.Bar(
            name=name, x=model_names, y=vals, marker_color=color, opacity=0.85,
            text=[f"{v:.3f}" for v in vals], textposition='outside',
            textfont=dict(size=9, color=t['txt']),
        ))
    fig_bar.add_hline(y=0.93, line_dash="dash", line_color=t['orange'],
                      annotation_text="Clinical Threshold", annotation_font_color=t['orange'])
    fig_bar.update_layout(
        barmode='group', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=t['txt'], family='Inter'),
        xaxis=dict(gridcolor=t['grid'], tickfont=dict(size=10)),
        yaxis=dict(range=[0.85,1.02], gridcolor=t['grid'], tickformat='.2f'),
        legend=dict(bgcolor='rgba(0,0,0,0)', bordercolor=t['border'], borderwidth=1),
        margin=dict(l=10,r=10,t=20,b=10), height=360,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Confusion matrices
    st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
    from sklearn.metrics import confusion_matrix
    cols = st.columns(len(all_models))
    for col, (mname, mdl) in zip(cols, all_models.items()):
        y_pred = mdl.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm, text_auto=True, x=class_names, y=class_names,
            color_continuous_scale=[[0,t['cm_0']],[0.5,t['cm_5']],[1,t['cm_1']]],
            labels=dict(x='Predicted', y='Actual'),
        )
        fig_cm.update_layout(
            title=dict(text=mname, font=dict(size=10, color=t['txt']), x=0.5),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=t['txt'], size=10), coloraxis_showscale=False,
            margin=dict(l=10,r=10,t=40,b=10), height=210,
        )
        col.plotly_chart(fig_cm, use_container_width=True)

    # ROC curves
    st.markdown('<div class="section-header">ROC Curves</div>', unsafe_allow_html=True)
    from sklearn.metrics import roc_curve, auc
    fig_roc = go.Figure()
    for (mname, mdl), color in zip(all_models.items(),
                                    [t['blue'],t['green'],t['purple'],t['orange'],t['pink']]):
        y_prob = mdl.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines',
            name=f"{mname} (AUC={roc_auc:.3f})",
            line=dict(color=color, width=2.5),
        ))
    fig_roc.add_trace(go.Scatter(
        x=[0,1], y=[0,1], mode='lines', name='Random',
        line=dict(color=t['txt2'], width=1.5, dash='dash'),
    ))
    fig_roc.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=t['txt'], family='Inter'),
        xaxis=dict(title='False Positive Rate', gridcolor=t['grid']),
        yaxis=dict(title='True Positive Rate', gridcolor=t['grid']),
        legend=dict(bgcolor=t['leg_bg'], bordercolor=t['border'], borderwidth=1),
        margin=dict(l=10,r=10,t=10,b=10), height=400,
    )
    st.plotly_chart(fig_roc, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE 4 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════
elif page == "📈  Visualizations":

    st.markdown(f"""
    <div style='background:linear-gradient(135deg,{t['hero1']},{t['hero2']});
                border:1px solid {t['border']};border-radius:16px;padding:1.5rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.6rem;font-weight:700;color:{t['txt']};'>📈 Visualizations</div>
        <div style='color:{t['txt2']};margin-top:0.3rem;'>Feature importance, PCA, LDA and dataset distribution analysis.</div>
    </div>
    """, unsafe_allow_html=True)

    # Feature Importance
    st.markdown('<div class="section-header">Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    importances = pipe['rf'].feature_importances_
    feat_names  = pipe['feature_names']
    sorted_idx  = np.argsort(importances)
    s_names = [feat_names[i] for i in sorted_idx]
    s_vals  = importances[sorted_idx]
    colors_fi = [t['pink'] if v>0.15 else t['orange'] if v>0.08 else t['blue'] for v in s_vals]

    fig_fi = go.Figure(go.Bar(
        x=s_vals, y=s_names, orientation='h',
        marker=dict(color=colors_fi),
        text=[f"{v*100:.1f}%" for v in s_vals],
        textposition='outside', textfont=dict(color=t['txt'], size=10),
    ))
    fig_fi.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=t['txt'], family='Inter'),
        xaxis=dict(title='Importance Score', gridcolor=t['grid'],
                   tickformat='.2f', range=[0, max(s_vals)*1.22]),
        yaxis=dict(gridcolor=t['grid'], tickfont=dict(size=11)),
        margin=dict(l=10,r=70,t=10,b=10), height=420,
    )
    st.plotly_chart(fig_fi, use_container_width=True,key="fi_chart")

    top3 = [feat_names[i] for i in np.argsort(importances)[::-1][:3]]
    st.markdown(f"""
    <div style='background:linear-gradient(135deg,{t['ins1']},{t['ins2']});
                border:1px solid {t['ins_b']};border-radius:10px;padding:1rem 1.2rem;'>
        <span style='color:{t['blue']};font-weight:600;'>💡 Clinical Insight: </span>
        <span style='color:{t['txt']};'>Top predictors are
        <strong style="color:{t['blue']};">{top3[0]}</strong>,
        <strong style="color:{t['blue']};">{top3[1]}</strong>, and
        <strong style="color:{t['blue']};">{top3[2]}</strong> —
        all clinically validated Alzheimer's biomarkers.</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # PCA + LDA
    left, right = st.columns(2)
    X_pca = pipe['X_tr_pca']
    X_lda = pipe['X_tr_lda']
    y_tr  = pipe['y_train']
    cn    = pipe['class_names']
    cls_colors = [t['red'],t['green']]

    with left:
        st.markdown('<div class="section-header">PCA — 2D Class Separation</div>', unsafe_allow_html=True)
        fig_pca = go.Figure()
        for i, (cls, color) in enumerate(zip(cn, cls_colors)):
            mask = (y_tr == i)
            fig_pca.add_trace(go.Scatter(
                x=X_pca[mask,0], y=X_pca[mask,1], mode='markers', name=cls,
                marker=dict(color=color, size=7, opacity=0.75,
                            line=dict(color=t['marker_line'], width=0.5)),
            ))
        fig_pca.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=t['txt'], family='Inter'),
            xaxis=dict(title='PC1', gridcolor=t['grid'], zeroline=False),
            yaxis=dict(title='PC2', gridcolor=t['grid'], zeroline=False),
            legend=dict(bgcolor=t['leg_bg'], bordercolor=t['border']),
            margin=dict(l=10,r=10,t=10,b=10), height=340,
        )
        st.plotly_chart(fig_pca, use_container_width=True,key="pca_chart")

    with right:
        st.markdown('<div class="section-header">LDA — Supervised Separation</div>', unsafe_allow_html=True)
        fig_lda = go.Figure()
        for i, (cls, color) in enumerate(zip(cn, cls_colors)):
            mask = (y_tr == i)
            fig_lda.add_trace(go.Histogram(
                x=X_lda[mask,0], name=cls,
                marker_color=color, opacity=0.7, nbinsx=25,
            ))
        fig_lda.update_layout(
            barmode='overlay',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=t['txt'], family='Inter'),
            xaxis=dict(title='LD1 (100% variance explained)', gridcolor=t['grid']),
            yaxis=dict(title='Count', gridcolor=t['grid']),
            legend=dict(bgcolor=t['leg_bg'], bordercolor=t['border']),
            margin=dict(l=10,r=10,t=10,b=10), height=340,
        )
        st.plotly_chart(fig_lda, use_container_width=True,key="lda_chart")

    # Dataset distributions
    st.markdown('<div class="section-header">Dataset Distribution</div>', unsafe_allow_html=True)
    df = pipe['df'].copy()
    df['Group'] = df['Group'].replace('Converted','Demented')
    c1, c2, c3 = st.columns(3)

    with c1:
        grp = df['Group'].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=grp.index, values=grp.values, hole=0.5,
            marker=dict(colors=[t['red'],t['green']], line=dict(color=t['pie_line'],width=2)),
            textfont=dict(color=t['txt'], size=12),
        ))
        fig_pie.update_layout(
            title=dict(text='Class Distribution', font=dict(color=t['txt'],size=12), x=0.5),
            paper_bgcolor='rgba(0,0,0,0)', font=dict(color=t['txt']),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            margin=dict(l=10,r=10,t=40,b=10), height=260,
        )
        st.plotly_chart(fig_pie, use_container_width=True,key="pie_chart")

    with c2:
        fig_age = go.Figure()
        for cls, color in zip(df['Group'].unique(), cls_colors):
            fig_age.add_trace(go.Box(
                y=df[df['Group']==cls]['Age'], name=cls,
                marker_color=color, line_color=color,
            ))
        fig_age.update_layout(
            title=dict(text='Age by Group', font=dict(color=t['txt'],size=12), x=0.5),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=t['txt']), yaxis=dict(gridcolor=t['grid'], title='Age'),
            xaxis=dict(gridcolor=t['grid']), showlegend=False,
            margin=dict(l=10,r=10,t=40,b=10), height=260,
        )
        st.plotly_chart(fig_age, use_container_width=True,key="age_chart")

    with c3:
        fig_mmse = go.Figure()
        for cls, color in zip(df['Group'].unique(), cls_colors):
            fig_mmse.add_trace(go.Violin(
            y=df[df['Group']==cls]['MMSE'], name=cls,
            box_visible=True, meanline_visible=True,
            fillcolor=color, line_color=color, opacity=0.7,
        ))

        fig_mmse.update_layout(
        title=dict(text='MMSE Score by Group', font=dict(color=t['txt'],size=12), x=0.5),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=t['txt']), yaxis=dict(gridcolor=t['grid'], title='MMSE'),
        xaxis=dict(gridcolor=t['grid']), showlegend=False,
        margin=dict(l=10,r=10,t=40,b=10), height=260,
    )

    st.plotly_chart(fig_mmse, use_container_width=True, key="mmse_chart")

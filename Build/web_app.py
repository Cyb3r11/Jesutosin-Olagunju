from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import pickle

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from skimage.feature import hog


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "svm_model.pkl"
IMAGE_SIZE = (128, 128)
EXPECTED_FEATURES = 8100
CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}

st.set_page_config(
    page_title="Pulmo AI | Chest X-Ray Analysis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#080b12; --panel:#0e1420; --panel2:#111a29; --text:#f4f7fb;
  --muted:#98a4b6; --line:rgba(159,177,205,.14); --blue:#6d8dff;
  --cyan:#6ee7f9; --green:#72d9b7;
}
html, body, [class*="css"] { font-family:'DM Sans',Arial,sans-serif; }
.stApp { background:var(--bg); color:var(--text); }
[data-testid="stHeader"] { background:rgba(8,11,18,.88); }
[data-testid="stToolbar"] { right:1rem; }
.block-container { max-width:1180px; padding-top:1.3rem; padding-bottom:4rem; }
#MainMenu, footer {visibility:hidden;}
[data-testid="stSidebar"] { background:var(--panel); border-right:1px solid var(--line); }
h1,h2,h3 { color:var(--text)!important; letter-spacing:-.045em; }
p, label, .stMarkdown { color:var(--muted); }
small { color:var(--muted); }
.brandbar { display:flex; align-items:center; justify-content:space-between; gap:20px;
  padding:10px 0 20px; border-bottom:1px solid var(--line); margin-bottom:28px; }
.brand { display:flex; align-items:center; gap:12px; color:var(--text); font-weight:800;
  letter-spacing:.14em; font-size:12px; }
.brand-mark { font-size:26px; letter-spacing:-.12em; color:#fff; }
.brand-mark span { color:var(--blue); }
.brand-sub { color:#738198; }
.brand-meta { color:#8c9bb1; font-family:'DM Mono',monospace; font-size:10px; letter-spacing:.12em; }
.hero { position:relative; overflow:hidden; border:1px solid var(--line);
  background:linear-gradient(115deg,rgba(109,141,255,.12),rgba(14,20,32,.92) 55%,rgba(110,231,249,.05));
  padding:36px 38px; margin-bottom:22px; }
.hero:after { content:""; position:absolute; width:280px; height:280px; border-radius:50%;
  right:-90px; top:-145px; background:rgba(109,141,255,.12); filter:blur(65px); }
.eyebrow { color:#8293b1; font:700 10px 'DM Mono',monospace; letter-spacing:.2em; text-transform:uppercase; }
.hero h1 { font-size:clamp(34px,5vw,56px); line-height:1.02; margin:14px 0 12px; }
.hero h1 span { color:var(--blue); }
.hero p { max-width:670px; line-height:1.85; font-size:14px; margin:0; }
.status-pill { display:inline-flex; align-items:center; gap:8px; border:1px solid rgba(109,141,255,.25);
  color:#cbd6ff; background:rgba(109,141,255,.07); border-radius:30px; padding:8px 12px;
  font-size:10px; letter-spacing:.05em; }
.status-dot { width:7px; height:7px; border-radius:50%; background:#67e8a5;
  box-shadow:0 0 0 4px rgba(103,232,165,.1); }
.notice { border:1px solid rgba(110,231,249,.18); border-left:3px solid var(--cyan);
  background:rgba(110,231,249,.045); color:#b7c7d8; padding:13px 16px; margin:18px 0 24px;
  font-size:12px; line-height:1.7; }
.section-kicker { color:#8293b1; font:700 10px 'DM Mono',monospace; letter-spacing:.18em;
  text-transform:uppercase; margin:28px 0 10px; }
.section-title { color:var(--text); font-size:26px; font-weight:700; letter-spacing:-.05em; margin:0 0 6px; }
.section-copy { color:var(--muted); font-size:13px; line-height:1.8; margin-bottom:20px; }
.metric-card { background:var(--panel); border:1px solid var(--line); padding:19px 20px; min-height:112px; }
.metric-label { color:#8190a6; font:10px 'DM Mono',monospace; letter-spacing:.12em; text-transform:uppercase; }
.metric-value { color:var(--text); font-size:30px; font-weight:700; letter-spacing:-.06em; margin-top:8px; }
.metric-foot { color:#7f8da2; font-size:10px; margin-top:2px; }
.panel { background:var(--panel); border:1px solid var(--line); padding:22px; }
.panel-title { color:var(--text); font-size:16px; font-weight:700; margin-bottom:6px; }
.panel-copy { color:var(--muted); font-size:12px; line-height:1.8; }
.step { display:flex; gap:13px; padding:14px 0; border-bottom:1px solid var(--line); }
.step:last-child { border-bottom:0; }
.step-no { color:var(--blue); font:11px 'DM Mono',monospace; padding-top:2px; }
.step-title { color:#e6ebf4; font-size:13px; font-weight:650; }
.step-copy { color:#8996aa; font-size:11px; line-height:1.6; margin-top:3px; }
div[data-testid="stRadio"] > div { gap:8px; }
div[data-testid="stRadio"] label { background:var(--panel); border:1px solid var(--line);
  padding:9px 15px; border-radius:3px; color:#aeb8c8; font-size:12px; }
div[data-testid="stRadio"] label:has(input:checked) { border-color:rgba(109,141,255,.65);
  background:rgba(109,141,255,.1); color:#fff; }
.stButton>button, .stFormSubmitButton>button, .stDownloadButton>button {
  background:var(--blue); color:#07101e; border:1px solid var(--blue); border-radius:3px;
  font-weight:700; padding:10px 18px; min-height:42px; transition:transform .2s,background .2s;
}
.stButton>button:hover, .stFormSubmitButton>button:hover, .stDownloadButton>button:hover {
  background:#829cff; border-color:#829cff; color:#07101e; transform:translateY(-2px);
}
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
[data-testid="stFileUploader"] section { background:#0b111c!important; border-color:var(--line)!important; color:var(--text)!important; }
[data-testid="stFileUploader"] section { border:1px dashed rgba(109,141,255,.35)!important; }
[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:16px; }
[data-testid="stMetricLabel"] { color:#8190a6!important; }
[data-testid="stMetricValue"] { color:var(--text)!important; }
[data-testid="stDataFrame"] { border:1px solid var(--line); }
.result-card { background:var(--panel); border:1px solid var(--line); padding:25px; }
.result-label { color:#8190a6; font:10px 'DM Mono',monospace; letter-spacing:.14em; }
.result-value { font-size:27px; font-weight:750; letter-spacing:-.05em; margin:9px 0; }
.result-normal { color:var(--green); }
.result-pneumonia { color:#ff9b9b; }
.footer { border-top:1px solid var(--line); margin-top:55px; padding-top:18px;
  display:flex; justify-content:space-between; gap:12px; color:#718097; font:9px 'DM Mono',monospace;
  letter-spacing:.08em; text-transform:uppercase; }
hr { border-color:var(--line)!important; }
@media(max-width:700px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .hero { padding:25px 20px; }
  .hero h1 { font-size:36px; }
  .brand-meta { display:none; }
  .footer { flex-direction:column; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained SVM model...")
def load_model(model_path: str):
    with open(model_path, "rb") as model_file:
        return pickle.load(model_file)


def extract_features(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    grayscale = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if grayscale is None:
        raise ValueError("The uploaded file could not be read as an image.")
    resized = cv2.resize(grayscale, IMAGE_SIZE)
    features = hog(
        resized, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True,
    )
    if features.size != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected HOG vector size: {features.size}. "
            f"The model expects {EXPECTED_FEATURES} features."
        )
    return features.reshape(1, -1), Image.fromarray(resized)


def create_pdf(record: dict) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    pdf.setTitle("Chest X-Ray Classification Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(48, height - 58, "Chest X-Ray AI Classification Report")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(48, height - 80, "Educational machine-learning demonstration")
    y = height - 130
    fields = [
        ("Patient name", record["Patient"]), ("Patient ID", record["Patient ID"]),
        ("Age", record["Age"]), ("Sex", record["Sex"]), ("Date", record["Date"]),
        ("Model output", record["Prediction"]),
        ("Model confidence", f'{record["Confidence"]:.2f}%'),
    ]
    for label, value in fields:
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(48, y, f"{label}:")
        pdf.setFont("Helvetica", 11)
        pdf.drawString(170, y, str(value))
        y -= 25
    y -= 20
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(48, y, "Important limitation")
    y -= 20
    pdf.setFont("Helvetica", 9)
    disclaimer = (
        "This output is generated by an academic machine-learning prototype. "
        "It is not a medical diagnosis, does not replace a radiologist, and "
        "must not be used to make treatment decisions. Model confidence is "
        "not the same as clinical certainty."
    )
    for line in [disclaimer[i:i + 92] for i in range(0, len(disclaimer), 92)]:
        pdf.drawString(48, y, line)
        y -= 14
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def metric_card(label: str, value: str, foot: str):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )


if "history" not in st.session_state:
    st.session_state.history = []
if "latest_record" not in st.session_state:
    st.session_state.latest_record = None

st.markdown("""
<div class="brandbar">
  <div class="brand"><span class="brand-mark">P<span>.</span></span>
    <span>PULMO<span class="brand-sub">.AI</span></span></div>
  <div class="brand-meta">COMPUTER VISION / SVM CLASSIFICATION / RESEARCH DEMO</div>
</div>
<div class="hero">
  <div class="eyebrow">CHEST X-RAY INTELLIGENCE · 01 / WORKSPACE</div>
  <h1>See the image.<br><span>Understand the pattern.</span></h1>
  <p>An experimental chest X-ray classification interface using Histogram of Oriented
  Gradients and a Support Vector Machine. Built as an academic computer-vision project.</p>
</div>
<div class="notice"><b>RESEARCH PROTOTYPE ONLY.</b> This application is not clinically validated and
must not be used for diagnosis or treatment decisions. Results require review by a qualified
healthcare professional. Do not upload identifiable patient records.</div>
""", unsafe_allow_html=True)

page = st.radio(
    "WORKSPACE",
    ["Overview", "New prediction", "Prediction history", "Model details"],
    horizontal=True,
    label_visibility="collapsed",
)

if page == "Overview":
    total = len(st.session_state.history)
    normal_count = sum(r["Prediction"] == "NORMAL" for r in st.session_state.history)
    pneumonia_count = total - normal_count
    st.markdown('<div class="section-kicker">01 / PROJECT OVERVIEW</div><div class="section-title">A focused classification workspace.</div><div class="section-copy">Explore the pipeline, review session activity, or start a new image analysis.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a: metric_card("SESSION PREDICTIONS", str(total), "Current browser session")
    with b: metric_card("NORMAL OUTPUTS", str(normal_count), "Model classification count")
    with c: metric_card("PNEUMONIA OUTPUTS", str(pneumonia_count), "Model classification count")
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">THE PROCESS</div><div class="panel-title">From X-ray to model output</div>
          <div class="step"><div class="step-no">01</div><div><div class="step-title">Image input</div><div class="step-copy">Upload a chest X-ray in PNG or JPEG format.</div></div></div>
          <div class="step"><div class="step-no">02</div><div><div class="step-title">Preprocessing</div><div class="step-copy">Convert to grayscale and resize to 128 × 128 pixels.</div></div></div>
          <div class="step"><div class="step-no">03</div><div><div class="step-title">Feature extraction</div><div class="step-copy">Extract HOG descriptors using 9 orientations and 2 × 2 cell blocks.</div></div></div>
          <div class="step"><div class="step-no">04</div><div><div class="step-title">SVM classification</div><div class="step-copy">The RBF-kernel classifier returns NORMAL or PNEUMONIA with an estimated probability.</div></div></div>
        </div>""", unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">MODEL CONFIGURATION</div><div class="panel-title">Pipeline at a glance</div>
          <p class="panel-copy">CLASSIFIER<br><b style="color:#e6ebf4">Support Vector Machine · RBF</b></p>
          <p class="panel-copy">INPUT DIMENSIONS<br><b style="color:#e6ebf4">128 × 128 pixels</b></p>
          <p class="panel-copy">FEATURE VECTOR<br><b style="color:#e6ebf4">8,100 HOG features</b></p>
          <p class="panel-copy">OUTPUT CLASSES<br><b style="color:#e6ebf4">NORMAL / PNEUMONIA</b></p>
          <p class="panel-copy">MODEL FILE<br><b style="color:#72d9b7">Build / svm_model.pkl</b></p>
        </div>""", unsafe_allow_html=True)
    if st.button("Start a new analysis", type="primary"):
        st.session_state.page_request = "New prediction"
        st.rerun()

elif page == "New prediction":
    st.markdown('<div class="section-kicker">02 / ANALYSIS WORKSPACE</div><div class="section-title">New X-ray analysis.</div><div class="section-copy">Enter optional case details and upload an image to run the trained classifier.</div>', unsafe_allow_html=True)
    with st.form("patient_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            patient_name = st.text_input("Patient / case label", placeholder="e.g. Case 001")
            patient_age = st.number_input("Age", min_value=0, max_value=120, value=25)
        with col2:
            patient_id = st.text_input("Reference ID", placeholder="Optional")
            patient_sex = st.selectbox("Sex", ["Prefer not to say", "Female", "Male"])
        uploaded = st.file_uploader(
            "Chest X-ray image", type=["png", "jpg", "jpeg"],
            help="Upload a clear chest X-ray in PNG or JPEG format.",
        )
        submitted = st.form_submit_button("Run image analysis", type="primary", use_container_width=True)

    if submitted:
        if not uploaded:
            st.error("Please upload a chest X-ray image.")
        elif not MODEL_PATH.exists():
            st.error("The trained model file is missing. Add svm_model.pkl to the Build folder.")
        else:
            try:
                model = load_model(str(MODEL_PATH))
                feature_vector, preview = extract_features(uploaded.getvalue())
                predicted_class = int(model.predict(feature_vector)[0])
                prediction = CLASS_NAMES.get(predicted_class, str(predicted_class))
                if not hasattr(model, "predict_proba"):
                    raise ValueError("The saved SVM model does not support probability estimates.")
                probabilities = model.predict_proba(feature_vector)[0]
                class_order = list(model.classes_)
                confidence = float(probabilities[class_order.index(predicted_class)] * 100)
                record = {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Patient": patient_name.strip() or "Not provided",
                    "Patient ID": patient_id.strip() or "Not provided",
                    "Age": int(patient_age), "Sex": patient_sex,
                    "Prediction": prediction, "Confidence": confidence,
                }
                st.session_state.history.insert(0, record)
                st.session_state.latest_record = record
                st.markdown('<div class="section-kicker">ANALYSIS COMPLETE / MODEL OUTPUT</div>', unsafe_allow_html=True)
                left, right = st.columns([.9, 1.1], gap="large")
                with left:
                    st.image(preview, caption="Preprocessed input · 128 × 128", use_container_width=True)
                with right:
                    result_class = "result-pneumonia" if prediction == "PNEUMONIA" else "result-normal"
                    st.markdown(
                        f'<div class="result-card"><div class="result-label">CLASSIFICATION RESULT</div>'
                        f'<div class="result-value {result_class}">{prediction}</div>'
                        f'<div class="panel-copy">Estimated model probability</div>'
                        f'<div class="metric-value">{confidence:.2f}%</div>'
                        f'<div class="panel-copy">This probability is not clinical certainty.</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(confidence / 100, 0.0), 1.0))
                    st.markdown("<br>", unsafe_allow_html=True)
                    pdf_bytes = create_pdf(record)
                    st.download_button(
                        "Download case report (PDF)", data=pdf_bytes,
                        file_name=f"xray_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf", use_container_width=True,
                    )
                st.caption("The model output is experimental. It must not guide diagnosis, treatment, or clinical decisions.")
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")

elif page == "Prediction history":
    st.markdown('<div class="section-kicker">03 / SESSION LOG</div><div class="section-title">Prediction history.</div><div class="section-copy">Review and export analyses made during this browser session.</div>', unsafe_allow_html=True)
    if st.session_state.history:
        frame = pd.DataFrame(st.session_state.history)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        csv_bytes = frame.to_csv(index=False).encode("utf-8")
        st.download_button("Export session log (CSV)", data=csv_bytes, file_name="prediction_history.csv", mime="text/csv")
    else:
        st.info("No analyses in this session yet. Run a new prediction to populate this log.")
    st.caption("Session history is temporary and clears when the session ends. No patient database is connected.")

elif page == "Model details":
    st.markdown('<div class="section-kicker">04 / TECHNICAL NOTES</div><div class="section-title">Inside the model.</div><div class="section-copy">The deployed interface retains the original preprocessing and trained classifier.</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("""
        <div class="panel"><div class="eyebrow">PREPROCESSING</div><div class="panel-title">Feature engineering</div>
        <p class="panel-copy">Input: grayscale chest X-ray<br>Resize: 128 × 128 pixels<br>Descriptor: Histogram of Oriented Gradients<br>Orientations: 9<br>Pixels per cell: 8 × 8<br>Cells per block: 2 × 2<br>Normalization: L2-Hys<br>Feature length: 8,100</p></div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="panel"><div class="eyebrow">CLASSIFIER</div><div class="panel-title">Support Vector Machine</div>
        <p class="panel-copy">Kernel: Radial Basis Function (RBF)<br>Regularization: C = 1<br>Gamma: scale<br>Class weighting: balanced<br>Probability estimates: enabled<br>Output: NORMAL (0) / PNEUMONIA (1)</p></div>
        """, unsafe_allow_html=True)
    if MODEL_PATH.exists():
        st.success("Trained model file detected.")
    else:
        st.warning("Model file not found in the Build folder.")
    st.caption("Academic machine-learning demonstration. Not clinically validated.")

st.markdown("""
<div class="footer"><span>PULMO.AI · CHEST X-RAY CLASSIFICATION</span>
<span>HOG FEATURE EXTRACTION / SVM RBF</span><span>ACADEMIC RESEARCH PROTOTYPE</span></div>
""", unsafe_allow_html=True)

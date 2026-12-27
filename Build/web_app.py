from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import hmac
import pickle
import time

from ai_edge_litert.interpreter import Interpreter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from supabase import create_client
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from skimage.feature import hog


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "svm_model.pkl"
VALIDATOR_PATH = APP_DIR / "xray_validator.tflite"
IMAGE_SIZE = (128, 128)
EXPECTED_FEATURES = 8100
CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}


st.set_page_config(
    page_title="Pulmo AI | Chest X-Ray Analysis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root { --bg: #0d1117; --panel: #151c26; --panel2: #192331;
            --line: #283545; --muted: #91a0b4; --green: #18a66a; }
    .stApp { background: var(--bg); color: #e8edf4; }
    [data-testid="stHeader"] { background: rgba(13,17,23,.92); }
    .main .block-container { max-width: 1440px; padding: 2rem 2.6rem 3rem; }
    [data-testid="stSidebar"] { background: #111821; border-right: 1px solid #253140; }
    [data-testid="stSidebar"] .block-container { padding-top: 1.7rem; }
    h1,h2,h3 { color: #f5f8fc !important; letter-spacing: -.035em; }
    p, label, .stMarkdown { color: #c5cfdb; }
    .brand { padding: 10px 0 25px; }
    .brand-name { font-size: 27px; font-weight: 850; letter-spacing: -.8px; color: #fff; }
    .brand-name span { color: var(--green); }
    .brand-sub { color: #8493a6; font-size: 10px; letter-spacing: 1.8px; margin-top: 5px; }
    .eyebrow { color: #31c78a; font-size: 11px; font-weight: 800; letter-spacing: 2px; }
    .hero { padding: 30px 32px; border: 1px solid #2b394a; border-radius: 20px;
            background: radial-gradient(circle at 90% 15%, #203c3a 0, transparent 35%),
                        linear-gradient(120deg, #192737, #111923 75%);
            margin: 4px 0 22px; }
    .hero h1 { font-size: clamp(2rem, 4vw, 2.8rem); font-weight: 850; margin: 8px 0; }
    .hero p { color: #aab8c9; max-width: 720px; font-size: 1rem; margin-bottom: 0; line-height: 1.65; }
    .notice { padding: 13px 16px; border: 1px solid #4b4025; border-left: 4px solid #d6a64a;
              border-radius: 12px; background: #211e18; color: #e8d9b7; margin: 0 0 24px; }
    div[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line);
        border-radius: 15px; padding: 17px 19px; }
    div[data-testid="stMetricLabel"] { color: #9eacbd; }
    div[data-testid="stMetricValue"] { color: #f5f8fc; font-weight: 800; }
    .section-kicker { color: #35c58b; font-size: 11px; font-weight: 800; letter-spacing: 1.7px; }
    .info-card { background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
                 padding: 20px; min-height: 125px; }
    .info-card h3 { font-size: 16px; margin: 4px 0 8px; }
    .info-card p { color: var(--muted); font-size: 13px; line-height: 1.55; margin: 0; }
    .step-number { color: #35c58b; font-size: 12px; font-weight: 800; }
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        background: var(--green); color: white; border: 1px solid var(--green);
        border-radius: 10px; min-height: 42px; font-weight: 700; }
    .stButton > button:hover, .stFormSubmitButton > button:hover,
    .stDownloadButton > button:hover { background: #128454; color: white; border-color: #128454; }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background: #141d28; color: #f3f6fa; border-radius: 9px; border-color: #344255; }
    [data-testid="stFileUploader"] { background: #141d28; border: 1px dashed #45566b;
        border-radius: 14px; padding: 12px; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
    hr { border-color: #293747; }
    .muted { color: #91a0b4; font-size: 12px; }
    @media (max-width: 800px) {
      .main .block-container { padding: 1.2rem 1rem 2rem; }
      .hero { padding: 22px 20px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def require_admin_login() -> None:
    """Keep the application and its database-backed pages behind one admin login."""
    if st.session_state.get("admin_authenticated", False):
        return

    lockout_until = float(st.session_state.get("admin_lockout_until", 0))
    seconds_remaining = int(lockout_until - time.time()) + 1
    if seconds_remaining > 0:
        st.error(
            f"Too many failed sign-in attempts. Try again in "
            f"{seconds_remaining} seconds."
        )
        st.stop()

    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">SECURE WORKSPACE</div>
          <h1>Pulmo AI</h1>
          <p>Administrator sign-in is required to access the research workspace.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1, 1.2, 1])
    with center:
        st.markdown("### Administrator login")
        with st.form("admin_login_form"):
            password = st.text_input(
                "Administrator password",
                type="password",
                autocomplete="current-password",
            )
            submitted = st.form_submit_button(
                "Sign in", type="primary", use_container_width=True
            )

        if submitted:
            try:
                expected_password = str(st.secrets["ADMIN_PASSWORD"])
            except Exception:
                st.error(
                    "ADMIN_PASSWORD is missing from Streamlit app Secrets. "
                    "Add it and restart the app."
                )
                st.stop()

            if hmac.compare_digest(password, expected_password):
                st.session_state["admin_authenticated"] = True
                st.session_state["admin_failed_attempts"] = 0
                st.rerun()
            else:
                failed_attempts = int(
                    st.session_state.get("admin_failed_attempts", 0)
                ) + 1
                if failed_attempts >= 5:
                    st.session_state["admin_failed_attempts"] = 0
                    st.session_state["admin_lockout_until"] = time.time() + 300
                    st.error(
                        "Too many failed attempts. Sign-in is locked for "
                        "5 minutes in this browser session."
                    )
                else:
                    st.session_state["admin_failed_attempts"] = failed_attempts
                    st.error(
                        f"Incorrect password. {5 - failed_attempts} "
                        "attempts remaining before a 5-minute lockout."
                    )

    st.stop()


require_admin_login()


@st.cache_resource(show_spinner="Loading the trained SVM model...")
def load_model(model_path: str):
    with open(model_path, "rb") as model_file:
        return pickle.load(model_file)


def extract_features(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Use the same grayscale, resize and HOG settings as model training."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    grayscale = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)

    if grayscale is None:
        raise ValueError("The uploaded file could not be read as an image.")

    resized = cv2.resize(grayscale, IMAGE_SIZE)

    features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    if features.size != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected HOG vector size: {features.size}. "
            f"The model expects {EXPECTED_FEATURES} features."
        )

    preview = Image.fromarray(resized)
    return features.reshape(1, -1), preview


def validate_chest_xray(image_bytes: bytes) -> float:
    """Check whether an uploaded image appears to be a chest X-ray."""
    interpreter = Interpreter(model_path=str(VALIDATOR_PATH))
    interpreter.allocate_tensors()

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image = image.resize((96, 96))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], image_array)
    interpreter.invoke()

    probability = interpreter.get_tensor(
        output_details[0]["index"]
    )[0][0]

    return float(probability)


def create_pdf(record: dict) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    pdf.setTitle("Chest X-Ray Classification Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(48, height - 58, "Chest X-Ray AI Classification Report")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(48, height - 80, "Educational machine-learning demonstration")

    y = height - 130

    fields = [
        ("Patient name", record["Patient"]),
        ("Patient ID", record["Patient ID"]),
        ("Age", record["Age"]),
        ("Sex", record["Sex"]),
        ("Date", record["Date"]),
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

    for line in [
        disclaimer[i:i + 92] for i in range(0, len(disclaimer), 92)
    ]:
        pdf.drawString(48, y, line)
        y -= 14

    pdf.showPage()
    pdf.save()

    return buffer.getvalue()


@st.cache_resource(show_spinner=False)
def get_supabase_client():
    """Create the Supabase client from Streamlit's private app secrets."""
    try:
        project_url = st.secrets["SUPABASE_URL"]
        secret_key = st.secrets["SUPABASE_KEY"]
        return create_client(project_url, secret_key)
    except Exception:
        return None


def load_persistent_history(client) -> list[dict]:
    """Load the most recent demo prediction records from Supabase."""
    if client is None:
        return []

    response = (
        client.table("prediction_history")
        .select("*")
        .order("created_at", desc=True)
        .limit(500)
        .execute()
    )

    records = []
    for row in response.data or []:
        created_at = row.get("created_at")
        if created_at:
            try:
                date_label = datetime.fromisoformat(
                    created_at.replace("Z", "+00:00")
                ).astimezone().strftime("%Y-%m-%d %H:%M")
            except (TypeError, ValueError):
                date_label = str(created_at)
        else:
            date_label = ""

        records.append({
            "Date": date_label,
            "Patient": row.get("patient_name") or "Not provided",
            "Patient ID": row.get("patient_id") or "Not provided",
            "Age": row.get("patient_age"),
            "Sex": row.get("patient_sex") or "Prefer not to say",
            "Prediction": row.get("prediction"),
            "Confidence": float(row.get("confidence") or 0) * 100,
        })

    return records


def save_prediction(client, record: dict) -> None:
    """Save a demo prediction without uploading or storing the X-ray image."""
    if client is None:
        raise RuntimeError(
            "Supabase is not configured. Check SUPABASE_URL and SUPABASE_KEY "
            "in Streamlit app Secrets."
        )

    client.table("prediction_history").insert({
        "patient_name": record["Patient"],
        "patient_id": record["Patient ID"],
        "patient_age": record["Age"],
        "patient_sex": record["Sex"],
        "prediction": record["Prediction"],
        "confidence": float(record["Confidence"]) / 100.0,
    }).execute()


if "history" not in st.session_state:
    st.session_state.history = []

if "latest_record" not in st.session_state:
    st.session_state.latest_record = None

supabase_client = get_supabase_client()
try:
    database_history = load_persistent_history(supabase_client)
    database_ready = supabase_client is not None
    database_error = None
except Exception as exc:
    database_history = []
    database_ready = False
    database_error = str(exc)

history_records = (
    database_history if database_ready else st.session_state.history
)


with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-name">🫁 PULMO<span> AI</span></div>
            <div class="brand-sub">CHEST X-RAY INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Log out", use_container_width=True):
        st.session_state["admin_authenticated"] = False
        st.rerun()

    st.markdown("<div class='section-kicker'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "MAIN MENU",
        ["Overview", "New prediction", "Prediction history", "About the model"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("<div class='section-kicker'>MODEL PIPELINE</div>", unsafe_allow_html=True)
    st.caption("Image validation → Grayscale → 128 × 128 → HOG → SVM")
    st.caption("Classes: NORMAL / PNEUMONIA")
    st.divider()
    st.markdown("<div class='muted'>Academic research prototype · Not for clinical diagnosis</div>", unsafe_allow_html=True)


page_descriptions = {
    "Overview": ("YOUR WORKSPACE", "Welcome to Pulmo AI", "A machine-learning research interface for chest X-ray image validation and experimental classification."),
    "New prediction": ("IMAGE ANALYSIS", "Start a new analysis", "Enter case details and upload a chest X-ray for the research model to process."),
    "Prediction history": ("RECENT ACTIVITY", "Prediction history", "Review and export demo results saved in the database."),
    "About the model": ("TECHNICAL OVERVIEW", "About the model", "Review the image-processing pipeline, classifier configuration and model files."),
}
current_eyebrow, current_title, current_description = page_descriptions[page]
st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">{current_eyebrow}</div>
      <h1>{current_title}</h1>
      <p>{current_description}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    '<div class="notice"><b>Research prototype only.</b> This application '
    'is not clinically validated and must not be used for diagnosis or '
    'treatment decisions. All results require review by a qualified '
    'healthcare professional.</div>',
    unsafe_allow_html=True,
)


if page == "Overview":
    total = len(history_records)
    normal_count = sum(
        r["Prediction"] == "NORMAL" for r in history_records
    )
    pneumonia_count = total - normal_count

    st.markdown("<div class='section-kicker'>SESSION SUMMARY</div>", unsafe_allow_html=True)
    st.subheader("Your analysis at a glance")

    a, b, c = st.columns(3)
    a.metric("Predictions this session", total)
    b.metric("NORMAL outputs", normal_count)
    c.metric("PNEUMONIA outputs", pneumonia_count)

    left_chart, right_chart = st.columns([1.15, 1])
    with left_chart:
        st.markdown("#### Prediction distribution")
        distribution = pd.DataFrame(
            {"Predictions": [normal_count, pneumonia_count]},
            index=["NORMAL", "PNEUMONIA"],
        )
        st.bar_chart(distribution, use_container_width=True, color="#18a66a")
    with right_chart:
        st.markdown("#### System status")
        st.markdown(
            "<div class='info-card'><div class='step-number'>01 · VALIDATION</div>"
            "<h3>Chest X-ray screening</h3><p>LiteRT image validator is checked before classification.</p>"
            "<div class='step-number' style='margin-top:14px'>02 · CLASSIFICATION</div>"
            "<h3>HOG + SVM</h3><p>Accepted images are processed by the saved SVM model.</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-kicker'>WORKFLOW</div>", unsafe_allow_html=True)
    st.markdown("### How Pulmo AI processes an image")

    st.write(
        "Upload a chest X-ray image. The application first checks whether "
        "the image appears to be a chest X-ray. Accepted images are converted "
        "to grayscale, resized to 128 × 128 pixels, processed using HOG "
        "feature extraction, and passed to the saved SVM classifier."
    )

    if database_ready:
        st.success("Supabase connected. Demo prediction history is saved persistently.")
    elif database_error:
        st.warning(
            "Supabase could not be reached. Showing session-only history. "
            f"Database error: {database_error}"
        )
    else:
        st.warning(
            "Supabase is not configured. Add SUPABASE_URL and SUPABASE_KEY "
            "to Streamlit app Secrets to enable persistent demo history."
        )


elif page == "New prediction":
    st.markdown("<div class='section-kicker'>NEW CASE</div>", unsafe_allow_html=True)
    st.subheader("Case information and X-ray upload")

    with st.form("patient_form"):
        col1, col2 = st.columns(2)

        with col1:
            patient_name = st.text_input("Patient name")
            patient_age = st.number_input(
                "Age", min_value=0, max_value=120, value=25
            )

        with col2:
            patient_id = st.text_input("Patient ID")
            patient_sex = st.selectbox(
                "Sex", ["Prefer not to say", "Female", "Male"]
            )

        uploaded = st.file_uploader(
            "Upload chest X-ray",
            type=["png", "jpg", "jpeg"],
            help="Use a clear chest X-ray image in PNG or JPEG format.",
        )

        submitted = st.form_submit_button(
            "Analyse X-ray", type="primary"
        )

    if submitted:
        if not uploaded:
            st.error("Please upload a chest X-ray image.")

        elif not MODEL_PATH.exists():
            st.error(
                "The trained model file is missing. Add svm_model.pkl to the "
                "Build folder in this repository, then redeploy the app."
            )

        elif not VALIDATOR_PATH.exists():
            st.error("The chest X-ray validation model is missing.")

        else:
            try:
                image_bytes = uploaded.getvalue()

                with st.spinner("Checking whether this is a chest X-ray..."):
                    xray_probability = validate_chest_xray(image_bytes)

                if xray_probability < 0.5:
                    st.error(
                        "This image does not appear to be a chest X-ray. "
                        "Please upload a valid chest X-ray image."
                    )
                    st.stop()

                st.success("Chest X-ray image check passed.")

                with st.spinner("Analysing chest X-ray..."):
                    model = load_model(str(MODEL_PATH))
                    feature_vector, preview = extract_features(image_bytes)

                    predicted_class = int(model.predict(feature_vector)[0])
                    prediction = CLASS_NAMES.get(
                        predicted_class, str(predicted_class)
                    )

                    if not hasattr(model, "predict_proba"):
                        raise ValueError(
                            "The saved SVM model does not support probability estimates."
                        )

                    probabilities = model.predict_proba(feature_vector)[0]
                    class_order = list(model.classes_)

                    confidence = float(
                        probabilities[class_order.index(predicted_class)] * 100
                    )

                record = {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Patient": patient_name.strip() or "Not provided",
                    "Patient ID": patient_id.strip() or "Not provided",
                    "Age": int(patient_age),
                    "Sex": patient_sex,
                    "Prediction": prediction,
                    "Confidence": confidence,
                }

                st.session_state.history.insert(0, record)
                st.session_state.latest_record = record

                if supabase_client is not None:
                    try:
                        save_prediction(supabase_client, record)
                        st.success("Demo prediction saved to the database.")
                    except Exception as database_exc:
                        st.warning(
                            "Prediction completed, but it could not be saved "
                            f"to Supabase: {database_exc}"
                        )
                else:
                    st.warning(
                        "Prediction completed, but persistent history is unavailable "
                        "because Supabase is not connected."
                    )

                left, right = st.columns([1, 1])

                with left:
                    st.image(
                        preview,
                        caption="Preprocessed X-ray (128 × 128)",
                        use_container_width=True,
                    )

                with right:
                    st.markdown("### Model output")

                    if prediction == "PNEUMONIA":
                        st.error("PNEUMONIA pattern classified")
                    else:
                        st.success("NORMAL pattern classified")

                    st.metric("Model confidence", f"{confidence:.2f}%")
                    st.progress(max(0.0, min(confidence / 100.0, 1.0)))
                    st.caption(
                        "This bar visualizes the model's estimated class probability. "
                        "It is not a measure of clinical certainty or diagnostic reliability."
                    )
                    st.markdown(
                        "<div class='info-card'><div class='step-number'>NEXT STEP</div>"
                        "<h3>Professional review required</h3>"
                        "<p>This experimental output must be interpreted by a qualified "
                        "healthcare professional alongside the original image and clinical context.</p></div>",
                        unsafe_allow_html=True,
                    )

                pdf_bytes = create_pdf(record)

                st.download_button(
                    "Download PDF report",
                    data=pdf_bytes,
                    file_name=(
                        f"xray_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                    ),
                    mime="application/pdf",
                )

            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")


elif page == "Prediction history":
    st.markdown("<div class='section-kicker'>SESSION RECORDS</div>", unsafe_allow_html=True)
    st.subheader("Your recent analyses")

    if history_records:
        frame = pd.DataFrame(history_records)
        filter_col, search_col = st.columns([1, 2])
        with filter_col:
            prediction_filter = st.selectbox(
                "Filter by output", ["All", "NORMAL", "PNEUMONIA"]
            )
        with search_col:
            patient_search = st.text_input(
                "Search patient or ID", placeholder="Enter a name or patient ID"
            )

        visible = frame.copy()
        if prediction_filter != "All":
            visible = visible[visible["Prediction"] == prediction_filter]
        if patient_search.strip():
            term = patient_search.strip().lower()
            visible = visible[
                visible["Patient"].astype(str).str.lower().str.contains(term, na=False)
                | visible["Patient ID"].astype(str).str.lower().str.contains(term, na=False)
            ]

        st.caption(f"Showing {len(visible)} of {len(frame)} saved demo records")
        st.dataframe(
            visible,
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = frame.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Export history as CSV",
            data=csv_bytes,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

    else:
        st.info("No saved demo predictions were found yet.")


elif page == "About the model":
    st.markdown("<div class='section-kicker'>MODEL DETAILS</div>", unsafe_allow_html=True)
    st.subheader("Classifier and preprocessing pipeline")

    st.write(
        "- Classifier: Support Vector Machine (RBF kernel)\n"
        "- Input: grayscale chest X-ray\n"
        "- Image size: 128 × 128 pixels\n"
        "- Feature extraction: HOG, 9 orientations\n"
        "- Pixels per cell: 8 × 8\n"
        "- Cells per block: 2 × 2\n"
        "- Block normalization: L2-Hys\n"
        "- Output classes: NORMAL (0), PNEUMONIA (1)"
    )

    if MODEL_PATH.exists():
        st.success("SVM model file found in the Build folder.")
    else:
        st.warning(
            "SVM model file not found. Place svm_model.pkl in the Build folder."
        )

    if VALIDATOR_PATH.exists():
        st.success("Chest X-ray validator file found.")
    else:
        st.warning("Chest X-ray validator file not found.")

    st.caption(
        "The web interface is separate from the original Tkinter interface. "
        "The trained SVM model and its HOG feature pipeline are retained."
    )

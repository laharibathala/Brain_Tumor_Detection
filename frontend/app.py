
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

from PIL import Image
from io import BytesIO
from datetime import datetime


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "page" not in st.session_state:
    st.session_state.page = "Home"


# --------------------------------------------------
# CUSTOM CSS - PURPLE PINK BLACK THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(circle at 10% 10%, #45204f 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #59213e 0%, transparent 35%),
        linear-gradient(135deg, #100d16, #1d1423, #211321);
    color: #ffffff;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17101e, #2b1830, #35192d);
    border-right: 1px solid #754477;
}

[data-testid="stSidebar"] * {
    color: #fce7f3;
}

/* Headings */
h1, h2, h3, h4 {
    color: #f5d0fe !important;
    font-weight: 750 !important;
}

/* General text */
p, label, li {
    color: #f3e8f7;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #482052, #792c68, #a33b70);
    padding: 42px 35px;
    border-radius: 25px;
    margin-bottom: 28px;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: 0 12px 35px rgba(0,0,0,0.35);
}

.hero h1 {
    color: white !important;
    font-size: 40px;
    margin-bottom: 12px;
}

.hero p {
    color: #fce7f3;
    font-size: 17px;
}

/* Cards */
.custom-card {
    background: linear-gradient(145deg, #382442, #24192e);
    border: 1px solid #80518b;
    border-radius: 20px;
    padding: 24px;
    min-height: 150px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
    margin-bottom: 15px;
    transition: 0.3s;
}

.custom-card:hover {
    border-color: #ec8bc6;
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(192,38,211,0.2);
}

.card-icon {
    font-size: 32px;
    margin-bottom: 12px;
}

.card-title {
    color: #f5d0fe;
    font-size: 19px;
    font-weight: bold;
    margin-bottom: 8px;
}

.card-description {
    color: #e9d5f0;
    font-size: 14px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #a21caf, #db2777);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1.4rem;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #c026d3, #f472b6);
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(236,72,153,0.35);
    border: none;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(54, 31, 64, 0.8);
    border: 2px dashed #c084fc;
    border-radius: 18px;
    padding: 18px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #42264b, #2a1c35);
    border: 1px solid #9d5eaa;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #e9d5ff !important;
}

[data-testid="stMetricValue"] {
    color: #f9a8d4 !important;
}

/* Radio buttons */
.stRadio label {
    color: #fce7f3 !important;
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background-color: #35233e;
    border-color: #a855a8;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #392044, #572443);
    border: 1px solid #d16ba5;
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
}

.result-title {
    color: #f9a8d4;
    font-size: 28px;
    font-weight: bold;
}

.result-value {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin: 12px 0;
}

/* Notice */
.notice {
    background: rgba(120, 53, 85, 0.25);
    border-left: 4px solid #ec4899;
    border-radius: 10px;
    padding: 15px;
    color: #fce7f3;
    margin-top: 18px;
}

/* Footer */
.footer {
    text-align: center;
    color: #d8b4e2;
    padding: 25px;
    margin-top: 35px;
    border-top: 1px solid #68416f;
}

/* Divider */
hr {
    border-color: #68416f;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #80518b;
    border-radius: 12px;
}

/* Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #c026d3, #ec4899);
}

/* Image */
[data-testid="stImage"] img {
    border-radius: 15px;
}

/* Expander */
[data-testid="stExpander"] {
    background: rgba(54, 31, 64, 0.6);
    border: 1px solid #80518b;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

API_URL = "http://127.0.0.1:8001/predict"


def show_card(icon, title, description):
    st.markdown(f"""
    <div class="custom-card">
        <div class="card-icon">{icon}</div>
        <div class="card-title">{title}</div>
        <div class="card-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def show_footer():
    st.markdown("""
    <div class="footer">
        🧠 NeuroScan AI | Brain Tumor Detection System<br>
        Built using Python, TensorFlow, ResNet50 and Streamlit
        <br><br>
        <small>Educational project only | Not a medical diagnostic tool</small>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:20px 5px;">
        <div style="font-size:55px;">🧠</div>
        <h2 style="color:#f0abfc !important;">NeuroScan AI</h2>
        <p style="font-size:13px;">Intelligent MRI Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    pages = [
        "Home",
        "MRI Analysis",
        "Prediction History",
        "Model Performance",
        "About Project"
    ]

    selected_page = st.radio(
        "NAVIGATION",
        pages,
        key="page"
    )

    st.markdown("---")

    st.markdown("### ⚙️ Project Information")

    st.markdown("""
    **Model:** ResNet50

    **Framework:** TensorFlow

    **Frontend:** Streamlit

    **Backend:** FastAPI

    **Task:** Binary Classification
    """)

    st.markdown("---")

    st.caption("Version 1.0.0")
    st.caption("Developed with 💜")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if selected_page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>🧠 Welcome to NeuroScan AI</h1>
        <p>
        Advanced Brain MRI Image Classification System
        powered by Deep Learning and ResNet50.
        </p>
        <p>
        Upload an MRI image and explore the model's
        educational prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## ✨ Project Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        show_card(
            "🔬",
            "MRI Analysis",
            "Upload brain MRI images and receive a model prediction."
        )

    with col2:
        show_card(
            "🤖",
            "Deep Learning",
            "Uses transfer learning with the ResNet50 architecture."
        )

    with col3:
        show_card(
            "📊",
            "Model Evaluation",
            "Explore accuracy, precision, recall and F1-score."
        )

    st.markdown("## 📈 Model Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Selected Model", "ResNet50")

    with col2:
        st.metric("Test Accuracy", "98.46%")

    with col3:
        st.metric("Classes", "2")

    with col4:
        st.metric("Input Size", "224 × 224")

    st.markdown("---")

    st.markdown("## 🚀 Start Your Analysis")

    st.write(
        "Navigate to MRI Analysis to upload an image and run a prediction."
    )

    if st.button("Open MRI Analysis →"):
        st.session_state.page = "MRI Analysis"
        st.rerun()

    st.markdown("""
    <div class="notice">
    ⚠️ This application is developed for educational and project
    demonstration purposes. Predictions must not be used for
    medical diagnosis or treatment decisions.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# MRI ANALYSIS PAGE
# --------------------------------------------------

elif selected_page == "MRI Analysis":

    st.markdown("""
    <div class="hero">
        <h1>🔬 Brain MRI Analysis</h1>
        <p>Upload your MRI image to perform AI-based classification.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 📤 Upload MRI Image")

    uploaded_file = st.file_uploader(
        "Choose an MRI image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG or PNG brain MRI image."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1.1, 1])

        with col1:
            st.markdown("### 🖼️ Uploaded MRI Image")
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with col2:
            st.markdown("### 📋 Image Information")

            st.markdown(f"""
            <div class="custom-card">
                <p><b>Filename:</b> {uploaded_file.name}</p>
                <p><b>Dimensions:</b> {image.width} × {image.height}</p>
                <p><b>Format:</b> {image.format or "Image"}</p>
                <p><b>Color Mode:</b> {image.mode}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### ⚡ Run AI Analysis")

            if st.button("🔍 Analyze MRI Image", use_container_width=True):

                with st.spinner("AI model is analyzing the MRI image..."):

                    try:
                        uploaded_file.seek(0)

                        response = requests.post(
                            API_URL,
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type
                                )
                            },
                            timeout=300
                        )

                        if response.status_code == 200:

                            result = response.json()

                            st.session_state.prediction_result = result

                            history_item = {
                                "Date & Time": datetime.now().strftime(
                                    "%d-%m-%Y %H:%M:%S"
                                ),
                                "Filename": uploaded_file.name,
                                "Prediction": result["prediction"].upper(),
                                "Confidence": result["confidence"]
                            }

                            st.session_state.prediction_history.insert(
                                0, history_item
                            )

                            st.success("Analysis completed successfully!")

                        else:
                            try:
                                error_message = response.json().get(
                                    "detail", "Prediction failed."
                                )
                            except ValueError:
                                error_message = response.text

                            st.error(f"API Error: {error_message}")

                    except requests.exceptions.Timeout:
                        st.error(
                            "Prediction timed out. Please try again."
                        )

                    except requests.exceptions.ConnectionError:
                        st.error(
                            "Cannot connect to the backend. "
                            "Please start FastAPI on port 8001."
                        )

                    except Exception as e:
                        st.error(f"Unexpected error: {str(e)}")

        # Display prediction result
        if st.session_state.prediction_result is not None:

            result = st.session_state.prediction_result

            st.markdown("---")
            st.markdown("## 📊 AI Prediction Results")

            prediction = result["prediction"].upper()
            confidence = float(result["confidence"])

            if prediction == "TUMOR":
                icon = "⚠️"
            else:
                icon = "✅"

            st.markdown(f"""
            <div class="result-card">
                <div style="font-size:45px;">{icon}</div>
                <div class="result-title">Model Prediction</div>
                <div class="result-value">{prediction}</div>
                <p style="font-size:18px;">
                    Confidence: <b>{confidence:.2f}%</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### Confidence Score")

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.markdown("""
            <div class="notice">
                ⚠️ <b>Important Medical Disclaimer:</b><br>
                This is an educational AI model. Its prediction is not
                a medical diagnosis. Please consult a qualified
                radiologist or doctor for MRI interpretation.
            </div>
            """, unsafe_allow_html=True)


# --------------------------------------------------
# PREDICTION HISTORY PAGE
# --------------------------------------------------

elif selected_page == "Prediction History":

    st.markdown("""
    <div class="hero">
        <h1>📜 Prediction History</h1>
        <p>View your previous MRI image analysis results.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.prediction_history

    if history:

        df = pd.DataFrame(history)

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Predictions", len(df))

        with col2:
            tumor_count = sum(
                1 for item in history
                if item["Prediction"] == "TUMOR"
            )
            st.metric("Tumor Class Predictions", tumor_count)

        st.markdown("## 📋 Analysis Records")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv_data,
            file_name="brain_tumor_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.prediction_history = []
            st.session_state.prediction_result = None
            st.rerun()

    else:

        st.markdown("""
        <div class="custom-card" style="text-align:center;">
            <div style="font-size:45px;">📂</div>
            <h3>No Prediction History Found</h3>
            <p>Upload an MRI image to start your first analysis.</p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif selected_page == "Model Performance":

    st.markdown("""
    <div class="hero">
        <h1>📊 Model Performance</h1>
        <p>Compare Custom CNN and ResNet50 evaluation results.</p>
    </div>
    """, unsafe_allow_html=True)

    performance_data = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Custom CNN": [
            86.67,
            84.51,
            89.74,
            87.04
        ],
        "ResNet50": [
            98.46,
            98.14,
            98.79,
            98.46
        ]
    })

    st.markdown("## 🏆 Model Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Custom CNN Accuracy",
            "86.67%"
        )

    with col2:
        st.metric(
            "ResNet50 Accuracy",
            "98.46%",
            delta="11.79 percentage points"
        )

    st.markdown("### 📈 Performance Comparison Chart")

    chart_df = performance_data.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score"
    )

    fig = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text="Score",
        color_discrete_sequence=[
            "#c084fc",
            "#ec4899"
        ],
        title="Custom CNN vs ResNet50"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        paper_bgcolor="#211728",
        plot_bgcolor="#211728",
        font_color="#fce7f3",
        title_font_color="#f0abfc",
        yaxis_range=[0, 110],
        legend_title="Model",
        margin=dict(t=70, b=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### 📋 Detailed Metrics")

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    <div class="notice">
        <b>Observation:</b><br>
        ResNet50 achieved higher scores than the Custom CNN
        on the reported test evaluation. These are project
        evaluation results, not clinical validation results.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif selected_page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>💜 About NeuroScan AI</h1>
        <p>Brain Tumor Detection using Deep Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🎯 Project Objective")

    st.write("""
    The objective of this project is to build an educational
    brain MRI image classification system using deep learning.

    The application uses a ResNet50 transfer learning model
    to classify uploaded MRI images into two categories:
    """)

    col1, col2 = st.columns(2)

    with col1:
        show_card(
            "✅",
            "No Tumor",
            "The model predicts the no tumor class."
        )

    with col2:
        show_card(
            "⚠️",
            "Tumor",
            "The model predicts the tumor class."
        )

    st.markdown("## 🛠️ Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        show_card(
            "🐍",
            "Python",
            "Programming language"
        )

    with tech2:
        show_card(
            "🧠",
            "TensorFlow / Keras",
            "Deep learning framework"
        )

    with tech3:
        show_card(
            "📊",
            "ResNet50",
            "Transfer learning architecture"
        )

    tech4, tech5, tech6 = st.columns(3)

    with tech4:
        show_card(
            "🌐",
            "FastAPI",
            "Backend API"
        )

    with tech5:
        show_card(
            "🎨",
            "Streamlit",
            "Interactive frontend"
        )

    with tech6:
        show_card(
            "📈",
            "Plotly",
            "Performance visualization"
        )

    st.markdown("## 🔄 Project Workflow")

    st.markdown("""
    1. Upload brain MRI image.
    2. Read and preprocess the image.
    3. Send the image to the FastAPI backend.
    4. Load the trained ResNet50 model.
    5. Generate a binary classification prediction.
    6. Display the predicted class and model confidence.
    """)

    st.markdown("""
    <div class="notice">
        ⚠️ This application is a student/educational project.
        It is not approved for clinical use and must not replace
        professional medical evaluation.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

show_footer()

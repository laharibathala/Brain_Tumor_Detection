
import streamlit as st
import requests
from PIL import Image
from io import BytesIO

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# API CONFIGURATION
# --------------------------------

API_URL = "https://brain-tumor-api-lahari.onrender.com/predict"

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #100b18, #21112c, #120d1b);
    color: white;
}

[data-testid="stSidebar"] {
    background: #1b1025;
    border-right: 1px solid #633b76;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #e6a8ff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #d5b5e8;
    font-size: 17px;
    margin-bottom: 30px;
}

.section-box {
    background: #241630;
    border: 1px solid #75448a;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 20px;
}

.result-box {
    background: #2b1938;
    border: 1px solid #bd75dc;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.tumor {
    color: #ff7777;
    font-size: 32px;
    font-weight: bold;
}

.no-tumor {
    color: #8ff0bd;
    font-size: 32px;
    font-weight: bold;
}

.info-text {
    color: #d8c5e5;
    font-size: 14px;
}

.stButton > button {
    background: linear-gradient(90deg, #a64ac9, #e879c5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #c15ce8, #f08bd4);
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #241630;
    border: 1px dashed #bd75dc;
    border-radius: 12px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #b99acb;
    font-size: 13px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:
    st.markdown("## 🧠 Brain Tumor AI")
    st.markdown("---")

    st.markdown("### Project Information")
    st.write("**Model:** ResNet50")
    st.write("**Inference:** ONNX Runtime")
    st.write("**Backend:** FastAPI")
    st.write("**Frontend:** Streamlit")

    st.markdown("---")

    st.markdown("### Features")
    st.write("📤 MRI Image Upload")
    st.write("🔍 AI Image Classification")
    st.write("📊 Prediction Confidence")
    st.write("⚡ Live API Integration")

    st.markdown("---")

    st.markdown("### API Status")
    st.markdown(
        "[Open Live API Documentation](https://brain-tumor-api-lahari.onrender.com/docs)"
    )

# --------------------------------
# MAIN HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">🧠 Brain Tumor Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'MRI Brain Image Classification using ResNet50 Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# --------------------------------
# INTRODUCTION
# --------------------------------

st.markdown("""
<div class="section-box">

### 🔬 About This Project

This application uses a trained ResNet50 deep learning model
to classify uploaded brain MRI images into two categories:

- **Tumor**
- **No Tumor**

Upload an MRI image to receive an AI-generated prediction
and confidence score.

</div>
""", unsafe_allow_html=True)

# --------------------------------
# IMAGE UPLOAD SECTION
# --------------------------------

left_col, right_col = st.columns([1, 1])

with left_col:

    st.markdown("### 📤 Upload MRI Image")

    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded MRI Image",
                use_container_width=True
            )

            st.success("MRI image uploaded successfully!")

        except Exception as e:
            st.error(f"Unable to read image: {e}")
            image = None

    else:
        image = None

with right_col:

    st.markdown("### 📋 Image Information")

    if uploaded_file is not None and image is not None:

        st.write(f"**Filename:** {uploaded_file.name}")
        st.write(f"**Image dimensions:** {image.width} × {image.height}")
        st.write(f"**Image format:** {uploaded_file.type}")

        st.info("Your MRI image is ready for AI analysis.")

    else:
        st.info("Please upload an MRI image to view its information.")

# --------------------------------
# PREDICTION SECTION
# --------------------------------

st.markdown("---")
st.markdown("### 🚀 Run AI Analysis")

if uploaded_file is not None and image is not None:

    if st.button("🔍 Analyze MRI Image", use_container_width=True):

        try:
            with st.spinner(
                "Analyzing MRI image... Please wait. "
                "The free API may take a little time to wake up."
            ):

                file_bytes = uploaded_file.getvalue()

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            file_bytes,
                            uploaded_file.type or "image/jpeg"
                        )
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

            if result.get("success"):

                prediction = str(
                    result.get("prediction", "Unknown")
                ).lower()

                confidence = float(
                    result.get("confidence", 0)
                )

                st.markdown("---")
                st.markdown("## 📊 AI Prediction Results")

                st.markdown(
                    '<div class="result-box">',
                    unsafe_allow_html=True
                )

                if prediction == "tumor":

                    st.markdown(
                        '<div class="tumor">⚠️ TUMOR</div>',
                        unsafe_allow_html=True
                    )

                    st.warning(
                        "The model classified this MRI image "
                        "as the tumor class."
                    )

                elif prediction == "no tumor":

                    st.markdown(
                        '<div class="no-tumor">✅ NO TUMOR</div>',
                        unsafe_allow_html=True
                    )

                    st.success(
                        "The model classified this MRI image "
                        "as the no-tumor class."
                    )

                else:
                    st.write(f"**Prediction:** {prediction}")

                st.markdown(
                    f"### Confidence: {confidence:.2f}%"
                )

                st.progress(
                    max(0.0, min(confidence / 100, 1.0))
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

                st.markdown("### 📄 Prediction Details")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Class",
                        prediction.upper()
                    )

                with col2:
                    st.metric(
                        "Confidence",
                        f"{confidence:.2f}%"
                    )

                st.caption(
                    f"Filename: {result.get('filename', uploaded_file.name)}"
                )

                st.info(
                    result.get(
                        "notice",
                        "Educational demonstration only. "
                        "Not a medical diagnosis."
                    )
                )

            else:
                st.error("The API did not return a successful prediction.")

        except requests.exceptions.Timeout:
            st.error(
                "Request timed out. Render's free service may be waking up. "
                "Please try again."
            )

        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the prediction server. "
                "Please check your internet connection and try again."
            )

        except requests.exceptions.HTTPError as e:
            st.error(f"API HTTP error: {e}")

        except Exception as e:
            st.error(f"Something went wrong: {e}")

else:
    st.warning("⬆️ Please upload an MRI image before starting the analysis.")

# --------------------------------
# MEDICAL DISCLAIMER
# --------------------------------

st.markdown("---")

st.markdown("""
<div class="section-box">

### ⚠️ Medical Disclaimer

This project is developed for educational and demonstration purposes only.

The AI-generated prediction is not a medical diagnosis.
It should not be used to make medical decisions.

Always consult a qualified medical professional
for proper diagnosis and treatment.

</div>
""", unsafe_allow_html=True)

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("""
<div class="footer">

Developed using Python | Streamlit | FastAPI | ResNet50 | ONNX Runtime

Brain Tumor Detection — Deep Learning Project

</div>
""", unsafe_allow_html=True)

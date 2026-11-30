# 🧠 Brain Tumor Detection using ResNet50

### MRI Brain Image Classification using Deep Learning

## 🚀 Live Demo

**Try the application here:**

👉 [Click Here – Brain Tumor Detection Live App](https://lahari-brain-tumor-final.streamlit.app/)

## 🔗 Project Links

- 🌐 **Live Application:** [Brain Tumor Detection](https://lahari-brain-tumor-final.streamlit.app/)
- 💻 **GitHub Repository:** [View Source Code](https://github.com/laharibathala/Brain_Tumor_Detection)
- ⚡ **FastAPI Backend:** [API Documentation](https://brain-tumor-api-lahari.onrender.com/docs)

## 📌 About the Project

This project uses Deep Learning and the ResNet50 architecture to classify brain MRI images into two categories:

- Tumor
- No Tumor

Users can upload MRI images and receive an AI-generated prediction with a confidence score.

## 🛠️ Technologies Used

- Python
- TensorFlow & Keras
- ResNet50
- ONNX Runtime
- FastAPI
- Streamlit
- NumPy
- Pillow
- Git & GitHub
- Render
- Streamlit Community Cloud

## ✨ Features

- 📤 MRI Image Upload
- 🖼️ MRI Image Preview
- 🔍 AI Image Classification
- 📊 Prediction Confidence Score
- ⚡ ONNX Runtime Inference
- 🔗 FastAPI Integration
- 🌐 Live Web Application

## 🏗️ Project Architecture

```text
User
  |
  v
Streamlit Frontend
  |
  v
FastAPI Backend
  |
  v
ONNX Runtime
  |
  v
ResNet50 Model
  |
  v
Prediction + Confidence
  |
  v
Streamlit Result Display
```

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 98.46% |
| Precision | 98.14% |
| Recall | 98.79% |
| F1-Score | 98.46% |

*Results are from the project's test dataset and do not establish clinical accuracy.*

## 🚀 How to Run

**Clone the repository:**

```bash
git clone https://github.com/laharibathala/Brain_Tumor_Detection.git
```

**Install dependencies:**

```bash
pip install -r requirements.txt
pip install -r frontend/requirements.txt
```

**Run Backend:**

```bash
cd backend
uvicorn main:app --reload --port 8001
```

**Run Frontend** (from the project root, in another terminal):

```bash
streamlit run frontend/app.py
```

## 💡 Key Learning Outcomes

- Deep Learning and Transfer Learning
- ResNet50 Model Implementation
- MRI Image Classification
- ONNX Model Conversion and Inference
- REST API Development using FastAPI
- Streamlit Application Development
- Cloud Deployment and API Integration

## ⚠️ Medical Disclaimer

This project is developed for educational and demonstration purposes only. It is not a clinically validated diagnostic system and must not be used for medical decisions. Always consult a qualified medical professional.

## 👩‍💻 Developer

**Lahari Bathala**

B.Tech Graduate | Aspiring Data Scientist

**Skills:** Python | SQL | Machine Learning | Deep Learning | NLP | Data Analysis

---

⭐ Thank you for visiting my project!

**Developed using Python, Deep Learning and AI.**

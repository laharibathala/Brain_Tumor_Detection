# 🧠 Brain Tumor Detection using Deep Learning

An educational Brain MRI Image Classification project using **Custom CNN, ResNet50, TensorFlow, FastAPI and Streamlit**.

## 📌 Project Overview

This project uses deep learning to classify brain MRI images into two categories:

- Tumor
- No Tumor

The application allows users to upload MRI images and view the model's predicted class and confidence score through an interactive web interface.

## ✨ Features

- MRI image upload and preview
- Brain MRI binary classification
- ResNet50 transfer learning
- Custom CNN model comparison
- Prediction confidence display
- Prediction history
- Model performance visualization
- FastAPI backend
- Streamlit frontend
- Elegant purple and pink UI

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow / Keras | Deep Learning |
| ResNet50 | Transfer Learning |
| CNN | Image Classification |
| NumPy | Numerical Processing |
| Pandas | Data Analysis |
| Scikit-learn | Model Evaluation |
| FastAPI | Backend API |
| Streamlit | Frontend |
| Plotly | Visualization |

## 📊 Model Performance

Evaluation results on the project's test dataset:

| Metric | Custom CNN | ResNet50 |
|---|---:|---:|
| Accuracy | 86.67% | 98.46% |
| Precision | 84.51% | 98.14% |
| Recall | 89.74% | 98.79% |
| F1 Score | 87.04% | 98.46% |

ResNet50 was selected as the application model based on these evaluation results.

## 📁 Project Structure

```text
Brain_Tumor_Detection/
│
├── backend/
│   ├── main.py
│   └── predictor.py
│
├── frontend/
│   └── app.py
│
├── ml/
│   ├── inspect_dataset.py
│   ├── check_images.py
│   ├── data_preprocessing.py
│   ├── train_cnn.py
│   ├── evaluate.py
│   ├── train_resnet50.py
│   └── evaluate_resnet50.py
│
├── models/
│   ├── best_cnn_model.keras
│   ├── final_cnn_model.keras
│   ├── best_resnet50_model.keras
│   └── final_resnet50_model.keras
│
├── dataset/
├── outputs/
├── sample_images/
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Brain_Tumor_Detection
```

### 2. Create virtual environment

```bash
python -m venv myenv
```

### 3. Activate environment on Windows

```bash
myenv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start FastAPI backend

```bash
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

### 6. Start Streamlit frontend

Open another terminal:

```bash
cd Brain_Tumor_Detection
myenv\Scripts\activate
python -m streamlit run frontend/app.py
```

### 7. Open application

```text
http://localhost:8501
```

## 🧪 Sample Predictions

| MRI Image Class | Example Model Output |
|---|---|
| Tumor | TUMOR |
| No Tumor | NO TUMOR |

## 🎯 Learning Outcomes

- Image preprocessing
- CNN model development
- Transfer learning with ResNet50
- Model evaluation
- Building REST APIs
- Integrating ML models with web applications
- Creating interactive dashboards

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. It is not a clinically validated diagnostic system. Model predictions must not be used to make medical decisions. Always consult a qualified medical professional for MRI interpretation.

## 👩‍💻 Author

**Lahari Bathala**

B.Tech Graduate | Aspiring Data Scientist

Skills: Python | Machine Learning | Deep Learning | NLP | SQL | Data Analysis

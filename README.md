# 🏥 Disease Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-black?logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An end-to-end **AI/ML web application** that predicts the likelihood of **Diabetes** and **Heart Disease** using patient health metrics — built with Python, scikit-learn, and Flask.

---

## 🌟 Features

| Feature | Details |
|---|---|
| 🤖 **Multiple ML Models** | Logistic Regression, Random Forest, Gradient Boosting, SVM |
| 🏆 **Auto-selection** | Best model chosen by 5-fold cross-validated ROC-AUC |
| 🌐 **Live Web App** | Premium dark-mode UI with instant predictions |
| 📊 **Evaluation Plots** | Confusion Matrix, ROC Curve, Feature Importance |
| 💉 **Diabetes** | 8 clinical features — PIMA-style dataset |
| ❤️ **Heart Disease** | 11 clinical features — Cleveland-style dataset |

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.8+ |
| Machine Learning | scikit-learn, NumPy, pandas |
| Web Framework | Flask |
| Visualization | Matplotlib, Seaborn |
| Model Serialization | Joblib |
| Frontend | HTML5, CSS3 (Glassmorphism + Dark Mode), Vanilla JS |

---

## 📁 Project Structure

```
disease-prediction/
├── data/                       ← Auto-generated CSV datasets
│   ├── diabetes.csv
│   └── heart_disease.csv
│
├── models/                     ← Trained model bundles (.pkl) + metrics (.json)
│   ├── diabetes_model.pkl
│   └── heart_disease_model.pkl
│
├── plots/                      ← Evaluation plots (PNG)
│   ├── diabetes_confusion_matrix.png
│   ├── diabetes_roc_curve.png
│   ├── diabetes_feature_importance.png
│   ├── heart_disease_confusion_matrix.png
│   └── heart_disease_roc_curve.png
│
├── src/
│   ├── generate_data.py        ← Realistic synthetic dataset generation
│   ├── train.py                ← Train all models, compare, save best
│   └── evaluate.py             ← Generate evaluation plots
│
├── templates/
│   └── index.html              ← Premium dark-mode Web UI
│
├── app.py                      ← Flask web server
├── run.bat                     ← ✅ One-click launcher (Windows)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### ⚡ Quick Start (Windows — One Click!)
> **The easiest way to run the project on Windows:**
> 1. Clone the repository (see Step 1 below)
> 2. Simply **double-click `run.bat`** in the project folder
> 3. Open **http://127.0.0.1:5000** in your browser

---

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/disease-prediction.git
cd disease-prediction
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate Data & Train Models
```bash
# Step 1 — Generate synthetic datasets
python src/generate_data.py

# Step 2 — Train all models and save the best one
python src/train.py

# Step 3 (Optional) — Generate evaluation plots
python src/evaluate.py
```

### 5. Launch the Web App
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## 🎯 How It Works

```
Patient Data Input
       │
       ▼
  Feature Validation & Preprocessing (StandardScaler)
       │
       ▼
  ML Model (best of 4 classifiers)
       │
       ▼
  Prediction + Probability Score
       │
       ▼
  Web UI Result Card
```

1. **Data Generation** — Synthetic datasets are created with realistic statistical distributions matching well-known clinical datasets.
2. **Training** — Four classifiers are trained and compared using 5-fold CV ROC-AUC. The best is serialized via `joblib`.
3. **Inference** — The Flask API receives patient data as JSON, preprocesses it, and returns a prediction + probability.
4. **UI** — The frontend renders an animated probability ring and verdict card.

---

## 📊 Model Performance

> Actual metrics are printed to the console during training. Below are typical results.

| Disease | Best Model | Test Accuracy | ROC-AUC |
|---|---|---|---|
| Diabetes | Gradient Boosting | ~82% | ~0.88 |
| Heart Disease | Random Forest | ~80% | ~0.87 |

---

## 📸 Web App Preview

> Launch `python app.py` and navigate to `http://127.0.0.1:5000`.

- Select **Diabetes** or **Heart Disease** tab  
- Fill in patient health metrics  
- Click **Predict Now** to see instant results with probability gauge  

---

## 📜 License

MIT License — free to use, modify, and distribute for educational and commercial purposes.

---

## 👤 Author

Built as an AI/ML internship project demonstrating the end-to-end machine learning pipeline.

> ⚠️ **Medical Disclaimer**: This tool is for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

# Student Mental Health Prediction System

> AI-based Stress & Risk Prediction — M1 AI-DS | 20:25/26  
> **Presented by:** BOUBEKEUR Hibat Arrahmane

---

## Overview

A machine learning system designed to predict **student stress levels** and classify **mental health risk** (Low / Moderate / High) based on lifestyle and physiological data. The system is deployed as an interactive web application built with **Streamlit**, aimed at enabling early detection and intervention in academic environments.

---

## Objectives

- Predict student stress level using regression models
- Classify mental health risk into three categories: Low, Moderate, High
- Build an interactive web application for real-time prediction
- Support early intervention and awareness using data-driven insights

---

## Dataset

| Property | Details |
|----------|---------|
| **Source** | Kaggle — Student Mental Health Dataset |
| **Rows** | 1,000 |
| **Columns** | 23 |
| **Target (Regression)** | Stress Level (continuous) |
| **Target (Classification)** | Health Risk Level (Low / Moderate / High) |

**Key features include:** Age, Gender, Heart Rate, Blood Pressure (Systolic & Diastolic), Stress Level Biosensor, Stress Level Self-Report, Physical Activity, Sleep Quality, Mood, Study Hours, Project Hours, Family Members.

---

## System Architecture

```
Data Input → Data Preparation → Model Training → Prediction & Evaluation → Web App Dashboard
```

---

## Methodology

### Data Preprocessing
- **Cleaning:** Dropped columns with >90% null values, removed irrelevant columns (e.g., Student_ID), dropped fully empty rows
- **Encoding:** Categorical variables converted to numeric using manual mapping (e.g., Gender: M→0, F→1; Physical Activity: Low→0, Moderate→1, High→2)
- **Feature Analysis:** Correlation heatmap used to identify stress-increasing (positive) and stress-protective (negative) features

---

## Machine Learning Models

### Stress Prediction (Regression)

| Model | MAE | RMSE |
|-------|-----|------|
| Linear Regression | ≈ 1.7 | ≈ 2.1 |
| **Random Forest ✅** | **≈ 1.5** | **≈ 1.8** |

> **Selected model: Random Forest Regressor** — lower error values, better predictive accuracy.

### Risk Classification

| Model | Performance |
|-------|-------------|
| Logistic Regression | Moderate scores |
| SVM | Similar to Logistic Regression |
| **Random Forest ✅** | **Highest scores across all metrics** |

> **Selected model: Random Forest Classifier** — best Accuracy, Precision, Recall, and F1-score.

---

## Web Application

Built with **Streamlit** and **Python**, the web app includes:

- **Dashboard** — Health Control Center showing total scans and risk distribution
- **Predictor** — Input student data and get instant stress & risk predictions
- **Analytics** — Visual insights and data exploration
- **Info** — System and model information

---

## Limitations

- Dataset from Kaggle may not represent all student populations
- Sensitive student data requires strict privacy handling
- Model accuracy depends on input data quality
- Limited feature scope may miss deeper psychological or environmental factors
- Current app is a prototype, not yet validated at scale

---

## Future Work

- Collect real-time, larger-scale student data
- Integrate wearable sensor data (heart rate, sleep tracking)
- Apply deep learning and NLP for richer behavioral insights
- Connect system with campus mental health counseling services

---

## Tech Stack

- **Language:** Python
- **ML Libraries:** scikit-learn
- **Web Framework:** Streamlit
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

---

## Project Structure

```
├── data/
│   └── student_mental_health.csv
├── models/
│   ├── stress_simple_model.pkl
│   └── risk_simple_model.pkl
├── notebooks/
│   └── analysis_and_training.ipynb
├── app/
│   └── app.py
└── README.md
```

---

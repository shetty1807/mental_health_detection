# 🧠 Mental Health Detection from Social Media Text Using NLP & ML

## 📌 Project Overview
This project is a **Mental Health Detection System** built using **Natural Language Processing (NLP)** and **Machine Learning (ML)**.  
It analyzes social media text and predicts the possible mental health category of the user.

The system is designed as an **academic project** to demonstrate how text classification can be used to identify mental health-related patterns in online posts.

---

## 🎯 Objective
The main objective of this project is to:

- analyze social media text
- preprocess and clean text using NLP techniques
- classify the text into mental health categories
- provide risk level and suggestions
- display results through an interactive dashboard

---

## 🏷️ Predicted Classes
The model predicts the following categories:

- **Anxiety**
- **Depression**
- **Normal**
- **Suicidal**

---

## ⚙️ Features
This project includes the following features:

- User login system
- Social media text input
- Text preprocessing and cleaning
- Mental health category prediction
- Confidence score display
- Risk level identification
- Personalized suggestions
- Dataset overview dashboard
- Model performance comparison
- Prediction history tracking
- CSV result download
- PDF report download
- Permanent history storage using CSV

---

## 🛠️ Technologies Used
### Programming Language
- Python

### Libraries and Frameworks
- Streamlit
- Pandas
- Scikit-learn
- NLTK
- Matplotlib
- Joblib
- ReportLab

---

## 🧪 Machine Learning Models Used
The following machine learning algorithms were used and compared:

- Logistic Regression
- Naive Bayes
- Linear SVM

### Best Model
- **Logistic Regression** was selected as the best model based on accuracy.

---

## 🧹 NLP Techniques Used
The following preprocessing steps were applied to the text:

- converting text to lowercase
- removing URLs
- removing mentions and hashtags
- removing punctuation and special characters
- removing stopwords
- lemmatization

### Feature Extraction
- **TF-IDF Vectorizer**
- Unigram + Bigram features

---

## 📂 Dataset
The dataset used in this project is a **mental health text classification dataset** collected from Kaggle.

### Dataset Details
- Total records: **992**
- Total classes: **4**
- Balanced dataset with equal class distribution

### Dataset Columns
- `text` → social media text
- `status` → mental health category label

---

## 📊 Model Performance
The trained models achieved the following approximate accuracies:

| Model | Accuracy |
|------|----------|
| Logistic Regression | 66.83% |
| Naive Bayes | 51.26% |
| Linear SVM | 64.32% |

---

## 🧱 Project Structure
```bash
mental_health_detection/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── prediction_history.csv
│
├── data/
│   └── mental_health.csv
│
├── saved_models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
└── myenv/

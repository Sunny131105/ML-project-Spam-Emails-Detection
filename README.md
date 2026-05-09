# 📧 Spam Email Detection System

A Machine Learning based Spam Email Detection web application built using **Python**, **Scikit-learn**, and **Streamlit**.  
This project classifies messages/emails as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) techniques and TF-IDF vectorization.

---

## 🚀 Live Demo

🔗 Live Application:  
https://ml-project-spam-emails-detection-qwpratz2rzlo5pappbk6bt9.streamlit.app/



# 📌 Project Overview

The goal of this project is to detect spam emails/messages automatically using Machine Learning and NLP techniques.

The application:
- Takes email/message text as input
- Cleans and preprocesses the text
- Converts text into numerical vectors using TF-IDF
- Predicts whether the message is:
  - Spam
  - Ham (Not Spam)



# 🧠 Machine Learning Workflow

## 1. Data Preprocessing
- Lowercase conversion
- Punctuation removal
- Stopword removal
- Stemming using PorterStemmer
- Duplicate record removal

## 2. Feature Engineering
- TF-IDF Vectorization
- Character count
- Word count
- Sentence count

## 3. Model Training
The model was trained using:
- Multinomial Naive Bayes

## 4. Model Evaluation
Evaluation metrics used:
- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix



# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Matplotlib
- Seaborn



# 📂 Project Structure

```bash
ML-project-Spam-Emails-Detection/
│
├── app.py                 # Streamlit web app
├── main.ipynb             # Model training notebook
├── spam_model.pkl         # Trained ML model
├── vectorizer.pkl         # TF-IDF vectorizer
├── requirements.txt       # Project dependencies
├── spam.csv               # Dataset
└── README.md              # Project documentation

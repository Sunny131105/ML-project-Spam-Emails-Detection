# =========================================
# Spam Email Detection Web App
# =========================================

import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# ==============================
# Load Saved Model and Vectorizer
# ==============================

model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

# ==============================
# Text Cleaning Function
# ==============================

ps = PorterStemmer()

def clean_text(text):

    text = re.sub('[^a-zA-Z]', ' ', text)

    text = text.lower()

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stopwords.words('english')
    ]

    return " ".join(words)

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ==============================
# Custom CSS
# ==============================

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

h1 {
    color: white;
    text-align: center;
}

.stTextArea textarea {
    font-size: 18px;
    border-radius: 10px;
}

.spam {
    background-color: #ff4b4b;
    padding: 18px;
    border-radius: 12px;
    color: white;
    font-size: 24px;
    text-align: center;
    font-weight: bold;
}

.ham {
    background-color: #22c55e;
    padding: 18px;
    border-radius: 12px;
    color: white;
    font-size: 24px;
    text-align: center;
    font-weight: bold;
}

.sidebar .sidebar-content {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# ==============================
# Sidebar Section
# ==============================

st.sidebar.title("📌 Project Information")

st.sidebar.markdown("---")

st.sidebar.subheader("📖 About Project")

st.sidebar.write(
    """
    This project uses Machine Learning and NLP
    techniques to detect whether an email or
    message is Spam or Not Spam.
    """
)

st.sidebar.markdown("---")

st.sidebar.subheader("🧠 ML Model Used")

st.sidebar.write("• TF-IDF Vectorizer")
st.sidebar.write("• Multinomial Naive Bayes")
st.sidebar.write("• NLP Preprocessing")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Model Accuracy")

st.sidebar.success("Accuracy: 98%")

st.sidebar.markdown("---")

st.sidebar.subheader("🚨 Common Spam Keywords")

spam_words = [
    "Free",
    "Win Money",
    "Lottery",
    "Urgent",
    "Claim Now",
    "Click Here",
    "Congratulations",
    "Prize"
]

for word in spam_words:
    st.sidebar.write(f"• {word}")

st.sidebar.markdown("---")

st.sidebar.subheader("🛠 Technologies Used")

st.sidebar.write("• Python")
st.sidebar.write("• Streamlit")
st.sidebar.write("• Scikit-learn")
st.sidebar.write("• NLTK")
st.sidebar.write("• Pandas")

st.sidebar.markdown("---")

st.sidebar.info(
    "Developed using Machine Learning + NLP"
)

# ==============================
# Main UI
# ==============================

st.title("📧 Spam Email Detection System")

st.write(
    "Detect whether an email/message is Spam or Not Spam using Machine Learning."
)

# Input Text
user_input = st.text_area(
    "✉ Enter your email/message here:",
    height=220
)

# Detect Button
if st.button("🔍 Detect Spam"):

    if user_input.strip() == "":
        st.warning("⚠ Please enter a message.")

    else:

        # Clean text
        cleaned_message = clean_text(user_input)

        # Convert text into vector
        vector_input = tfidf.transform([cleaned_message])

        # Prediction
        prediction = model.predict(vector_input)[0]

        # Show Result
        if prediction == 1:

            st.markdown(
                '<div class="spam">🚨 Spam Message Detected</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="ham">✅ Not a Spam Message</div>',
                unsafe_allow_html=True
            )

# ==============================
# Footer
# ==============================

st.write("---")

st.caption(
    "Built with ❤️ using Streamlit, NLP & Machine Learning"
)
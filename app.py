import re
import os
import io
import sqlite3
import hashlib
import joblib
import nltk
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from datetime import datetime
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from matplotlib.backends.backend_pdf import PdfPages

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AI Mental Health Detection & Support System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PREMIUM CSS
# =========================================================
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f172a, #111827);
    color: white;
}
.stApp {
    background: linear-gradient(135deg, #0b1220, #111827);
}
h1, h2, h3, h4, h5, h6, p, div, label {
    color: white !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827, #0f172a);
}
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    font-weight: 600;
}
.stDownloadButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    font-weight: 600;
}
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1.2rem;
}
.card-box {
    background: rgba(255,255,255,0.06);
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.25);
    margin-bottom: 16px;
}
.small-note {
    font-size: 14px;
    opacity: 0.85;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# FILE PATHS
# =========================================================
MODEL_PATH = "saved_models/model.pkl"
VECTORIZER_PATH = "saved_models/vectorizer.pkl"
DATA_PATH = "data/mental_health.csv"
DB_PATH = "mental_health_app.db"

# =========================================================
# SESSION STATE
# =========================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "role" not in st.session_state:
    st.session_state.role = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# =========================================================
# NLTK SETUP
# =========================================================
@st.cache_resource
def setup_nltk():
    nltk.download("stopwords")
    nltk.download("wordnet")
    stop_words_local = set(stopwords.words("english"))
    lemmatizer_local = WordNetLemmatizer()
    return stop_words_local, lemmatizer_local

stop_words, lemmatizer = setup_nltk()

# =========================================================
# DATABASE
# =========================================================
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            timestamp TEXT,
            original_text TEXT,
            cleaned_text TEXT,
            predicted_category TEXT,
            risk_level TEXT,
            confidence REAL
        )
    """)

    demo_users = [
        ("admin", hash_password("admin123"), "Admin"),
        ("counselor", hash_password("counselor123"), "Counselor"),
        ("user", hash_password("user123"), "User")
    ]

    for username, password, role in demo_users:
        cursor.execute("""
            INSERT OR IGNORE INTO users (username, password, role)
            VALUES (?, ?, ?)
        """, (username, password, role))

    conn.commit()
    conn.close()

init_db()

def authenticate_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT username, role FROM users
        WHERE username = ? AND password = ?
    """, (username, hash_password(password)))
    user = cursor.fetchone()
    conn.close()
    return user

def save_prediction_to_db(username, original_text, cleaned_text, prediction, risk_level, confidence):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_history
        (username, timestamp, original_text, cleaned_text, predicted_category, risk_level, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        username,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        original_text,
        cleaned_text,
        prediction,
        risk_level,
        round(confidence, 2) if confidence is not None else None
    ))
    conn.commit()
    conn.close()

def get_history(username=None):
    conn = get_connection()
    if username:
        query = """
            SELECT timestamp, original_text, cleaned_text, predicted_category, risk_level, confidence
            FROM prediction_history
            WHERE username = ?
            ORDER BY id DESC
        """
        df = pd.read_sql_query(query, conn, params=(username,))
    else:
        query = """
            SELECT username, timestamp, original_text, cleaned_text, predicted_category, risk_level, confidence
            FROM prediction_history
            ORDER BY id DESC
        """
        df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def clear_user_history(username=None):
    conn = get_connection()
    cursor = conn.cursor()
    if username:
        cursor.execute("DELETE FROM prediction_history WHERE username = ?", (username,))
    else:
        cursor.execute("DELETE FROM prediction_history")
    conn.commit()
    conn.close()

# =========================================================
# LOAD MODEL / DATA
# =========================================================
@st.cache_resource
def load_model_and_vectorizer():
    if not os.path.exists(MODEL_PATH):
        return None, None, f"Model file not found: {MODEL_PATH}"

    if not os.path.exists(VECTORIZER_PATH):
        return None, None, f"Vectorizer file not found: {VECTORIZER_PATH}"

    try:
        model_local = joblib.load(MODEL_PATH)
        vectorizer_local = joblib.load(VECTORIZER_PATH)
        return model_local, vectorizer_local, None
    except Exception as e:
        return None, None, f"Error loading model/vectorizer: {e}"

@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return None, f"Dataset file not found: {DATA_PATH}"

    try:
        df_local = pd.read_csv(DATA_PATH)
        return df_local, None
    except Exception as e:
        return None, f"Error loading dataset: {e}"

# =========================================================
# NLP HELPERS
# =========================================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)

def get_prediction_details(cleaned_text, model, vectorizer):
    vectorized = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized)[0]

    confidence = None
    probability_dict = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities) * 100
        probability_dict = {
            str(cls): prob * 100 for cls, prob in zip(model.classes_, probabilities)
        }

    return prediction, confidence, probability_dict

def get_risk_level(prediction):
    if prediction == "Normal":
        return "Low Risk"
    elif prediction == "Anxiety":
        return "Moderate Risk"
    elif prediction == "Depression":
        return "High Risk"
    elif prediction == "Suicidal":
        return "Critical Risk"
    return "Unknown"

def get_suggestions(prediction):
    suggestions = {
        "Normal": [
            "Maintain a healthy routine and positive habits.",
            "Continue regular exercise and proper sleep.",
            "Stay socially active and balanced."
        ],
        "Anxiety": [
            "Practice deep breathing and relaxation exercises.",
            "Reduce overthinking by journaling your thoughts.",
            "Talk to a trusted friend or family member.",
            "Limit caffeine and improve your sleep cycle."
        ],
        "Depression": [
            "Reach out to trusted people and avoid isolation.",
            "Follow a simple daily routine with small goals.",
            "Try light exercise and regular sleep.",
            "Consider talking to a mental health professional."
        ],
        "Suicidal": [
            "Please seek immediate support from a trusted person.",
            "Do not stay alone during intense distress.",
            "Contact a mental health professional or emergency support.",
            "Share your feelings with someone nearby right away."
        ]
    }
    return suggestions.get(prediction, ["No suggestions available."])

def get_chatbot_reply(user_message):
    msg = user_message.lower()

    if any(word in msg for word in ["stress", "stressed", "tension"]):
        return "I’m sorry you’re feeling stressed. Try taking a short break, slow breathing for one minute, and speaking with someone you trust."
    elif any(word in msg for word in ["sad", "depressed", "hopeless", "empty"]):
        return "I’m sorry you’re going through this. Small routines, rest, and reaching out to a trusted person or mental health professional can help."
    elif any(word in msg for word in ["anxious", "anxiety", "nervous", "panic"]):
        return "When anxiety rises, try slow breathing, grounding techniques, and reducing overwhelming tasks into small steps."
    elif any(word in msg for word in ["suicide", "die", "kill myself", "end my life"]):
        return "This sounds very serious. Please contact a trusted person, a mental health professional, or emergency support immediately. Do not stay alone right now."
    elif any(word in msg for word in ["hello", "hi", "hey"]):
        return "Hello. I’m here to support you with basic emotional wellness guidance and your dashboard features."
    else:
        return "I’m here to support you. You can share how you feel, and I’ll try to give simple supportive guidance."

# =========================================================
# VISUAL / ALERT HELPERS
# =========================================================
def show_prediction_box(prediction):
    if prediction == "Depression":
        st.error(f"Predicted Category: {prediction}")
    elif prediction == "Anxiety":
        st.warning(f"Predicted Category: {prediction}")
    elif prediction == "Suicidal":
        st.error(f"Predicted Category: {prediction}")
    elif prediction == "Normal":
        st.success(f"Predicted Category: {prediction}")
    else:
        st.info(f"Predicted Category: {prediction}")

def show_risk_box(risk_level):
    if risk_level == "Low Risk":
        st.success(risk_level)
    elif risk_level == "Moderate Risk":
        st.warning(risk_level)
    elif risk_level == "High Risk":
        st.error(risk_level)
    elif risk_level == "Critical Risk":
        st.error(risk_level)
    else:
        st.info(risk_level)

def show_high_risk_alert(prediction, risk_level):
    if prediction in ["Depression", "Suicidal"] or risk_level in ["High Risk", "Critical Risk"]:
        st.error("🚨 High-Risk Alert: This prediction indicates a serious mental health concern.")
        st.warning("Please encourage immediate support from a trusted person, counselor, psychologist, or emergency service.")
        st.info("For emergencies, contact local emergency support or a nearby hospital right away.")

# =========================================================
# PDF REPORT
# =========================================================
def generate_pdf_report(result_data):
    buffer = io.BytesIO()

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")

        text = f"""
AI MENTAL HEALTH DETECTION & SUPPORT SYSTEM
Prediction Report

Generated On: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Username: {result_data.get('username', 'N/A')}

Original Text:
{result_data.get('original_text', 'N/A')}

Cleaned Text:
{result_data.get('cleaned_text', 'N/A')}

Predicted Category:
{result_data.get('prediction', 'N/A')}

Risk Level:
{result_data.get('risk_level', 'N/A')}

Confidence:
{result_data.get('confidence', 'N/A')}

Suggestions:
- {chr(10).join(result_data.get('suggestions', []))}

Disclaimer:
This project is for academic and supportive use only.
It is not a medical diagnosis tool.
        """

        plt.axis("off")
        plt.text(
            0.03, 0.98, text,
            fontsize=11,
            va="top",
            ha="left",
            wrap=True
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    buffer.seek(0)
    return buffer

# =========================================================
# LOGIN / LOGOUT
# =========================================================
def logout():
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = ""
    st.session_state.chat_history = []
    st.session_state.last_prediction = None
    st.rerun()

def login_page():
    st.markdown("<div class='card-box'>", unsafe_allow_html=True)
    st.title("🔐 AI Mental Health Detection & Support System")
    st.subheader("Premium Multi-User Login")
    st.write("Login to access prediction, analytics, chatbot, reports, and history.")
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])

    with col2:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            user = authenticate_user(username, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.username = user[0]
                st.session_state.role = user[1]
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password.")

        st.info(
            "Demo Accounts:\n\n"
            "Admin → admin / admin123\n\n"
            "Counselor → counselor / counselor123\n\n"
            "User → user / user123"
        )

# =========================================================
# SECTIONS
# =========================================================
def prediction_section(model, vectorizer):
    st.subheader("🧠 Mental Health Prediction")

    user_input = st.text_area(
        "Enter social media text / statement",
        height=180,
        placeholder="Example: I feel lonely, tired, and hopeless these days..."
    )

    if st.button("🔍 Predict Now"):
        if not user_input.strip():
            st.error("Please enter some text before prediction.")
            return

        try:
            cleaned = clean_text(user_input)
            prediction, confidence, probability_dict = get_prediction_details(cleaned, model, vectorizer)
            risk_level = get_risk_level(prediction)
            suggestions = get_suggestions(prediction)

            save_prediction_to_db(
                st.session_state.username,
                user_input,
                cleaned,
                prediction,
                risk_level,
                confidence
            )

            st.session_state.last_prediction = {
                "username": st.session_state.username,
                "original_text": user_input,
                "cleaned_text": cleaned,
                "prediction": prediction,
                "risk_level": risk_level,
                "confidence": f"{confidence:.2f}%" if confidence is not None else "N/A",
                "suggestions": suggestions
            }

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Prediction Result")
                show_prediction_box(prediction)

                st.markdown("### Risk Level")
                show_risk_box(risk_level)

                st.markdown("### Confidence Score")
                if confidence is not None:
                    st.write(f"**{confidence:.2f}%**")
                    st.progress(min(int(confidence), 100))
                else:
                    st.write("Confidence score not available.")

            with col2:
                st.markdown("### Suggestions")
                for item in suggestions:
                    st.write(f"- {item}")

                st.markdown("### Cleaned Text")
                st.write(cleaned)

            st.markdown("### Summary")
            st.write(f"**Original Text:** {user_input}")
            st.write(f"**Predicted Category:** {prediction}")
            st.write(f"**Risk Level:** {risk_level}")
            if confidence is not None:
                st.write(f"**Confidence:** {confidence:.2f}%")

            show_high_risk_alert(prediction, risk_level)

            if probability_dict is not None:
                st.markdown("### Prediction Probability Chart")
                prob_df = pd.DataFrame({
                    "Category": list(probability_dict.keys()),
                    "Confidence (%)": list(probability_dict.values())
                })

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(prob_df["Category"], prob_df["Confidence (%)"])
                ax.set_xlabel("Category")
                ax.set_ylabel("Confidence (%)")
                ax.set_title("Prediction Confidence by Category")
                st.pyplot(fig)

            csv_result = pd.DataFrame([{
                "Original Text": user_input,
                "Cleaned Text": cleaned,
                "Predicted Category": prediction,
                "Risk Level": risk_level,
                "Confidence (%)": round(confidence, 2) if confidence is not None else "N/A"
            }])

            st.download_button(
                label="⬇️ Download Prediction Result (CSV)",
                data=csv_result.to_csv(index=False),
                file_name="prediction_result.csv",
                mime="text/csv"
            )

            if st.session_state.last_prediction is not None:
                pdf_buffer = generate_pdf_report(st.session_state.last_prediction)
                st.download_button(
                    label="📄 Download Prediction Report (PDF)",
                    data=pdf_buffer,
                    file_name="mental_health_prediction_report.pdf",
                    mime="application/pdf"
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")

def chatbot_section():
    st.subheader("🤖 AI Support Chatbot")
    st.write("This chatbot gives basic supportive guidance. It is not a replacement for professional help.")

    user_message = st.text_input("Type your message")

    if st.button("Send Message"):
        if user_message.strip():
            reply = get_chatbot_reply(user_message)
            st.session_state.chat_history.append(("You", user_message))
            st.session_state.chat_history.append(("Bot", reply))

    if st.session_state.chat_history:
        for sender, msg in st.session_state.chat_history:
            if sender == "You":
                st.markdown(f"**🧑 You:** {msg}")
            else:
                st.markdown(f"**🤖 Bot:** {msg}")

def dataset_section(df):
    st.subheader("📊 Dataset Overview")

    if df is None or df.empty:
        st.warning("Dataset is empty or not available.")
        return

    if "status" not in df.columns:
        st.error("The dataset does not contain a 'status' column.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Total Columns", len(df.columns))
    col3.metric("Unique Classes", df["status"].nunique())

    st.markdown("### First 10 Rows")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### Class Distribution")
    class_counts = df["status"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(class_counts.index, class_counts.values)
    ax.set_xlabel("Mental Health Category")
    ax.set_ylabel("Count")
    ax.set_title("Dataset Class Distribution")
    st.pyplot(fig)

    count_df = class_counts.reset_index()
    count_df.columns = ["Category", "Count"]
    st.dataframe(count_df, use_container_width=True)

def performance_section():
    st.subheader("📈 Model Performance")

    performance_data = pd.DataFrame({
        "Model": ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest", "XGBoost"],
        "Accuracy": [66.83, 51.26, 64.32, 61.45, 68.12]
    })

    st.markdown("### Model Comparison Table")
    st.dataframe(performance_data, use_container_width=True)

    st.markdown("### Accuracy Comparison Chart")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(performance_data["Model"], performance_data["Accuracy"])
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison")
    st.pyplot(fig)

    best_model = performance_data.loc[performance_data["Accuracy"].idxmax(), "Model"]
    best_score = performance_data["Accuracy"].max()

    st.success(f"Best model shown in comparison: {best_model} ({best_score:.2f}%)")

def history_section():
    st.subheader("🕘 Prediction History")

    if st.session_state.role == "Admin":
        history_df = get_history()
    else:
        history_df = get_history(st.session_state.username)

    if history_df.empty:
        st.info("No history available yet.")
        return

    st.dataframe(history_df, use_container_width=True)

    st.download_button(
        label="⬇️ Download History (CSV)",
        data=history_df.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    target_col = "predicted_category" if "predicted_category" in history_df.columns else "Predicted Category"
    if target_col in history_df.columns:
        st.markdown("### Prediction Category Counts")
        category_counts = history_df[target_col].value_counts()

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(category_counts.index, category_counts.values)
        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Count")
        ax.set_title("Prediction History Distribution")
        st.pyplot(fig)

    if st.session_state.role == "Admin":
        if st.button("🗑️ Clear All History"):
            clear_user_history(None)
            st.success("All history cleared successfully.")
            st.rerun()
    else:
        if st.button("🗑️ Clear My History"):
            clear_user_history(st.session_state.username)
            st.success("Your history cleared successfully.")
            st.rerun()

def analytics_section():
    st.subheader("📊 Admin Analytics Dashboard")

    history_df = get_history()

    if history_df.empty:
        st.info("No prediction data available for analytics.")
        return

    total_predictions = len(history_df)

    category_col = "predicted_category"
    risk_col = "risk_level"
    confidence_col = "confidence"
    user_col = "username"
    time_col = "timestamp"

    most_common_category = history_df[category_col].mode()[0] if not history_df[category_col].mode().empty else "N/A"
    avg_confidence = history_df[confidence_col].dropna().mean() if history_df[confidence_col].notna().any() else 0
    high_risk_count = history_df[history_df[risk_col].isin(["High Risk", "Critical Risk"])].shape[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Predictions", total_predictions)
    col2.metric("Most Common Category", most_common_category)
    col3.metric("Average Confidence", f"{avg_confidence:.2f}%")
    col4.metric("High Risk Cases", high_risk_count)

    st.markdown("### Category Distribution")
    category_counts = history_df[category_col].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(category_counts.index, category_counts.values)
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Category Distribution")
    st.pyplot(fig)

    st.markdown("### Risk Distribution")
    risk_counts = history_df[risk_col].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(risk_counts.index, risk_counts.values)
    ax.set_xlabel("Risk Level")
    ax.set_ylabel("Count")
    ax.set_title("Risk Level Distribution")
    st.pyplot(fig)

    st.markdown("### User Activity")
    user_counts = history_df[user_col].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(user_counts.index, user_counts.values)
    ax.set_xlabel("Username")
    ax.set_ylabel("Predictions")
    ax.set_title("User Activity")
    st.pyplot(fig)

    st.markdown("### Daily Prediction Trend")
    temp_df = history_df.copy()
    temp_df[time_col] = pd.to_datetime(temp_df[time_col], errors="coerce")
    temp_df["date_only"] = temp_df[time_col].dt.date

    daily_counts = temp_df["date_only"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_counts.index.astype(str), daily_counts.values, marker="o")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predictions")
    ax.set_title("Daily Prediction Trend")
    plt.xticks(rotation=45)
    st.pyplot(fig)

def about_section():
    st.subheader("ℹ️ About Project")
    st.markdown("""
### Project Title
**AI Powered Mental Health Detection and Support System using NLP and Machine Learning**

### Main Features
- Premium login system
- Multi-user roles
- Mental health text classification
- Confidence score and risk level
- Suggestions and support guidance
- High-risk alert system
- AI support chatbot
- Dataset analytics
- Model performance comparison
- Admin analytics dashboard
- Prediction history storage
- CSV and PDF report downloads

### Tools & Technologies
- Python
- Streamlit
- Scikit-learn
- NLTK
- Pandas
- Matplotlib
- SQLite
- Joblib

### Disclaimer
This project is for academic and support purposes only.  
It is **not a medical diagnosis system**.
""")

# =========================================================
# MAIN APP
# =========================================================
def main_app():
    model, vectorizer, model_error = load_model_and_vectorizer()
    df, data_error = load_dataset()

    st.title("🧠 AI Mental Health Detection & Support System")
    st.markdown("""
This premium dashboard uses **Natural Language Processing (NLP)** and **Machine Learning (ML)**
to analyze text, predict possible mental health categories, store reports, and provide supportive guidance.
""")
    st.info("⚠️ Academic project only. This application is not a replacement for clinical diagnosis.")

    st.sidebar.title("📌 Dashboard Menu")
    st.sidebar.write(f"**Logged in as:** {st.session_state.username}")
    st.sidebar.write(f"**Role:** {st.session_state.role}")

    menu_options = ["Prediction", "AI Chatbot", "Dataset Overview", "Model Performance", "Prediction History", "About Project"]

    if st.session_state.role == "Admin":
        menu_options.insert(4, "Admin Analytics")

    section = st.sidebar.radio("Go to", menu_options)

    st.sidebar.markdown("---")
    st.sidebar.write("### 🧪 Sample Inputs")
    st.sidebar.write("- I feel very nervous and scared all the time")
    st.sidebar.write("- I feel empty and hopeless these days")
    st.sidebar.write("- I feel calm and happy today")
    st.sidebar.write("- I do not want to live anymore")
    st.sidebar.markdown("---")
    st.sidebar.button("🚪 Logout", on_click=logout)

    if section == "Prediction":
        if model_error:
            st.error(model_error)
        else:
            prediction_section(model, vectorizer)

    elif section == "AI Chatbot":
        chatbot_section()

    elif section == "Dataset Overview":
        if data_error:
            st.error(data_error)
        else:
            dataset_section(df)

    elif section == "Model Performance":
        performance_section()

    elif section == "Admin Analytics":
        analytics_section()

    elif section == "Prediction History":
        history_section()

    elif section == "About Project":
        about_section()

    st.markdown("---")
    st.markdown("""
**Developed as a premium academic NLP + ML dashboard project**  
Includes login, role-based access, text preprocessing, prediction, analytics, chatbot, PDF/CSV reports, SQLite history storage, and admin dashboard.
""")

# =========================================================
# APP FLOW
# =========================================================
if not st.session_state.logged_in:
    login_page()
else:
    main_app()
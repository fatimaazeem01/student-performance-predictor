import os
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background: #f4f7fb;
}

.block-container {
    padding-top: 40px;
    max-width: 900px;
}

.main-box {
    background: white;
    padding: 35px 40px;
    border-radius: 22px;
    box-shadow: 0 12px 35px rgba(15, 23, 42, 0.12);
    border: 1px solid #e5e7eb;
}

.app-title {
    font-size: 38px;
    font-weight: 800;
    color: #1e293b;
    margin-bottom: 8px;
}

.app-subtitle {
    font-size: 16px;
    color: #64748b;
    margin-bottom: 30px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 15px;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: #334155 !important;
    font-weight: 600 !important;
}

.stNumberInput input {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}

.stSelectbox div {
    color: #0f172a !important;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #0f766e);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-size: 17px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25);
}

.accuracy-box {
    background: #eff6ff;
    color: #1e40af;
    padding: 18px;
    border-radius: 14px;
    font-weight: 700;
    text-align: center;
    border: 1px solid #bfdbfe;
}
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "student_performance_dataset.csv")

data = pd.read_csv(csv_path)

X = data[['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']]
y = data['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.markdown('<div class="main-box">', unsafe_allow_html=True)

st.markdown('<div class="app-title">🎓 Student Performance Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">A simple Machine Learning system that predicts whether a student is likely to Pass or Fail based on academic details.</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="section-title">Enter Student Details</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0.0,
        max_value=12.0,
        value=5.0,
        step=0.5
    )

    sleep_hours = st.number_input(
        "Sleep Hours per Day",
        min_value=0.0,
        max_value=12.0,
        value=7.0,
        step=0.5
    )

    assignments = st.selectbox(
        "Assignments Completed?",
        ["Yes", "No"]
    )

with col2:
    attendance = st.number_input(
        "Attendance Percentage",
        min_value=0,
        max_value=100,
        value=75,
        step=1
    )

    previous_marks = st.number_input(
        "Previous Marks",
        min_value=0,
        max_value=100,
        value=60,
        step=1
    )

    st.markdown(
        f'<div class="accuracy-box">Model Accuracy<br>{accuracy * 100:.2f}%</div>',
        unsafe_allow_html=True
    )

assignment_value = 1 if assignments == "Yes" else 0

st.write("")

if st.button("Predict Student Result", use_container_width=True):
    input_data = pd.DataFrame(
        [[study_hours, attendance, sleep_hours, previous_marks, assignment_value]],
        columns=['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']
    )

    result = model.predict(input_data)

    if result[0] == 1:
        st.success("✅ Prediction: Student is likely to PASS")
    else:
        st.error("❌ Prediction: Student is likely to FAIL")

with st.expander("View Dataset"):
    st.dataframe(data, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)
import os
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #111827);
}
.main-card {
    background: #ffffff;
    padding: 35px;
    border-radius: 20px;
    box-shadow: 0px 10px 35px rgba(0,0,0,0.25);
}
.title {
    font-size: 42px;
    font-weight: 800;
    color: #111827;
}
.subtitle {
    color: #6b7280;
    font-size: 17px;
    margin-bottom: 25px;
}
.metric-card {
    background: #f3f4f6;
    padding: 18px;
    border-radius: 14px;
    color: #111827;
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

left, center, right = st.columns([1, 2, 1])

with center:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)

    st.markdown('<div class="title">🎓 Student Performance Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Enter student academic details and predict whether the student is likely to Pass or Fail.</div>',
        unsafe_allow_html=True
    )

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

        st.markdown("### Model Accuracy")
        st.info(f"{accuracy * 100:.2f}%")

    assignment_value = 1 if assignments == "Yes" else 0

    predict_btn = st.button("Predict Student Result", use_container_width=True)

    if predict_btn:
        input_data = pd.DataFrame(
            [[study_hours, attendance, sleep_hours, previous_marks, assignment_value]],
            columns=['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']
        )

        result = model.predict(input_data)

        st.markdown("---")

        if result[0] == 1:
            st.success("✅ Prediction: Student is likely to PASS")
        else:
            st.error("❌ Prediction: Student is likely to FAIL")

    with st.expander("View Dataset"):
        st.dataframe(data, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)
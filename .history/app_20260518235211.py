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

st.title("🎓 Student Performance Predictor")
st.write("A Machine Learning app that predicts whether a student will **Pass** or **Fail**.")

# Load dataset
data = pd.read_csv("student_performance_dataset.csv")

# Features and target
X = data[['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']]
y = data['Result']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.sidebar.header("📊 Model Info")
st.sidebar.write(f"Model Accuracy: **{accuracy * 100:.2f}%**")
st.sidebar.write("Algorithm: **Logistic Regression**")

st.subheader("Enter Student Details")

study_hours = st.slider("Study Hours per Day", 0.0, 10.0, 5.0)
attendance = st.slider("Attendance Percentage", 0, 100, 75)
sleep_hours = st.slider("Sleep Hours per Day", 0.0, 12.0, 7.0)
previous_marks = st.slider("Previous Marks", 0, 100, 60)
assignments = st.selectbox("Assignments Completed?", ["Yes", "No"])

assignment_value = 1 if assignments == "Yes" else 0

if st.button("Predict Result"):
    input_data = pd.DataFrame(
        [[study_hours, attendance, sleep_hours, previous_marks, assignment_value]],
        columns=['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']
    )

    result = model.predict(input_data)

    st.divider()

    if result[0] == 1:
        st.success("✅ Prediction: Student is likely to PASS")
    else:
        st.error("❌ Prediction: Student is likely to FAIL")

st.divider()

st.subheader("Dataset Preview")
st.dataframe(data)

st.caption("Developed as a basic Machine Learning project using Python, Pandas, Scikit-learn, and Streamlit.")
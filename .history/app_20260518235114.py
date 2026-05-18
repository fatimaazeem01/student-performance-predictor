import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Page settings
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="Student",
    layout="centered"
)

# App title
st.title("Student Performance Predictor")

st.write(
    "A Machine Learning app that predicts whether a student will Pass or Fail."
)

# -------------------------------
# LOAD DATASET
# -------------------------------

# Read dataset
data = pd.read_csv("dataset.csv")

# -------------------------------
# FEATURES AND TARGET
# -------------------------------

# Input features
X = data[['StudyHours', 'Attendance',
          'SleepHours', 'PreviousMarks',
          'Assignments']]

# Target column
y = data['Result']

# -------------------------------
# SPLIT DATA
# -------------------------------

# 80% training data
# 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# CREATE AND TRAIN MODEL
# -------------------------------

model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# -------------------------------
# MODEL ACCURACY
# -------------------------------

# Predict on test data
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

# Sidebar information
st.sidebar.header("Model Information")

st.sidebar.write(
    f"Model Accuracy: {accuracy * 100:.2f}%"
)

st.sidebar.write(
    "Algorithm: Logistic Regression"
)

# -------------------------------
# USER INPUT SECTION
# -------------------------------

st.subheader("Enter Student Details")

study_hours = st.slider(
    "Study Hours per Day",
    0.0, 10.0, 5.0
)

attendance = st.slider(
    "Attendance Percentage",
    0, 100, 75
)

sleep_hours = st.slider(
    "Sleep Hours per Day",
    0.0, 12.0, 7.0
)

previous_marks = st.slider(
    "Previous Marks",
    0, 100, 60
)

assignments = st.selectbox(
    "Assignments Completed?",
    ["Yes", "No"]
)

# Convert Yes/No into numeric value
assignment_value = 1 if assignments == "Yes" else 0

# -------------------------------
# PREDICTION BUTTON
# -------------------------------

if st.button("Predict Result"):

    # Store user input
    input_data = pd.DataFrame(
        [[study_hours,
          attendance,
          sleep_hours,
          previous_marks,
          assignment_value]],

        columns=[
            'StudyHours',
            'Attendance',
            'SleepHours',
            'PreviousMarks',
            'Assignments'
        ]
    )

    # Predict result
    result = model.predict(input_data)

    st.divider()

    # Show prediction
    if result[0] == 1:
        st.success("Prediction: Student is likely to PASS")

    else:
        st.error("Prediction: Student is likely to FAIL")

# -------------------------------
# DATASET PREVIEW
# -------------------------------

st.divider()

st.subheader("Dataset Preview")

st.dataframe(data)

# Footer
st.caption(
    "Developed as a basic Machine Learning project using Python, Pandas, Scikit-learn, and Streamlit."
)
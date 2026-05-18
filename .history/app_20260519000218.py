import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

#MainMenu, footer, header {
    visibility: hidden;
}

* {
    font-family: 'Inter', sans-serif;
}
            
[data-testid="stAppViewContainer"] {
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
    height: 0rem !important;
}

[data-testid="block-container"] {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    background: transparent !important;
}

[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"],
[data-testid="element-container"],
.st-emotion-cache-1wmy9hl,
.st-emotion-cache-ocqkz7 {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

div:empty {
    display: none !important;
}

section[data-testid="stSidebar"] {
    background: #0b1120 !important;
    border: none !important;
}

main {
    background: transparent !important;
    border: none !important;
}

iframe {
    display: none !important;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(59,130,246,0.22), transparent 35%),
        radial-gradient(circle at bottom right, rgba(20,184,166,0.18), transparent 35%),
        #0b1120;
    color: #e5e7eb;
}

.block-container {
    padding-top: 50px;
    max-width: 1180px;
}

.hero-card {
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 28px;
    padding: 42px;
    box-shadow: 0 25px 80px rgba(0,0,0,0.35);
}

.badge {
    display: inline-block;
    background: rgba(34,197,94,0.12);
    color: #86efac;
    border: 1px solid rgba(34,197,94,0.28);
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 18px;
}

.title {
    font-size: 48px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1.5px;
    margin-bottom: 12px;
}

.subtitle {
    color: #94a3b8;
    font-size: 17px;
    line-height: 1.7;
    max-width: 760px;
    margin-bottom: 35px;
}

.section-title {
    color: #ffffff;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 20px;
}

.input-panel {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 22px;
    padding: 28px;
}

.info-panel {
    background: linear-gradient(135deg, rgba(37,99,235,0.22), rgba(20,184,166,0.16));
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 22px;
    padding: 28px;
    height: 100%;
}

.metric-badge {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 18px;
    padding: 22px;
    text-align: center;
    margin-top: 18px;
}

.metric-value {
    font-size: 36px;
    font-weight: 800;
    color: #38bdf8;
}

.metric-label {
    font-size: 14px;
    color: #cbd5e1;
    font-weight: 700;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: #cbd5e1 !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}

.stNumberInput input {
    background: rgba(15, 23, 42, 0.9) !important;
    color: #ffffff !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 14px !important;
    padding: 14px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: rgba(15, 23, 42, 0.9) !important;
    color: #ffffff !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 14px !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #14b8a6);
    color: white;
    border: none;
    border-radius: 16px;
    padding: 16px;
    font-size: 17px;
    font-weight: 800;
    margin-top: 18px;
    box-shadow: 0 15px 35px rgba(37,99,235,0.28);
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0f766e);
    color: white;
    transform: translateY(-2px);
}

.result-pass {
    background: linear-gradient(135deg, rgba(34,197,94,0.20), rgba(20,184,166,0.18));
    border: 1px solid rgba(74,222,128,0.35);
    color: #bbf7d0;
    padding: 24px;
    border-radius: 20px;
    font-size: 24px;
    font-weight: 800;
    text-align: center;
    margin-top: 25px;
}

.result-fail {
    background: linear-gradient(135deg, rgba(239,68,68,0.20), rgba(244,63,94,0.16));
    border: 1px solid rgba(248,113,113,0.35);
    color: #fecaca;
    padding: 24px;
    border-radius: 20px;
    font-size: 24px;
    font-weight: 800;
    text-align: center;
    margin-top: 25px;
}

.small-text {
    color: #94a3b8;
    font-size: 14px;
    line-height: 1.7;
}

div[data-testid="stExpander"] {
    background: rgba(30, 41, 59, 0.45);
    border-radius: 16px;
    border: 1px solid rgba(148,163,184,0.18);
}
</style>
""", unsafe_allow_html=True)

# Dummy dataset inline
data = pd.DataFrame({
    "StudyHours": [5,2,6,1,4,3,7,2,5,1,6,3,4,2,7,5,1,6,3,4],
    "Attendance": [90,50,95,40,80,60,98,45,88,35,92,55,75,48,96,85,30,93,58,78],
    "SleepHours": [7,6,8,5,7,6,8,5,7,4,8,6,7,5,8,7,4,8,6,7],
    "PreviousMarks": [75,40,85,30,65,50,90,35,78,25,82,48,60,38,91,73,20,84,52,67],
    "Assignments": [1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,1,0,1,0,1],
    "Result": [1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,1,0,1,0,1]
})

X = data[["StudyHours", "Attendance", "SleepHours", "PreviousMarks", "Assignments"]]
y = data["Result"]

model = LogisticRegression()
model.fit(X, y)

accuracy = model.score(X, y)

st.markdown('<div class="hero-card">', unsafe_allow_html=True)

st.markdown('<div class="badge">AI / Machine Learning Project</div>', unsafe_allow_html=True)
st.markdown('<div class="title">🎓 Student Performance Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A professional machine learning dashboard that predicts whether a student is likely to pass or fail using study hours, attendance, sleep routine, previous marks, and assignment completion.</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.35, 0.85], gap="large")

with left:
    st.markdown('<div class="input-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📌 Enter Student Details</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        study_hours = st.number_input("Study Hours per Day", 0.0, 12.0, 5.0, 0.5)
        sleep_hours = st.number_input("Sleep Hours per Day", 0.0, 12.0, 7.0, 0.5)
        assignments = st.selectbox("Assignments Completed?", ["Yes", "No"])

    with col2:
        attendance = st.number_input("Attendance Percentage", 0, 100, 75, 1)
        previous_marks = st.number_input("Previous Marks", 0, 100, 60, 1)

    assignment_value = 1 if assignments == "Yes" else 0

    predict = st.button("Predict Student Result")

    if predict:
        input_data = pd.DataFrame(
            [[study_hours, attendance, sleep_hours, previous_marks, assignment_value]],
            columns=["StudyHours", "Attendance", "SleepHours", "PreviousMarks", "Assignments"]
        )

        result = model.predict(input_data)[0]

        if result == 1:
            st.markdown(
                '<div class="result-pass">✅ Prediction: Student is likely to PASS</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-fail">❌ Prediction: Student is likely to FAIL</div>',
                unsafe_allow_html=True
            )

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="info-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Model Summary</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="small-text">This model uses Logistic Regression to classify student performance into Pass or Fail based on academic behavior and previous performance.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="metric-badge">
            <div class="metric-label">MODEL ACCURACY</div>
            <div class="metric-value">{accuracy * 100:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <br>
        <div class="small-text">
        <b>Algorithm:</b> Logistic Regression<br>
        <b>Input Features:</b> 5<br>
        <b>Output:</b> Pass / Fail<br>
        <b>Project Type:</b> Supervised ML
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('</div>', unsafe_allow_html=True)

with st.expander("📁 View Training Dataset"):
    st.dataframe(data, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)
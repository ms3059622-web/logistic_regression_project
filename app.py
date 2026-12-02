import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="Student Success Predictor",
    page_icon="🎓",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

st.title("🎓 Student Success Predictor")
st.subheader("Pass/Fail Prediction Using Logistic Regression")

st.write(
    "Enter student academic details to predict "
    "the probability of passing."
)

# Load dataset
df = pd.read_csv(BASE_DIR / "student_performance.csv")

features = [
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_completion",
    "internal_marks"
]

X = df[features]
y = df["result"]

# Train and test model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

st.success("Machine learning model trained successfully!")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

st.header("Enter Student Details")

study_hours = st.slider(
    "Study Hours Per Day", 1.0, 10.0, 5.0, 0.5
)

attendance = st.slider(
    "Attendance (%)", 40, 100, 75
)

previous_marks = st.slider(
    "Previous Exam Marks", 25, 100, 65
)

assignment_completion = st.slider(
    "Assignment Completion (%)", 20, 100, 75
)

internal_marks = st.slider(
    "Internal Marks (out of 50)", 10, 50, 30
)

if st.button("Predict Student Result", type="primary"):

    new_student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_completion": assignment_completion,
        "internal_marks": internal_marks
    }])

    prediction = model.predict(new_student)[0]
    probability = model.predict_proba(new_student)[0][1]

    st.divider()
    st.header("Prediction Result")

    st.metric(
        "Probability of Passing",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.success("🎉 Predicted Result: PASS")
    else:
        st.error("Predicted Result: FAIL")

    st.progress(float(probability))

st.divider()

st.subheader("Project Information")
st.write("Algorithm: Logistic Regression")
st.write("Dataset: 300 synthetic student records")
st.write("Input Features: 5")
st.write("Output Classes: Pass and Fail")

st.caption(
    "Educational demonstration using synthetic data. "
    "Predictions are not real-world academic assessments."
)

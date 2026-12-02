import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(BASE_DIR / "student_performance.csv")

print("DATASET LOADED SUCCESSFULLY!")

print("\nFirst 10 records:")
print(df.head(10))

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()


# Check missing values

print("\nMissing values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Remove duplicate records
df = df.drop_duplicates()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("\nDATA CLEANING COMPLETED!")

print("Remaining records:", len(df))

print("Total missing values:",
      df.isnull().sum().sum())

print("Duplicate records:",
      df.duplicated().sum())


# Pass and Fail analysis

print("\nPASS AND FAIL STUDENT COUNT:")

print(df["result"].value_counts())

print("\nPass percentage:")

print(round((df["result"].mean()) * 100, 2), "%")


import matplotlib.pyplot as plt

result_counts = df["result"].value_counts().sort_index()

result_counts.plot(
    kind="bar",
    figsize=(7, 5)
)

plt.title("Student Pass and Fail Analysis")
plt.xlabel("Result (0 = Fail, 1 = Pass)")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# STAGE 3: FEATURE SELECTION

print("\nFEATURE SELECTION STARTED!")

# Select input features
X = df[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignment_completion",
        "internal_marks"
    ]
]

# Select target variable
y = df["result"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Data Shape:", X.shape)
print("Target Data Shape:", y.shape)


# TRAIN-TEST SPLITTING

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLITTING COMPLETED!")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# STAGE 4: LOGISTIC REGRESSION MODEL

from sklearn.linear_model import LogisticRegression

print("\nLOGISTIC REGRESSION MODEL TRAINING STARTED!")

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")

# Make predictions
y_pred = model.predict(X_test)

print("\nACTUAL RESULTS:")
print(y_test.values)

print("\nPREDICTED RESULTS:")
print(y_pred)

# STAGE 5: MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("\nMODEL EVALUATION STARTED!")

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(round(accuracy * 100, 2), "%")

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"],
    zero_division=0
))

print("\nMODEL EVALUATION COMPLETED!")
# STAGE 6: DATA VISUALIZATION

import matplotlib.pyplot as plt

# Graph 1: Pass and Fail Distribution

plt.figure(figsize=(7, 5))

df["result"].value_counts().sort_index().plot(
    kind="bar"
)

plt.title("Student Pass and Fail Distribution")
plt.xlabel("Result (0 = Fail, 1 = Pass)")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Graph 2: Actual vs Predicted Results

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

comparison_counts = pd.crosstab(
    comparison["Actual"],
    comparison["Predicted"]
)

comparison_counts.plot(
    kind="bar",
    figsize=(7, 5)
)

plt.title("Actual vs Predicted Student Results")
plt.xlabel("Actual Result (0 = Fail, 1 = Pass)")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Graph 3: Confusion Matrix

import seaborn as sns

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.tight_layout()
plt.show()

print("\nALL GRAPHS CREATED SUCCESSFULLY!")

# STAGE 7: STUDENT PREDICTION SYSTEM

print("\n================================")
print("   STUDENT SUCCESS PREDICTOR")
print("================================")

print("\nEnter Student Details:")

study_hours = float(input("Study hours per day: "))

attendance = float(input("Attendance percentage: "))

previous_marks = float(input("Previous exam marks: "))

assignment_completion = float(
    input("Assignment completion percentage: ")
)

internal_marks = float(input("Internal marks (out of 50): "))


# Prepare student data

new_student = pd.DataFrame([{
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_marks": previous_marks,
    "assignment_completion": assignment_completion,
    "internal_marks": internal_marks
}])


# Predict student result

prediction = model.predict(new_student)

probability = model.predict_proba(new_student)

pass_probability = probability[0][1] * 100


print("\n================================")
print("       PREDICTION RESULT")
print("================================")

if prediction[0] == 1:
    print("PREDICTED RESULT: PASS")
else:
    print("PREDICTED RESULT: FAIL")

print("Probability of Passing:",
      round(pass_probability, 2), "%")

print("\nPREDICTION COMPLETED!")

# STAGE 8: SAVE TRAINED MODEL

import pickle

model_path = BASE_DIR / "student_prediction_model.pkl"

with open(model_path, "wb") as file:
    pickle.dump(model, file)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Model location:", model_path)

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

students = []

for i in range(1, 301):

    study_hours = round(np.random.uniform(1, 10), 1)
    attendance = np.random.randint(40, 101)
    previous_marks = np.random.randint(25, 101)
    assignment_completion = np.random.randint(20, 101)
    internal_marks = np.random.randint(10, 51)

    score = (
        study_hours * 4
        + attendance * 0.25
        + previous_marks * 0.20
        + assignment_completion * 0.10
        + internal_marks * 0.30
    )

    pass_fail = 1 if score >= 65 else 0

    students.append({
        "student_id": f"STU{i:03d}",
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_completion": assignment_completion,
        "internal_marks": internal_marks,
        "result": pass_fail
    })

df = pd.DataFrame(students)

file_path = Path(__file__).resolve().parent / "student_performance.csv"

df.to_csv(file_path, index=False)

print("LOGISTIC REGRESSION DATASET CREATED SUCCESSFULLY!")
print("Total students:", len(df))
print("Total features:", len(df.columns) - 2)
print("Total columns:", len(df.columns))
print("\nPass/Fail distribution:")
print(df["result"].value_counts())
print("\nDataset shape:", df.shape)
print("Dataset saved at:", file_path)

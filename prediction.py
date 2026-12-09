import pandas as pd
import joblib
from pathlib import Path

# 1. Load saved model
folder = Path(__file__).resolve().parent

saved_data = joblib.load(
    folder / "student_performance_model.pkl"
)

model = saved_data["model"]
preprocessor = saved_data["preprocessor"]

# 2. Enter new student details
new_student = pd.DataFrame([{
    "Age": 19,
    "Study_Hours": 5.0,
    "Attendance": 85,
    "Previous_Exam_Score": 75,
    "Assignment_Marks": 80,
    "Learning_Method": "Self Study",
    "Sleep_Hours": 8.0,
    "Internet_Access": "Yes",
    "Extracurricular_Hours": 2.0
}])

# 3. Preprocess new student data
student_processed = preprocessor.transform(new_student)

# 4. Predict final marks
prediction = model.predict(student_processed)

# 5. Display result
print("\nSTUDENT PERFORMANCE PREDICTION")

print("Predicted Final Marks:", round(prediction[0], 2))

print("\nPrediction Completed Successfully!")
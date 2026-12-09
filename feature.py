import pandas as pd
from pathlib import Path

#load cleaned data set 
folder = Path(__file__).resolve().parent

df=pd.read_csv(
    folder/ "student_performance_cleaned.csv"
)
print("DATASET:")
print(df.head())

#select independent variable (x)
x= df[
    [
        "Age",
        "Study_Hours",
        "Attendance",
        "Previous_Exam_Score",
        "Assignment_Marks",
        "Learning_Method",
        "Sleep_Hours",
        "Internet_Access",
        "Extracurricular_Hours"
    ]
]
#select dependent variable (y)

y=df["Final_Marks"]

#display selected features 

print("\n INDEPENDENT VARIABLES (X):")
print(x.head())

print("\n DEPENDENT VARIABLES (y):")
print(y.head())

#display features names 

print("\n FEATURES DATA TYPES:")
print(x.dtypes)

#cheack numerical correlation 

numeric_df = df.select_dtypes(include="number")
print("\nCORRELATION WITH FINAL MARK:")

correlation= (
    numeric_df.corr()["Final_Marks"]
    .drop(["Final_Marks", "Student_ID"], errors="ignore")
    .sort_values(ascending=False)
)
print(correlation)

#display shapes 

print("\nX shape:")
print(x.shape)

print("\ny shape:")
print(y.shape)

print("\nFEATURES SELECTION COMPLETED")
import pandas as pd
import numpy as np
from pathlib import Path
#1 get project folder
folder = Path (__file__).resolve().parent

#2 load csv data set

csv_file = folder/"dummy.csv"
if not csv_file.exists():
    raise FileNotFoundError(
        "please keep student_performance.csv in the student folder"
    )
df= pd.read_csv(csv_file)
print("orginal dataset:")
print(df.head)

#3 clean column name

df.column = df.columns.str.strip()

#replace empty srring with missing value 

df=df.replace (r"^\s*$, np.nan, regex=True")

#4 check data set shape 

print("\n DATASET SHAPE :")
print(df.shape)

#5 check missing values
print("\n MISSING VLAUES:")
print(df.isnull().sum)

#6 check duplicate recordes
print("\n DUPLICATE RECORDES:")
print(df.duplicated().sum())

#remove exact duplicate records
df=df.drop_duplicates()

#7 convert numerical columns into numeric format

numeric_columns = [
    "Student_ID",
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Exam_Score",
    "Assignment_Marks",
    "Sleep_Hours",
    "Extracurricular_Hours",
    "Final_Marks"
]
for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

#8 handle invalid numeric value 

valid_range ={
    "Student_ID": (1, 1000000),
    "Age": (0, 100),
    "Study_Hours": (0, 24),
    "Attendance": (0, 100),
    "Previous_Exam_Score": (0, 100),
    "Assignment_Marks": (0, 100),
    "Sleep_Hours": (0, 24),
    "Extracurricular_Hours": (0, 24),
    "Final_Marks": (0, 100)
}
for column, (minimum, maximum) in valid_range.items():
    df.loc[
    ~df[column].between(minimum,maximum),
    column
] = np.nan

# 9 clean learning_method

df["Learning_Method"]=(
    df["Learning_Method"]
    .astype("string")
    .str.strip()
    .str.title()
)

valid_methods =[
    "self study",
    "group study",
    "online learning",
    "coaching"
]
df.loc[
    ~df["Learning_Method"].isin(valid_methods),
    "Learning_Method"
] = pd.NA

# 10. Clean Internet_Access
df["Internet_Access"] = (
    df["Internet_Access"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "no": "No"
    })
)

# 11. Remove rows with missing Student_ID
df = df.dropna(subset=["Student_ID"])

# Student IDs should be unique
print("\nDuplicate Student IDs:")
print(df["Student_ID"].duplicated().sum())

df = df.drop_duplicates(
    subset=["Student_ID"],
    keep="first"
)

# 12. Remove rows with missing target values
# Final_Marks is the value we want to predict
df = df.dropna(subset=["Final_Marks"])

# 13. Fill missing numerical feature values using median
feature_columns = [
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Exam_Score",
    "Assignment_Marks",
    "Sleep_Hours",
    "Extracurricular_Hours"
]

for column in feature_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )

# 14. Fill missing categorical values using mode

categorical_fallbacks = {
    "Learning_Method": "Self Study",
    "Internet_Access": "Unknown"
}

for column, fallback in categorical_fallbacks.items():

    modes = df[column].mode(dropna=True)

    if not modes.empty:
        fill_value = modes.iloc[0]
    else:
        fill_value = fallback

    df[column] = df[column].fillna(fill_value)

print("\nCategorical Missing Values Handled!")
# Convert Student_ID to integer
df["Student_ID"] = df["Student_ID"].astype(int)

# 15. Display cleaned dataset
print("\nCLEANED DATASET:")
print(df.head(10))

# 16. Check missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

# 17. Final dataset shape
print("\nFINAL DATASET SHAPE:")
print(df.shape)

# 18. Save cleaned dataset
output_file = folder / "student_performance_cleaned.csv"

df.to_csv(output_file, index=False)

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")
print("Saved file:", output_file)

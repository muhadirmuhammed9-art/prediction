import pandas as pd
from pathlib import Path


# 1. Load cleaned dataset

folder = Path(__file__).resolve().parent


df=pd.read_csv(
    folder/ "student_performance_cleaned.csv"

)
print("CLEANED DATASET:")
print(df.head)


# 2. Dataset information
print("\n DATASET SHAPE:")
print(df.shape)

print("\n DATA TYPES:")
print(df.dtypes)

print("\n STATISTICAL DESCRIPTION:")
print(df.describe())

# 3. Average study hours
print("\nAVERAGE STUDY HOURS:")
print(df["Study_Hours"].mean())

# 4. Average attendance
print("\nAVERAGE ATTENDANCE:")
print(df["Attendance"].mean())

# 5. Highest and lowest final marks
print("\nHIGHEST FINAL MARKS:")
print(df["Final_Marks"].max())

print("\nLOWEST FINAL MARKS:")
print(df["Final_Marks"].min())

# 6. Students scoring above 80
print("\nSTUDENTS SCORING ABOVE 80:")
print(df[df["Final_Marks"] > 80])

# 7. Students studying more than 5 hours
print("\nSTUDENTS STUDYING MORE THAN 5 HOURS:")
print(df[df["Study_Hours"] > 5])

# 8. Count students by learning method
print("\nLEARNING METHOD COUNTS:")
print(df["Learning_Method"].value_counts())

# 9. Average final marks by learning method
print("\nAVERAGE MARKS BY LEARNING METHOD:")
print(
    df.groupby("Learning_Method")["Final_Marks"]
    .mean()
    .sort_values(ascending=False)
)

# 10. Correlation between numerical features
numeric_df = df.drop(
    columns=["Student_ID"],
    errors="ignore"
).select_dtypes(include="number")

correlation = numeric_df.corr()

print("\nCORRELATION MATRIX:")
print(correlation)

# 11. Features correlated with Final Marks
print("\nFEATURES RELATED TO FINAL MARKS:")

final_correlation = (
    correlation["Final_Marks"]
    .drop("Final_Marks")
    .sort_values(ascending=False)
)

print(final_correlation)

# 12. Missing values check
print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nEDA COMPLETED SUCCESSFULLY!")



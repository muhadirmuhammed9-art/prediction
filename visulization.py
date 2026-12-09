
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Load cleaned dataset
folder = Path(__file__).resolve().parent

df = pd.read_csv(
    folder / "student_performance_cleaned.csv"
)

print("Dataset Loaded Successfully!")
print(df.head())

# 2. Histogram of Final Marks
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Final_Marks",
    bins=10,
    kde=True
)

plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# 3. Study Hours vs Final Marks
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Final_Marks"
)

plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.show()

# 4. Attendance vs Final Marks
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Final_Marks"
)

plt.title("Attendance vs Final Marks")
plt.xlabel("Attendance")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.show()

# 5. Learning Method vs Final Marks
plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="Learning_Method",
    y="Final_Marks"
)

plt.title("Average Final Marks by Learning Method")
plt.xlabel("Learning Method")
plt.ylabel("Average Final Marks")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# 6. Sleep Hours vs Final Marks
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Sleep_Hours",
    y="Final_Marks"
)

plt.title("Sleep Hours vs Final Marks")
plt.xlabel("Sleep Hours")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.show()

# 7. Boxplot of Final Marks
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Final_Marks"
)

plt.title("Final Marks Outlier Analysis")
plt.xlabel("Final Marks")
plt.tight_layout()
plt.show()

# 8. Correlation Heatmap
numeric_df = df.drop(
    columns=["Student_ID"],
    errors="ignore"
).select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nDATA VISUALIZATION COMPLETED SUCCESSFULLY!")

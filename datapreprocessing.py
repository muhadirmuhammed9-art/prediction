import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

#load cleaned data set

folder= Path(__file__).resolve().parent

df=pd.read_csv (

    folder /"student_performance_cleaned.csv"

)
print("orginal dataset")
print(df.head())

#remove duplicate records

df =df.drop_duplicates()

print("\n dataset shape:")
print(df.shape)

#select independent variable x
numeric_fetures = [
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Exam_Score",
    "Assignment_Marks",
    "Sleep_Hours",
    "Extracurricular_Hours"
]

categorical_fetures =[
    "Learning_Method",
    "Internet_Access",

]
x= df[numeric_fetures+categorical_fetures]

#select dependent varible y

y= pd.to_numeric(df["Final_Marks"],errors="coerce")


# 5. Convert numeric columns
for column in numeric_fetures:
    x[column] = pd.to_numeric(
        x[column], errors="coerce"
    )

# Clean categorical columns
for column in categorical_fetures:
    x[column] = (
        x[column]
        .astype("object")
        .replace(r"^\s*$", np.nan, regex=True)
    )

# 6. Remove rows with missing target values
valid_rows = y.notna()

X = x.loc[valid_rows]
y = y.loc[valid_rows]

print("\nIndependent Variables (X):")
print(X.head())

print("\nDependent Variable (y):")
print(y.head())

# 7. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

#outlier detection using IQR
# Numerical features
numeric_features = X_train.select_dtypes(
    include=['int64', 'float64']
).columns

# Store lower and upper boundaries
lower = {}
upper = {}

# Calculate IQR using training data
for column in numeric_features:

    q1 = X_train[column].quantile(0.25)
    q3 = X_train[column].quantile(0.75)

    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        lower[column] = X_train[column].min()
        upper[column] = X_train[column].max()
        continue

    lower[column] = q1 - 1.5 * iqr
    upper[column] = q3 + 1.5 * iqr

    # Detect outliers in training data
    outliers = X_train[
        (X_train[column] < lower[column]) |
        (X_train[column] > upper[column])
    ]

    print(f"\nOutliers in {column}:")
    print("Total outliers:", len(outliers))

# Apply capping to training data
for column in numeric_features:

    X_train[column] = X_train[column].clip(
        lower=lower[column],
        upper=upper[column]
    )

    # Apply the same boundaries to testing data
    X_test[column] = X_test[column].clip(
        lower=lower[column],
        upper=upper[column]
    )

print("\nOUTLIER HANDLING COMPLETED!")


# 8. Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 9. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        drop="first"
    ))
])

# 10. Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numeric_pipeline, numeric_fetures),
        ("categorical", categorical_pipeline, categorical_fetures)
    ],
    sparse_threshold=0
)

# 11. Fit and transform training data
X_train_processed = preprocessor.fit_transform(X_train)

# 12. Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\nTRAINING DATA AFTER PREPROCESSING:")
print(X_train_processed[:5])

print("\nTESTING DATA AFTER PREPROCESSING:")
print(X_test_processed[:5])

# 13. Display transformed feature names
print("\nPROCESSED FEATURE NAMES:")
print(preprocessor.get_feature_names_out())

# 14. Display final shapes
print("\nFINAL DATA SHAPES:")

print("X_train:", X_train_processed.shape)
print("X_test:", X_test_processed.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")


#model building


# MODEL BUILDING

from sklearn.linear_model import LinearRegression

# 1. Create Linear Regression model
model = LinearRegression()

# 2. Train the model
model.fit(X_train_processed, y_train)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

# 3. Display coefficients
print("\nMODEL COEFFICIENTS:")
print(model.coef_)

# 4. Display intercept
print("\nMODEL INTERCEPT:")
print(model.intercept_)

# 5. Make predictions using testing data
y_pred = model.predict(X_test_processed)

print("\nPREDICTED FINAL MARKS:")
print(y_pred)

# 6. Compare actual and predicted marks
comparison = pd.DataFrame({
    "Actual Marks": y_test.values,
    "Predicted Marks": y_pred
})

comparison["Difference"] = (
    comparison["Actual Marks"] -
    comparison["Predicted Marks"]
)

print("\nACTUAL VS PREDICTED MARKS:")
print(comparison)

print("\nMODEL BUILDING COMPLETED!")


#model evaluation

#calculate mae

mae =mean_absolute_error (y_test, y_pred)

mae=("\n MEAN ABSOLUTE ERROR:")
print(mae)

#calculate mse

mse= mean_squared_error(y_test,y_pred)

print("\n MEAN SQUARED ERROR:")
print(mse)

#calaculate rmse

rmse= np.sqrt(mse)
print("\n ROOT MEAN SQUARED ERROR:")
print(rmse)

# 4. Calculate R2 Score
r2 = r2_score(y_test, y_pred)

print("\nR2 SCORE:")
print(r2)

# 5. Interpret model performance
print("\nMODEL PERFORMANCE:")

if r2 >= 0.8:
    print("Strong model fit")

elif r2 >= 0.5:
    print("Moderate model fit")

elif r2 >= 0:
    print("Weak model fit")

else:
    print("Poor model fit")

print("\nMODEL EVALUATION COMPLETED!")

# Save model and preprocessing object

joblib.dump(
    {
        "model": model,
        "preprocessor": preprocessor
    },
    folder / "student_performance_model.pkl"
)

print("Model saved successfully!")

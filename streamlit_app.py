
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# 1. Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# 2. Get project folder
folder = Path(__file__).resolve().parent

model_path = folder / "student_performance_model.pkl"

# 3. Check model file
if not model_path.exists():
    st.error(
        "Model not found. Please run datapreprocessing.py first."
    )
    st.stop()

# 4. Load saved model
try:
    saved_data = joblib.load(model_path)

    model = saved_data["model"]
    preprocessor = saved_data["preprocessor"]

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# 5. Website heading
st.title("🎓 Student Performance Predictor")

st.write(
    "Enter student academic details to predict final examination marks."
)

st.divider()


# 6. Student details form
st.subheader("Enter Student Details")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=14,
            max_value=100,
            value=19
        )

        study_hours = st.number_input(
            "Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=85.0
        )

        previous_score = st.number_input(
            "Previous Examination Score",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        assignment_marks = st.number_input(
            "Assignment Marks",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

    with col2:

        learning_method = st.selectbox(
            "Learning Method",
            [
                "Self Study",
                "Group Study",
                "Online Learning",
                "Coaching"
            ]
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.5
        )

        internet_access = st.selectbox(
            "Internet Access",
            ["Yes", "No"]
        )

        extracurricular_hours = st.number_input(
            "Extracurricular Hours",
            min_value=0.0,
            max_value=24.0,
            value=2.0,
            step=0.5
        )

    submit = st.form_submit_button(
        "Predict Final Marks",
        use_container_width=True
    )


# 7. Make prediction
if submit:

    # Create new student DataFrame
    new_student = pd.DataFrame([{
        "Age": age,
        "Study_Hours": study_hours,
        "Attendance": attendance,
        "Previous_Exam_Score": previous_score,
        "Assignment_Marks": assignment_marks,
        "Learning_Method": learning_method,
        "Sleep_Hours": sleep_hours,
        "Internet_Access": internet_access,
        "Extracurricular_Hours": extracurricular_hours
    }])

    try:

        # Apply saved preprocessing
        student_processed = preprocessor.transform(
            new_student
        )

        # Predict final marks
        prediction = model.predict(
            student_processed
        )[0]

        # 8. Display prediction result
        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            label="Predicted Final Marks",
            value=f"{prediction:.2f} / 100"
        )

        # Performance feedback
        if prediction >= 75 and prediction <= 100:

            st.success(
                "Excellent predicted performance!"
            )

        elif prediction >= 60:

            st.info(
                "Good predicted performance!"
            )

        elif prediction >= 50:

            st.warning(
                "Moderate predicted performance."
            )

        else:

            st.warning(
                "More academic support may be helpful."
            )

        if prediction < 0 or prediction > 100:

            st.warning(
                "Prediction is outside the expected 0–100 range."
            )

        # 9. Display student information
        st.subheader("Student Information")

        st.dataframe(
            new_student,
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# 10. Footer
st.divider()

st.caption(
    "Built using Python, Pandas, Scikit-learn and Streamlit."
)

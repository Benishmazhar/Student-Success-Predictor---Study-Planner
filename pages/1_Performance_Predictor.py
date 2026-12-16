
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Performance Predictor",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "model" / "best_model.pkl"
INFO_PATH = BASE_DIR / "model" / "model_info.json"


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("📊 Student Performance Predictor")

st.write(
    """
    Estimate a student's final academic performance using
    personal information, study habits, educational support,
    and previous academic grades.
    """
)

st.info(
    """
    **How this prediction works**

    This model uses G1 and G2, which represent the student's
    first-period and second-period grades, to estimate the
    final performance category.
    
    Enter actual previous grades whenever available.
    Both grades must be between 0 and 20.
    """
)

# ==========================================
# 3. CHECK MODEL
# ==========================================

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Run model/train_model.py first."
    )
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# ==========================================
# 4. STUDENT INFORMATION
# ==========================================

st.divider()

st.subheader("Student Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Personal Information")

        age = st.number_input(
            "Student Age",
            min_value=15,
            max_value=22,
            value=17
        )

        health = st.select_slider(
            "Current Health Status",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: {
                1: "1 - Very bad",
                2: "2 - Bad",
                3: "3 - Fair",
                4: "4 - Good",
                5: "5 - Very good"
            }[x]
        )

        absences = st.number_input(
            "Number of School Absences",
            min_value=0,
            max_value=93,
            value=0
        )

        failures = st.selectbox(
            "Previous Class Failures",
            options=[0, 1, 2, 3]
        )

    with col2:

        st.markdown("### Study Habits and Support")

        studytime = st.selectbox(
            "Weekly Study Time",
            options=[1, 2, 3, 4],
            index=1,
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )

        schoolsup = st.selectbox(
            "Extra School Support",
            ["yes", "no"]
        )

        famsup = st.selectbox(
            "Family Educational Support",
            ["yes", "no"]
        )

        activities = st.selectbox(
            "Extracurricular Activities",
            ["yes", "no"]
        )

        internet = st.selectbox(
            "Internet Access at Home",
            ["yes", "no"]
        )

    # ======================================
    # PREVIOUS GRADES
    # ======================================

    st.divider()

    st.markdown("### Previous Academic Grades")

    st.write(
        "Enter the student's previous-period grades."
    )

    grade_col1, grade_col2 = st.columns(2)

    with grade_col1:

        G1 = st.number_input(
            "First Period Grade (G1)",
            min_value=0,
            max_value=20,
            value=10,
            step=1,
            help="Grade from 0 to 20."
        )

    with grade_col2:

        G2 = st.number_input(
            "Second Period Grade (G2)",
            min_value=0,
            max_value=20,
            value=10,
            step=1,
            help="Grade from 0 to 20."
        )

    st.caption(
        "Use actual previous grades. Do not enter estimated "
        "grades if actual results are available."
    )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Student Performance",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 5. MAKE PREDICTION
# ==========================================

if submitted:

    student_data = pd.DataFrame([{

        "age": age,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "activities": activities,
        "absences": absences,
        "health": health,
        "internet": internet,
        "G1": G1,
        "G2": G2

    }])

    try:

        prediction = model.predict(student_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        if prediction == "Excellent":

            st.success(
                "🌟 Predicted Performance: Excellent"
            )

        elif prediction == "Average":

            st.info(
                "📘 Predicted Performance: Average"
            )

        else:

            st.warning(
                "⚠️ Predicted Performance: Needs Improvement"
            )

        # ==================================
        # PROBABILITY BREAKDOWN
        # ==================================

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                student_data
            )[0]

            probability_data = pd.DataFrame({

                "Performance Category": model.classes_,

                "Estimated Probability (%)":
                    probabilities * 100

            })

            probability_data = probability_data.sort_values(
                "Estimated Probability (%)",
                ascending=True
            )

            st.subheader("Prediction Breakdown")

            fig = px.bar(
                probability_data,
                x="Estimated Probability (%)",
                y="Performance Category",
                orientation="h",
                text="Estimated Probability (%)",
                range_x=[0, 100],
                color="Performance Category",
                color_discrete_map={
                    "Needs Improvement": "#E57373",
                    "Average": "#64B5F6",
                    "Excellent": "#81C784"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                showlegend=False,
                height=350,
                xaxis_title="Estimated Probability (%)",
                yaxis_title="",
                margin=dict(l=20, r=60, t=30, b=30)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Probabilities are model estimates, not "
                "guarantees of actual academic outcomes."
            )

        # ==================================
        # SUGGESTED ACTIONS
        # ==================================

        st.divider()

        st.subheader("Suggested Next Steps")

        if prediction == "Excellent":

            st.write(
                """
                - Maintain consistent study habits.
                - Continue practising challenging topics.
                - Set higher academic learning goals.
                - Maintain a healthy study-life balance.
                """
            )

        elif prediction == "Average":

            st.write(
                """
                - Create a structured weekly study timetable.
                - Give extra attention to difficult subjects.
                - Review previous lessons regularly.
                - Monitor academic progress.
                """
            )

        else:

            st.write(
                """
                - Establish a consistent study routine.
                - Identify subjects requiring extra attention.
                - Seek additional academic support.
                - Review attendance and study habits.
                """
            )

        st.info(
            """
            **Important:** This is an estimate based on historical
            student data. It should support educational planning,
            not replace teachers' assessments or professional
            academic guidance.
            """
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )

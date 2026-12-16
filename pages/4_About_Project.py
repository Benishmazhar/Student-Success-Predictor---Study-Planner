
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="About Project",
    page_icon="📘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_INFO_PATH = BASE_DIR / "model" / "model_info.json"
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"


# ==========================================
# LOAD PROJECT INFORMATION
# ==========================================

def load_model_info():
    if not MODEL_INFO_PATH.exists():
        return None

    with open(MODEL_INFO_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_dataset_summary():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH, sep=";")

    return {
        "records": len(data),
        "features": len(data.columns)
    }


model_info = load_model_info()
dataset_info = load_dataset_summary()


# ==========================================
# INTRODUCTION
# ==========================================

st.title("📘 About the Project")

st.write(
    """
    **Student Success Predictor & Study Planner** is a machine
    learning application designed to explore factors associated
    with student academic performance.

    The application combines a performance prediction tool,
    a personalised study planner, and an interactive analytics
    dashboard.
    """
)

st.divider()


# ==========================================
# PROJECT OBJECTIVES
# ==========================================

st.header("Project Objectives")

st.markdown(
    """
    - Predict student performance using selected student information.
    - Help students organise their study schedules.
    - Explore academic patterns through data visualisations.
    - Demonstrate the application of machine learning in education.
    """
)


# ==========================================
# APPLICATION FEATURES
# ==========================================

st.divider()
st.header("How the Application Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📊 Performance Predictor")
    st.write(
        "Enter student information and previous academic "
        "grades to estimate a performance category."
    )

with col2:
    st.subheader("📅 Study Planner")
    st.write(
        "Create a weekly timetable and organise study sessions."
    )

with col3:
    st.subheader("📈 Performance Analytics")
    st.write(
        "Explore student data through interactive charts."
    )


# ==========================================
# DATASET INFORMATION
# ==========================================

st.divider()
st.header("Dataset Information")

st.write(
    """
    This project uses the UCI Student Performance dataset,
    specifically the Mathematics dataset (student-mat.csv).

    It contains student demographic information, family
    circumstances, educational support, study habits,
    and academic grades.
    """
)

if dataset_info:
    col1, col2 = st.columns(2)

    col1.metric("Student Records", dataset_info["records"])
    col2.metric("Original Dataset Features", dataset_info["features"])
else:
    st.warning("Dataset file could not be found.")


# ==========================================
# PERFORMANCE CATEGORIES
# ==========================================

st.divider()
st.header("Performance Categories")

categories = pd.DataFrame({
    "Performance Category": [
        "Needs Improvement",
        "Average",
        "Excellent"
    ],
    "Final Grade Range": [
        "Below 10",
        "10 to below 15",
        "15 to 20"
    ]
})

st.dataframe(
    categories,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# MODEL FEATURES
# ==========================================

st.divider()
st.header("Features Used for Prediction")

st.write(
    """
    The prediction model uses 11 selected features, including
    student characteristics, study habits, educational support,
    and previous examination grades.
    
    G1 represents the first-period grade, while G2 represents
    the second-period grade. Both are used to estimate the
    student's final performance category.
    """
)

feature_descriptions = {
    "age": "Student age in years.",
    "studytime": "Weekly study-time category.",
    "failures": "Recorded previous class failures.",
    "schoolsup": "Additional educational support from school.",
    "famsup": "Educational support from family.",
    "activities": "Participation in extracurricular activities.",
    "absences": "Number of school absences.",
    "health": "Self-reported health rating from 1 to 5.",
    "internet": "Internet access at home.",
    "G1": "First-period academic grade (0–20).",
    "G2": "Second-period academic grade (0–20)."
}

if model_info:
    selected_features = model_info.get(
        "features",
        list(feature_descriptions.keys())
    )
else:
    selected_features = list(feature_descriptions.keys())

columns = st.columns(3)

for index, name in enumerate(selected_features):
    with columns[index % 3]:
        with st.container(border=True):
            st.markdown(f"**{name.upper()}**")
            st.caption(
                feature_descriptions.get(
                    name,
                    "Student information used by the model."
                )
            )


# ==========================================
# MACHINE LEARNING METHODOLOGY
# ==========================================

st.divider()
st.header("Machine Learning Methodology")

st.write(
    """
    Seven classification algorithms were compared using
    stratified cross-validation.
    """
)

st.markdown(
    """
    1. Logistic Regression
    2. Random Forest
    3. Extra Trees
    4. Decision Tree
    5. K-Nearest Neighbors
    6. Support Vector Machine
    7. Gradient Boosting
    """
)

st.write(
    """
    The dataset was divided into training and testing sets.
    Cross-validation was performed on the training data.

    Macro F1 was used to select the best-performing algorithm.
    The selected model was then evaluated using a separate
    test set.
    """
)


# ==========================================
# MODEL RESULTS
# ==========================================

st.divider()
st.header("Model Training and Evaluation")

if model_info:

    st.subheader("Selected Model")

    st.success(
        f"Selected Algorithm: {model_info.get('best_model', 'N/A')}"
    )

    experiment = model_info.get(
        "best_experiment",
        "With Previous Grades"
    )

    st.caption(f"Prediction experiment: {experiment}")

    metrics = model_info.get("test_metrics", {})

    if metrics:

        st.subheader("Final Test Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics.get('accuracy', 0) * 100:.2f}%"
        )

        col2.metric(
            "Macro Precision",
            f"{metrics.get('precision_macro', 0) * 100:.2f}%"
        )

        col3.metric(
            "Macro Recall",
            f"{metrics.get('recall_macro', 0) * 100:.2f}%"
        )

        col4.metric(
            "Macro F1",
            f"{metrics.get('f1_macro', 0) * 100:.2f}%"
        )

    st.subheader("Cross-Validation Comparison")

    cv_results = model_info.get(
        "cross_validation_comparison", []
    )

    if cv_results:

        cv_df = pd.DataFrame(cv_results)

        st.dataframe(
            cv_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        if "Mean CV Macro F1" in cv_df.columns:

            fig = px.bar(
                cv_df.sort_values("Mean CV Macro F1"),
                x="Mean CV Macro F1",
                y="Model",
                orientation="h",
                text="Mean CV Macro F1",
                title="Comparison of Machine Learning Algorithms",
                labels={
                    "Mean CV Macro F1": "Mean Cross-Validation Macro F1",
                    "Model": "Algorithm"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.3f}",
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                xaxis_range=[0, 1],
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"scrollZoom": False}
            )

    st.subheader("Classification Report")

    report = model_info.get("classification_report", {})

    if report:
        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

    st.subheader("Confusion Matrix")

    matrix = model_info.get("confusion_matrix")

    if matrix:
        matrix_df = pd.DataFrame(
            matrix,
            index=model_info.get("class_labels", []),
            columns=model_info.get("class_labels", [])
        )

        fig = px.imshow(
            matrix_df,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Actual vs Predicted Performance"
        )

        fig.update_layout(
            xaxis_title="Predicted Category",
            yaxis_title="Actual Category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"scrollZoom": False}
        )

    st.subheader("Training and Testing Details")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Records",
        model_info.get("training_records", "N/A")
    )

    col2.metric(
        "Testing Records",
        model_info.get("testing_records", "N/A")
    )

    col3.metric(
        "Cross-Validation Folds",
        model_info.get("cross_validation_folds", "N/A")
    )

    st.warning(
        """
        **Model Limitations**

        The model is trained using historical student records.
        Its predictions are estimates and are not guarantees
        of future academic outcomes.

        Previous examination grades contribute to prediction
        performance. Students with similar previous grades
        may still achieve different final results.
        """
    )

else:
    st.warning(
        "Model information is unavailable. Run model/train_model.py."
    )


# ==========================================
# TECHNOLOGIES
# ==========================================

st.divider()
st.header("Technologies Used")

technologies = {
    "Python": "Main programming language",
    "Pandas": "Data manipulation",
    "NumPy": "Numerical operations",
    "Scikit-learn": "Machine learning",
    "Joblib": "Model saving and loading",
    "Plotly": "Interactive visualisations",
    "Streamlit": "Web application interface"
}

for technology, purpose in technologies.items():
    st.markdown(f"- **{technology}:** {purpose}")


# ==========================================
# PROJECT LIMITATIONS
# ==========================================

st.divider()
st.header("Project Limitations")

st.markdown(
    """
    - The dataset contains a relatively small number of student records.
    - The model uses previous examination grades G1 and G2.
    - Student performance depends on many factors not included
      in the dataset.
    - The dataset represents a specific educational context.
    - Results should not automatically be generalised to all
      students or schools.
    - Correlation between student factors and grades does
      not establish causation.
    """
)


# ==========================================
# FINAL NOTE
# ==========================================

st.divider()

st.info(
    """
    **Project Purpose**

    This application demonstrates how machine learning,
    data analysis, and study planning can be combined
    in an educational application.

    Predictions are intended for educational exploration
    and should never be treated as definitive judgements
    of a student's intelligence or academic potential.
    """
)

st.caption(
    "Student Success Predictor & Study Planner | "
    "Python • Machine Learning • Streamlit"
)


import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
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
# 2. LOAD PROJECT INFORMATION
# ==========================================

@st.cache_data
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
# 3. INTRODUCTION
# ==========================================

st.title("📘 About the Project")

st.write(
    """
    **Student Success Predictor & Study Planner** is an
    educational machine learning application designed to
    help explore student academic performance and improve
    study organisation.

    The application combines academic performance prediction,
    a personalised study planner, and interactive data analytics.
    """
)

st.divider()


# ==========================================
# 4. PROJECT OBJECTIVES
# ==========================================

st.header("Project Objectives")

st.markdown(
    """
    - Estimate student academic performance using machine learning.
    - Identify patterns associated with academic achievement.
    - Help students organise their weekly study schedules.
    - Provide interactive visualisations of student performance.
    - Demonstrate the practical application of machine learning
      in education.
    """
)


# ==========================================
# 5. APPLICATION FEATURES
# ==========================================

st.divider()

st.header("Application Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📊 Performance Predictor")
    st.write(
        "Enter student details, study habits, educational "
        "support information, and previous examination grades "
        "to estimate a performance category."
    )

with col2:
    st.subheader("📅 Study Planner")
    st.write(
        "Organise weekly study sessions, manage subjects, "
        "and create a structured study routine."
    )

with col3:
    st.subheader("📈 Performance Analytics")
    st.write(
        "Explore student academic patterns, grade distributions, "
        "and relationships between different student factors."
    )


# ==========================================
# 6. DATASET INFORMATION
# ==========================================

st.divider()

st.header("Dataset Information")

st.write(
    """
    This application uses the UCI Student Performance dataset,
    specifically the Mathematics dataset (student-mat.csv).

    The dataset contains information about student demographics,
    family circumstances, educational support, study habits,
    attendance, and academic grades.
    """
)

if dataset_info:

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Student Records",
        dataset_info["records"]
    )

    col2.metric(
        "Original Dataset Features",
        dataset_info["features"]
    )

else:
    st.warning("Dataset file could not be found.")


# ==========================================
# 7. PERFORMANCE CATEGORIES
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
        "0 to below 10",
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
# 8. FEATURES USED BY THE MODEL
# ==========================================

st.divider()

st.header("Features Used for Prediction")

st.write(
    """
    The prediction model uses 11 selected features,
    including previous examination grades G1 and G2.

    These features help the model identify patterns
    associated with students' final academic performance.
    """
)

features = {
    "Age": "Student age in years.",
    "Study Time": "Weekly study-time category.",
    "Previous Failures": "Number of previous class failures.",
    "School Support": "Additional educational support from school.",
    "Family Support": "Educational support provided by family.",
    "Activities": "Participation in extracurricular activities.",
    "Absences": "Number of school absences.",
    "Health": "Self-reported health rating from 1 to 5.",
    "Internet": "Internet access at home.",
    "G1": "First-period academic grade.",
    "G2": "Second-period academic grade."
}

columns = st.columns(3)

for index, (name, description) in enumerate(features.items()):

    with columns[index % 3]:

        with st.container(border=True):

            st.markdown(f"**{name}**")
            st.caption(description)


# ==========================================
# 9. MACHINE LEARNING METHODOLOGY
# ==========================================

st.divider()

st.header("Machine Learning Methodology")

st.write(
    """
    Seven classification algorithms were compared to identify
    the most suitable model for predicting student performance.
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
    Stratified cross-validation was used to compare the models.

    Macro F1 was used as the model selection metric.
    The selected model was subsequently evaluated using
    a separate test dataset.
    """
)


# ==========================================
# 10. MODEL RESULTS
# ==========================================

st.divider()

st.header("Model Training and Evaluation")

if model_info:

    st.subheader("Selected Machine Learning Model")

    st.success(
        f"Selected Algorithm: {model_info.get('best_model', 'N/A')}"
    )

    st.caption(
        "Prediction experiment: Including Previous Grades (G1 and G2)"
    )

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

    # Cross-validation comparison

    st.subheader("Cross-Validation Model Comparison")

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
            xaxis_range=[
                0,
                min(1.15, max(1.0, cv_df["Mean CV Macro F1"].max() + 0.1))
            ],
            height=450,
            margin=dict(l=20, r=60, t=50, b=30)
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"scrollZoom": False, "displayModeBar": True}
        )

    # Classification report

    st.subheader("Classification Report")

    report = model_info.get("classification_report", {})

    if report:

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

    # Confusion matrix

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
            aspect="auto",
            title="Actual vs Predicted Performance"
        )

        fig.update_layout(
            xaxis_title="Predicted Category",
            yaxis_title="Actual Category",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"scrollZoom": False, "displayModeBar": True}
        )

    # Training details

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

        The model uses historical student data and previous
        examination grades. Its predictions are estimates,
        not guarantees of future academic performance.

        The dataset is relatively small and represents a
        particular educational context. Results may differ
        for students in other schools or educational systems.
        """
    )

else:

    st.warning(
        "Model information is unavailable. "
        "Run model/train_model.py first."
    )


# ==========================================
# 11. TECHNOLOGIES USED
# ==========================================

st.divider()

st.header("Technologies Used")

technologies = {
    "Python": "Main programming language",
    "Pandas": "Data manipulation and analysis",
    "NumPy": "Numerical operations",
    "Scikit-learn": "Machine learning and model evaluation",
    "Joblib": "Model saving and loading",
    "Plotly": "Interactive data visualisations",
    "Streamlit": "Web application development"
}

for technology, purpose in technologies.items():

    st.markdown(
        f"- **{technology}:** {purpose}"
    )


# ==========================================
# 12. PROJECT LIMITATIONS
# ==========================================

st.divider()

st.header("Project Limitations")

st.markdown(
    """
    - The dataset contains a relatively small number of student records.
    - Model predictions depend on the quality of the input information.
    - Previous examination grades strongly contribute to predictions.
    - Student achievement depends on many factors not included
      in the dataset.
    - The dataset represents a specific educational environment.
    - Results should not automatically be generalised to all students.
    - Relationships between student characteristics and grades
      do not necessarily establish causation.
    """
)


# ==========================================
# 13. FINAL NOTE
# ==========================================

st.divider()

st.info(
    """
    **Project Purpose**

    This application demonstrates how machine learning,
    data analytics, and study planning can be combined
    in an educational application.

    Its purpose is to support academic exploration and
    better study organisation, not to define a student's
    intelligence or determine their academic potential.
    """
)

st.caption(
    "Student Success Predictor & Study Planner | "
    "Python • Machine Learning • Streamlit"
)

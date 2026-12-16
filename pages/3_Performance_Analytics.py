
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Performance Analytics",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"

PERFORMANCE_ORDER = [
    "Needs Improvement",
    "Average",
    "Excellent"
]

PERFORMANCE_COLORS = {
    "Needs Improvement": "#E57373",
    "Average": "#64B5F6",
    "Excellent": "#81C784"
}

STUDYTIME_LABELS = {
    1: "Less than 2 hours",
    2: "2–5 hours",
    3: "5–10 hours",
    4: "More than 10 hours"
}

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "scrollZoom": False,
    "responsive": True,
    "displaylogo": False
}


# ==========================================
# 2. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "student-mat.csv was not found in the data folder."
        )

    data = pd.read_csv(DATA_PATH, sep=";")

    required_columns = [
        "G3",
        "absences",
        "studytime",
        "failures",
        "schoolsup",
        "famsup",
        "age",
        "G1",
        "G2"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    original_feature_count = len(data.columns)

    numeric_columns = [
        "G1",
        "G2",
        "G3",
        "age",
        "absences",
        "studytime",
        "failures"
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=["G3"]
    ).copy()

    data = data[
        data["G3"].between(0, 20)
    ].copy()

    data["Performance"] = pd.cut(
        data["G3"],
        bins=[-1, 9, 14, 20],
        labels=PERFORMANCE_ORDER
    )

    return data, original_feature_count


# ==========================================
# 3. PAGE INTRODUCTION
# ==========================================

st.title("📈 Student Performance Analytics")

st.write(
    """
    Explore student academic performance through interactive
    charts and visualisations.

    Understand how study habits, attendance, previous class
    failures, educational support, and examination grades
    are associated with academic performance.
    """
)

st.divider()


# ==========================================
# 4. LOAD AND VALIDATE DATA
# ==========================================

try:

    df, feature_count = load_data()

except Exception as error:

    st.error(f"Unable to load dataset: {error}")
    st.stop()


if df.empty:

    st.error("No valid student records are available.")
    st.stop()


# ==========================================
# 5. DATASET OVERVIEW
# ==========================================

st.subheader("Dataset Overview")

st.write(
    "A summary of the student records included in this analysis."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Students",
    f"{len(df):,}"
)

col2.metric(
    "Dataset Features",
    feature_count
)

col3.metric(
    "Average Final Grade",
    f"{df['G3'].mean():.2f}/20"
)

col4.metric(
    "Average Absences",
    f"{df['absences'].mean():.1f}"
)

st.caption(
    "The original feature count excludes the additional "
    "Performance category created for this analysis."
)


# ==========================================
# 6. PERFORMANCE DISTRIBUTION
# ==========================================

st.divider()

st.subheader("1. Student Performance Distribution")

st.write(
    """
    Students are grouped into three categories based
    on their final examination grade (G3).
    """
)

st.markdown(
    """
    - **Needs Improvement:** Below 10
    - **Average:** 10 to below 15
    - **Excellent:** 15 to 20
    """
)

performance_counts = (
    df["Performance"]
    .value_counts()
    .reindex(PERFORMANCE_ORDER, fill_value=0)
    .rename_axis("Performance")
    .reset_index(name="Students")
)

performance_counts["Percentage"] = (
    performance_counts["Students"] / len(df) * 100
)

col1, col2 = st.columns(2)

with col1:

    fig = px.pie(
        performance_counts,
        names="Performance",
        values="Students",
        title="Student Performance Distribution",
        hole=0.4,
        color="Performance",
        color_discrete_map=PERFORMANCE_COLORS
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig.update_layout(
        height=400,
        autosize=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOTLY_CONFIG,
        key="performance_pie"
    )

with col2:

    fig = px.bar(
        performance_counts,
        x="Performance",
        y="Students",
        text="Students",
        title="Number of Students in Each Category",
        color="Performance",
        color_discrete_map=PERFORMANCE_COLORS
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=400,
        autosize=True,
        yaxis_title="Number of Students",
        xaxis_title="Performance Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOTLY_CONFIG,
        key="performance_bar"
    )


# ==========================================
# 7. STUDY TIME AND FINAL GRADES
# ==========================================

st.divider()

st.subheader("2. Study Time and Academic Performance")

st.write(
    """
    Explore how average final grades differ according
    to students' weekly study-time categories.
    """
)

study_data = df.copy()

study_data["Study Time"] = (
    study_data["studytime"].map(STUDYTIME_LABELS)
)

study_summary = (
    study_data.dropna(subset=["Study Time"])
    .groupby("Study Time", observed=True)
    .agg(
        Average_Grade=("G3", "mean"),
        Students=("G3", "count")
    )
    .reindex(list(STUDYTIME_LABELS.values()))
    .reset_index()
)

study_summary.columns = [
    "Study Time",
    "Average Grade",
    "Students"
]

fig = px.bar(
    study_summary,
    x="Study Time",
    y="Average Grade",
    text="Average Grade",
    hover_data=["Students"],
    title="Average Final Grade by Weekly Study Time",
    color="Study Time",
    labels={
        "Average Grade": "Average Final Grade",
        "Study Time": "Weekly Study Time"
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    height=450,
    yaxis_range=[0, 20],
    yaxis_title="Average Final Grade (out of 20)",
    xaxis_title="Weekly Study Time"
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=PLOTLY_CONFIG,
    key="study_time_bar"
)


# ==========================================
# 8. ABSENCES AND FINAL GRADES
# ==========================================

st.divider()

st.subheader("3. School Absences and Final Grades")

st.write(
    """
    Explore the relationship between school absences
    and students' final examination grades.
    """
)

absence_data = df.dropna(
    subset=["absences", "G3", "Performance"]
)

fig = px.scatter(
    absence_data,
    x="absences",
    y="G3",
    color="Performance",
    color_discrete_map=PERFORMANCE_COLORS,
    title="School Absences Compared with Final Grades",
    labels={
        "absences": "Number of School Absences",
        "G3": "Final Grade"
    },
    hover_data=[
        "age",
        "studytime",
        "failures"
    ]
)

fig.update_traces(
    marker=dict(
        size=9,
        opacity=0.75
    )
)

fig.update_layout(
    height=500,
    yaxis_range=[0, 20],
    xaxis_title="Number of School Absences",
    yaxis_title="Final Grade (out of 20)",
    legend_title="Performance"
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=PLOTLY_CONFIG,
    key="absence_scatter"
)


# ==========================================
# 9. PREVIOUS FAILURES AND PERFORMANCE
# ==========================================

st.divider()

st.subheader("4. Previous Class Failures and Performance")

st.write(
    """
    Examine how average final grades vary according
    to students' recorded previous class failures.
    """
)

failure_data = df.dropna(
    subset=["failures", "G3"]
)

failure_summary = (
    failure_data.groupby("failures")
    .agg(
        Average_Grade=("G3", "mean"),
        Students=("G3", "count")
    )
    .reset_index()
)

fig = px.bar(
    failure_summary,
    x="failures",
    y="Average_Grade",
    text="Average_Grade",
    hover_data=["Students"],
    title="Average Final Grade by Previous Class Failures",
    color="failures",
    labels={
        "failures": "Previous Class Failures",
        "Average_Grade": "Average Final Grade"
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    height=450,
    yaxis_range=[0, 20],
    xaxis_title="Recorded Previous Failures",
    yaxis_title="Average Final Grade (out of 20)",
    showlegend=False
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=PLOTLY_CONFIG,
    key="failure_bar"
)


# ==========================================
# 10. EDUCATIONAL SUPPORT
# ==========================================

st.divider()

st.subheader("5. Educational Support and Performance")

st.write(
    """
    Compare average final grades between students
    who receive educational support and those who do not.
    """
)

support_option = st.selectbox(
    "Choose an educational support factor",
    options=[
        "School Support",
        "Family Support"
    ]
)

support_column = {
    "School Support": "schoolsup",
    "Family Support": "famsup"
}[support_option]

support_data = df.dropna(
    subset=[support_column, "G3"]
).copy()

support_data[support_column] = (
    support_data[support_column]
    .astype(str)
    .str.strip()
    .str.lower()
)

support_summary = (
    support_data.groupby(support_column)
    .agg(
        Average_Grade=("G3", "mean"),
        Students=("G3", "count")
    )
    .reset_index()
)

support_summary[support_column] = (
    support_summary[support_column]
    .map({
        "yes": "Receives Support",
        "no": "Does Not Receive Support"
    })
    .fillna(support_summary[support_column])
)

fig = px.bar(
    support_summary,
    x=support_column,
    y="Average_Grade",
    text="Average_Grade",
    hover_data=["Students"],
    title=f"Average Final Grade by {support_option}",
    labels={
        support_column: support_option,
        "Average_Grade": "Average Final Grade"
    },
    color=support_column
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    height=450,
    yaxis_range=[0, 20],
    xaxis_title=support_option,
    yaxis_title="Average Final Grade (out of 20)",
    showlegend=False
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=PLOTLY_CONFIG,
    key="support_bar"
)


# ==========================================
# 11. PREVIOUS GRADES AND FINAL PERFORMANCE
# ==========================================

st.divider()

st.subheader("6. Previous Examination Grades and Final Performance")

st.write(
    """
    Since the updated prediction model uses G1 and G2,
    explore how previous examination grades relate
    to students' final grades.
    """
)

grade_option = st.selectbox(
    "Choose a previous examination grade",
    options=["G1", "G2"],
    format_func=lambda x: (
        "First Period Grade (G1)"
        if x == "G1"
        else "Second Period Grade (G2)"
    )
)

grade_data = df.dropna(
    subset=[grade_option, "G3", "Performance"]
)

fig = px.scatter(
    grade_data,
    x=grade_option,
    y="G3",
    color="Performance",
    color_discrete_map=PERFORMANCE_COLORS,
    title=f"{grade_option} Compared with Final Grade (G3)",
    labels={
        grade_option: f"{grade_option} Previous Grade",
        "G3": "Final Grade (G3)"
    },
    hover_data=["age", "studytime", "failures"]
)

fig.update_traces(
    marker=dict(
        size=9,
        opacity=0.75
    )
)

fig.update_layout(
    height=500,
    xaxis_range=[0, 20],
    yaxis_range=[0, 20],
    xaxis_title=f"{grade_option} (out of 20)",
    yaxis_title="Final Grade G3 (out of 20)"
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=PLOTLY_CONFIG,
    key="previous_grade_scatter"
)


# ==========================================
# 12. STUDENT RECORDS
# ==========================================

st.divider()

st.subheader("7. Explore Student Records")

st.write(
    """
    Explore a sample of the dataset, including the
    additional performance category.
    """
)

st.dataframe(
    df.head(20),
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 13. DOWNLOAD DATA
# ==========================================

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Student Analytics Dataset",
    data=csv_data,
    file_name="student_performance_analytics.csv",
    mime="text/csv",
    use_container_width=True
)


# ==========================================
# 14. INTERPRETATION
# ==========================================

st.divider()

st.subheader("Understanding These Results")

st.info(
    """
    **Important Interpretation**

    These charts describe patterns and relationships
    found in the historical student dataset.

    They do not prove that a particular factor directly
    causes better or worse academic performance.

    The dataset contains 395 student records from a
    specific educational context. Findings should not
    automatically be generalised to every school.

    Analytics are descriptive, while the Performance
    Predictor provides individual model-based estimates.
    """
)

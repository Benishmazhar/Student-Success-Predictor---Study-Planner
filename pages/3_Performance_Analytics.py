
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Performance Analytics",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

PERFORMANCE_ORDER = [
    "Needs Improvement",
    "Average",
    "Excellent"
]

STUDYTIME_LABELS = {
    1: "Less than 2 hours",
    2: "2–5 hours",
    3: "5–10 hours",
    4: "More than 10 hours"
}


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH, sep=";")

    required_columns = [
        "G3",
        "absences",
        "studytime",
        "failures",
        "schoolsup",
        "famsup"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    original_feature_count = len(data.columns)

    # Convert relevant columns to numeric values.
    for column in ["G3", "absences", "studytime", "failures"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Remove records without a valid final grade.
    data = data.dropna(subset=["G3"]).copy()

    # Keep grades within the expected 0–20 range.
    data = data[
        data["G3"].between(0, 20)
    ].copy()

    # Create the same performance categories as the model.
    data["Performance"] = pd.cut(
        data["G3"],
        bins=[-1, 9, 14, 20],
        labels=PERFORMANCE_ORDER
    )

    return data, original_feature_count


# --------------------------------------------------
# PAGE INTRODUCTION
# --------------------------------------------------

st.title("📈 Student Performance Analytics")

st.write(
    """
    Explore the student dataset through interactive charts.

    This page helps you understand how study habits,
    attendance, previous class failures, and educational
    support are associated with academic performance.
    """
)

st.divider()


# --------------------------------------------------
# CHECK AND LOAD DATA
# --------------------------------------------------

if not DATA_PATH.exists():

    st.error(
        "Dataset not found. Please make sure "
        "student-mat.csv is inside the data folder."
    )

    st.stop()

try:

    df, feature_count = load_data()

except Exception as error:

    st.error(f"Unable to load the dataset: {error}")

    st.stop()


if df.empty:

    st.error("The dataset contains no valid student records.")

    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Dataset Overview")

st.write(
    "A quick summary of the student records being analysed."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Students",
    f"{len(df):,}"
)

col2.metric(
    "Original Dataset Features",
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


# --------------------------------------------------
# PERFORMANCE DISTRIBUTION
# --------------------------------------------------

st.divider()

st.subheader("1. Student Performance Distribution")

st.write(
    """
    Students are divided into three categories according
    to their final grade (G3).
    """
)

st.markdown(
    """
    - **Needs Improvement:** Final grade below 10
    - **Average:** Final grade from 10 to 14
    - **Excellent:** Final grade from 15 to 20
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
        title="Percentage of Students in Each Category",
        hole=0.4,
        hover_data=["Percentage"]
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    fig = px.bar(
        performance_counts,
        x="Performance",
        y="Students",
        text="Students",
        title="Number of Students in Each Category"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Number of Students",
        xaxis_title="Performance Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.caption(
    "This distribution shows how students are spread across "
    "the three final-grade categories."
)


# --------------------------------------------------
# STUDY TIME AND FINAL GRADES
# --------------------------------------------------

st.divider()

st.subheader("2. Study Time and Academic Performance")

st.write(
    """
    Explore how average final grades differ according to
    the amount of time students spend studying each week.
    """
)

st.markdown(
    """
    **Study-time coding used in the dataset:**

    | Value | Weekly Study Time |
    |---|---|
    | 1 | Less than 2 hours |
    | 2 | 2–5 hours |
    | 3 | 5–10 hours |
    | 4 | More than 10 hours |
    """
)

study_data = df.copy()

study_data["Study Time"] = (
    study_data["studytime"].map(STUDYTIME_LABELS)
)

study_summary = (
    study_data.dropna(subset=["Study Time"])
    .groupby("Study Time", observed=False)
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
    labels={
        "Average Grade": "Average Final Grade",
        "Study Time": "Weekly Study Time"
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside"
)

fig.update_layout(
    yaxis_range=[0, 20],
    yaxis_title="Average Final Grade (out of 20)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Each bar represents the average final grade of students "
    "within that weekly study-time category. It does not show "
    "that additional study time automatically causes higher grades."
)


# --------------------------------------------------
# ABSENCES AND FINAL GRADES
# --------------------------------------------------

st.divider()

st.subheader("3. School Absences and Final Grades")

st.write(
    """
    This chart explores the relationship between the number
    of school absences and students' final grades.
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
    title="School Absences Compared with Final Grades",
    labels={
        "absences": "Number of School Absences",
        "G3": "Final Grade"
    },
    hover_data=["age", "studytime", "failures"]
)

fig.update_layout(
    yaxis_range=[0, 20],
    xaxis_title="Number of Absences",
    yaxis_title="Final Grade (out of 20)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Each point represents one student. The chart helps "
    "identify possible patterns between attendance and grades."
)


# --------------------------------------------------
# PREVIOUS FAILURES AND PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("4. Previous Class Failures and Performance")

st.write(
    """
    Explore how average final grades vary according to
    students' recorded number of previous class failures.
    """
)

st.markdown(
    """
    **Previous-failures coding:**

    - **0:** No previous class failures
    - **1:** One previous class failure
    - **2:** Two previous class failures
    - **3:** Highest recorded category in this dataset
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
    labels={
        "failures": "Previous Class Failures",
        "Average_Grade": "Average Final Grade"
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside"
)

fig.update_layout(
    yaxis_range=[0, 20],
    xaxis_title="Recorded Previous Failures",
    yaxis_title="Average Final Grade (out of 20)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "The chart compares average grades across the recorded "
    "failure categories. Category 3 is kept as the dataset's "
    "highest recorded category rather than assuming an exact count."
)


# --------------------------------------------------
# EDUCATIONAL SUPPORT
# --------------------------------------------------

st.divider()

st.subheader("5. Educational Support and Performance")

st.write(
    """
    Compare the average final grades of students who receive
    educational support with those who do not.
    """
)

support_option = st.selectbox(
    "Choose an educational support factor",
    options=[
        "School Support",
        "Family Support"
    ],
    help=(
        "Choose whether you want to explore extra educational "
        "support provided by the school or family."
    )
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
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside"
)

fig.update_layout(
    yaxis_range=[0, 20],
    xaxis_title=support_option,
    yaxis_title="Average Final Grade (out of 20)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Receiving additional support does not necessarily mean "
    "a student will have a higher or lower grade. Other factors "
    "may also influence academic performance."
)


# --------------------------------------------------
# DATA PREVIEW
# --------------------------------------------------

st.divider()

st.subheader("6. Explore Student Records")

st.write(
    """
    View the student records included in the analysis.
    The Performance column shows each student's final-grade category.
    """
)

st.dataframe(
    df.head(20),
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# DOWNLOAD DATA
# --------------------------------------------------

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Dataset with Performance Categories",
    data=csv_data,
    file_name="student_performance_analytics.csv",
    mime="text/csv",
    use_container_width=True
)


# --------------------------------------------------
# INTERPRETATION NOTE
# --------------------------------------------------

st.divider()

st.subheader("Understanding These Results")

st.info(
    """
    **Important interpretation note**

    These charts describe patterns and relationships found
    in the dataset. They do not prove that one factor causes
    a particular academic outcome.

    This dataset contains 395 student records from a specific
    educational context. Its findings should not automatically
    be generalised to every school or student population.

    The results are descriptive statistics, not predictions
    of an individual student's future performance.
    """
)

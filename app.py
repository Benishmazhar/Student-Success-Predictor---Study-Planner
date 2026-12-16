
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Success Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 700;
        color: #2463A6;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #777777;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🎓 Student Success")

    st.caption("Predictor & Study Planner")

    st.divider()

    st.caption(
        "Use the navigation menu above to explore "
        "the different sections of the application."
    )

    st.divider()

    st.caption("Developed using Python and Streamlit.")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Student Success Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand student performance. Build better study habits. '
    'Plan for academic improvement.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# INTRODUCTION
# --------------------------------------------------

st.markdown("### Welcome!")

st.write(
    """
    This project is designed to explore the factors that may be
    associated with student academic performance.

    It combines a machine learning prediction tool with a practical
    study planner and data visualisations to help users understand
    student performance and organise their learning.
    """
)


# --------------------------------------------------
# MAIN PROJECT FEATURES
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Explore the Project</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    with st.container(border=True):

        st.subheader("📊 Performance Predictor")

        st.write(
            """
            Enter information about study habits, attendance,
            and student circumstances to receive a predicted
            performance category.
            """
        )

        st.page_link(
            "pages/1_Performance_Predictor.py",
            label="Open Performance Predictor",
            icon="➡️"
        )

    with st.container(border=True):

        st.subheader("📈 Performance Analytics")

        st.write(
            """
            Explore the student dataset through charts and
            visualisations. Understand patterns and relationships
            between different student factors.
            """
        )

        st.page_link(
            "pages/3_Performance_Analytics.py",
            label="Explore Analytics",
            icon="➡️"
        )


with col2:

    with st.container(border=True):

        st.subheader("📅 Study Planner")

        st.write(
            """
            Create a personalised weekly study timetable.
            Organise subjects, allocate study hours, and
            structure your learning routine.
            """
        )

        st.page_link(
            "pages/2_Study_Planner.py",
            label="Open Study Planner",
            icon="➡️"
        )

    with st.container(border=True):

        st.subheader("ℹ️ About the Project")

        st.write(
            """
            Learn about the dataset, machine learning approach,
            project objectives, and limitations of the prediction
            system.
            """
        )

        st.page_link(
            "pages/4_About_Project.py",
            label="Learn More",
            icon="➡️"
        )


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.divider()

st.markdown("### How It Works")

step1, step2, step3 = st.columns(3)

with step1:

    st.markdown("#### 1. Enter Information")

    st.write(
        "Provide details about student habits, attendance, "
        "and available support."
    )

with step2:

    st.markdown("#### 2. Explore Predictions")

    st.write(
        "The trained machine learning model estimates "
        "a student's performance category."
    )

with step3:

    st.markdown("#### 3. Plan and Improve")

    st.write(
        "Use the study planner and analytics to organise "
        "learning and explore performance patterns."
    )


# --------------------------------------------------
# IMPORTANT NOTE
# --------------------------------------------------

st.divider()

st.info(
    """
    **Important:** Predictions are estimates based on patterns
    in the dataset. They are not guaranteed outcomes or a
    definitive judgement of a student's ability. Student
    performance can be influenced by many factors.
    """
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "Student Success Predictor & Study Planner | "
    "Python • Machine Learning • Streamlit"
)

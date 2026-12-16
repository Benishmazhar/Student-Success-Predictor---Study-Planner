
import pandas as pd
import streamlit as st
from datetime import datetime
import re


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Study Planner",
    page_icon="📅",
    layout="wide"
)


# --------------------------------------------------
# PAGE INTRODUCTION
# --------------------------------------------------

st.title("📅 Personalised Study Planner")

st.write(
    """
    Create a weekly study timetable based on your subjects,
    available days, study hours, and academic priorities.

    The planner distributes study sessions across your selected
    days and gives additional attention to your priority subject.
    """
)

st.divider()


# --------------------------------------------------
# ENTER SUBJECTS
# --------------------------------------------------

st.subheader("1. Enter Your Subjects")

subjects_input = st.text_area(
    "Your Subjects",
    placeholder="Enter one subject per line, for example:\nEnglish\nMath\nScience\nSST",
    help="Enter each subject on a new line or separate subjects with commas."
)

# Split subjects using commas OR new lines
raw_subjects = re.split(r"[\n,]+", subjects_input)

# Remove extra spaces, empty entries, and duplicates
subjects = list(dict.fromkeys(
    subject.strip()
    for subject in raw_subjects
    if subject.strip()
))


# --------------------------------------------------
# PRIORITY SUBJECT
# --------------------------------------------------

st.subheader("2. Choose Your Priority Subject")

if subjects:

    priority_options = ["None"] + subjects

    priority_subject = st.selectbox(
        "Which subject needs extra attention?",
        options=priority_options,
        help="Select a subject to give it additional study sessions."
    )

else:

    priority_subject = "None"

    st.caption(
        "Enter your subjects above to select a priority subject."
    )


# --------------------------------------------------
# STUDY SCHEDULE SETTINGS
# --------------------------------------------------

st.subheader("3. Set Your Study Schedule")

col1, col2 = st.columns(2)

with col1:

    study_days = st.multiselect(
        "Select Your Available Study Days",
        options=[
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ],
        default=[
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday"
        ]
    )

    daily_hours = st.slider(
        "Available Study Hours Per Day",
        min_value=1,
        max_value=8,
        value=3,
        help="Maximum number of hours you can study each selected day."
    )

    session_minutes = st.select_slider(
        "Length of Each Study Session",
        options=[30, 60],
        value=60,
        format_func=lambda value: (
            "30 minutes" if value == 30 else "1 hour"
        )
    )

with col2:

    study_start = st.time_input(
        "Preferred Study Start Time",
        value=datetime.strptime("16:00", "%H:%M").time()
    )


# --------------------------------------------------
# GENERATE PLAN
# --------------------------------------------------

generate_plan = st.button(
    "Generate My Study Plan",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# CREATE WEEKLY TIMETABLE
# --------------------------------------------------

if generate_plan:

    if not subjects:

        st.error("Please enter at least one valid subject.")

    elif not study_days:

        st.error("Please select at least one study day.")

    else:

        # ------------------------------------------
        # SUBJECT DISTRIBUTION
        # ------------------------------------------

        if priority_subject != "None":

            subject_pool = [priority_subject] * 2

            subject_pool.extend(
                subject for subject in subjects
                if subject != priority_subject
            )

        else:

            subject_pool = subjects.copy()

        # ------------------------------------------
        # CREATE SESSIONS
        # ------------------------------------------

        sessions = []

        subject_index = 0

        start_minutes = (
            study_start.hour * 60
            + study_start.minute
        )

        number_of_sessions = int(
            daily_hours * 60 / session_minutes
        )

        for day in study_days:

            current_minutes = start_minutes

            for _ in range(number_of_sessions):

                end_minutes = current_minutes + session_minutes

                if end_minutes > 24 * 60:
                    break

                subject = subject_pool[
                    subject_index % len(subject_pool)
                ]

                start_hour = current_minutes // 60
                start_minute = current_minutes % 60

                end_hour = end_minutes // 60
                end_minute = end_minutes % 60

                sessions.append({

                    "Day": day,

                    "Start Time": (
                        f"{start_hour:02d}:{start_minute:02d}"
                    ),

                    "End Time": (
                        f"{end_hour:02d}:{end_minute:02d}"
                    ),

                    "Subject": subject,

                    "Duration (Minutes)": session_minutes

                })

                current_minutes = end_minutes
                subject_index += 1

        if not sessions:

            st.error(
                "No study sessions could be generated. "
                "Please check your available hours and start time."
            )

        else:

            timetable = pd.DataFrame(sessions)

            st.session_state["study_timetable"] = timetable
            st.session_state["study_subjects"] = subjects
            st.session_state["study_days"] = study_days
            st.session_state["study_priority"] = priority_subject


# --------------------------------------------------
# DISPLAY WEEKLY TIMETABLE
# --------------------------------------------------

if "study_timetable" in st.session_state:

    timetable = st.session_state["study_timetable"]

    st.divider()

    st.subheader("Your Weekly Study Timetable")

    total_hours = (
        timetable["Duration (Minutes)"].sum() / 60
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Number of Subjects",
        len(st.session_state["study_subjects"])
    )

    col2.metric(
        "Study Days",
        len(st.session_state["study_days"])
    )

    col3.metric(
        "Weekly Study Hours",
        f"{total_hours:g}"
    )

    st.markdown("### Weekly Schedule")

    st.write(
        "Each row represents one planned study session."
    )

    st.dataframe(
        timetable,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # SUBJECT-WISE STUDY HOURS
    # ----------------------------------------------

    st.markdown("### Study Time Distribution")

    subject_hours = (
        timetable.groupby("Subject")["Duration (Minutes)"]
        .sum()
        .reset_index()
    )

    subject_hours["Hours"] = (
        subject_hours["Duration (Minutes)"] / 60
    )

    st.bar_chart(
        subject_hours,
        x="Subject",
        y="Hours",
        use_container_width=True
    )

    # ----------------------------------------------
    # PRIORITY SUBJECT
    # ----------------------------------------------

    priority = st.session_state["study_priority"]

    if priority != "None":

        st.info(
            f"**Priority subject:** {priority}. "
            "It receives additional sessions in your timetable."
        )

    # ----------------------------------------------
    # DOWNLOAD TIMETABLE
    # ----------------------------------------------

    csv_data = timetable.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Weekly Study Plan",
        data=csv_data,
        file_name="weekly_study_plan.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True
    )

    st.success(
        "Your weekly study plan has been generated successfully!"
    )

    st.caption(
        "You can change your subjects or schedule settings and generate a new plan at any time."
    )


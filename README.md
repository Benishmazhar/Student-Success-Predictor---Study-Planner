Student Success Predictor & Study Planner

An interactive web application that combines machine learning, academic performance analytics, and personalised study planning to help explore student academic performance and encourage better study habits.

Project Overview

The Student Success Predictor & Study Planner is a Python-based educational application developed using Streamlit.

The project explores how student characteristics, study habits, attendance, family circumstances, and educational support relate to academic performance.

It provides three main tools:

Performance Predictor: Uses a trained machine learning classification model to estimate a student's academic performance category.
Study Planner: Helps students organise their subjects and create a structured weekly study timetable.
Performance Analytics: Provides interactive charts and visualisations to explore patterns in the student dataset.
Main Features
1. Student Performance Predictor
Accepts student information through an interactive form.
Uses nine selected features, including age, study time, previous failures, absences, health, and educational support.
Predicts one of three academic performance categories:
Needs Improvement
Average
Excellent
Displays estimated prediction probabilities when supported by the model.
2. Personalised Study Planner
Helps students organise their subjects.
Allows students to plan available study days and hours.
Generates a structured weekly study timetable.
Encourages consistent study habits and better time management.
3. Performance Analytics
Explores student academic performance using interactive visualisations.
Examines study time and final grades.
Analyses school absences and academic performance.
Compares performance across previous failure categories.
Explores educational support and other student characteristics.
4. About the Project
Explains the dataset and project objectives.
Describes the machine learning methodology.
Presents model evaluation results and project limitations.
Dataset

This project uses the UCI Student Performance Dataset, specifically the Mathematics student dataset (student-mat.csv).

The dataset contains 395 student records and 33 original variables.

It includes information about:

Student demographics
Family background
Parental education and occupations
Study habits
School and family support
Attendance
Previous academic grades
Final Mathematics grades

The final grade (G3) is used to create the performance categories.

Performance Categories
Category	Final Grade
Needs Improvement	Below 10
Average	10 to below 15
Excellent	15 to 20
Machine Learning Methodology

Several classification algorithms are compared during model training:

Logistic Regression
Random Forest
Extra Trees
Decision Tree
K-Nearest Neighbors
Support Vector Machine
Gradient Boosting

The project uses:

Data preprocessing and missing-value handling.
One-hot encoding for categorical variables.
Feature scaling for numerical variables.
Stratified train-test splitting.
Stratified cross-validation.
Macro F1-score and accuracy for model comparison.

The model with the best cross-validation Macro F1-score is selected and evaluated using a separate test dataset.

Previous grades G1 and G2 are excluded from the prediction model because their availability at prediction time is not assumed.

They can still be explored in descriptive academic analytics.

Technologies Used
Technology	Purpose
Python	Main programming language
Streamlit	Interactive web application
Pandas	Data processing
NumPy	Numerical operations
Scikit-learn	Machine learning
Joblib	Model saving and loading
Plotly	Interactive visualisations
Project Structure
text
Student Success Predictor/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── student-mat.csv
│
├── model/
│   ├── train_model.py
│   ├── best_model.pkl
│   └── model_info.json
│
└── pages/
    ├── 1_Performance_Predictor.py
    ├── 2_Study_Planner.py
    ├── 3_Performance_Analytics.py
    └── 4_About_Project.py

Installation and Setup
1. Clone the repository
bash
git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project directory
bash
cd "Student Success Predictor"

3. Create a virtual environment
bash
python -m venv venv

4. Activate the virtual environment

Windows PowerShell:

powershell
.\venv\Scripts\Activate.ps1

5. Install dependencies
bash
pip install -r requirements.txt

6. Run the application
bash
streamlit run app.py


The application will open in your web browser.

Model Training

To train the machine learning models again, run:

bash
python model/train_model.py


The training process saves:

best_model.pkl — the selected trained model.
model_info.json — model evaluation metrics and training information.
Model Evaluation

The selected model is evaluated using:

Accuracy
Macro Precision
Macro Recall
Macro F1-score
Classification Report
Confusion Matrix

Actual evaluation results are available in model/model_info.json after training.

Project Limitations
The dataset contains a relatively small number of student records.
The dataset represents a specific educational context.
Predictions are estimates and may not generalise to every student population.
Some factors influencing academic performance are not included in the prediction model.
The model's performance is limited and should be interpreted carefully.
Relationships identified through analytics do not necessarily establish cause and effect.
Important Disclaimer

This project is developed for educational and demonstration purposes.

Predictions should not be considered definitive judgements of a student's intelligence, academic ability, or future success.

The application is intended to demonstrate the practical use of machine learning, data analytics, and study planning in education.

Author

Developed as an educational project using Python, Machine Learning, and Streamlit.
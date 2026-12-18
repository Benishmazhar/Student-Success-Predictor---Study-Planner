Student Success Predictor & Study Planner

An interactive educational web application that combines machine learning, academic performance analytics, and personalised study planning to explore student academic performance and encourage better study habits.

Project Overview

The Student Success Predictor & Study Planner is a Python-based educational application developed using Streamlit.

The project explores how student characteristics, study habits, attendance, educational support, and previous academic grades relate to student academic performance.

It combines three main tools:

Performance Predictor: Uses a trained machine learning classification model to estimate a student's final academic performance category.
Study Planner: Helps students organise their subjects and generate a personalised weekly study timetable.
Performance Analytics: Provides interactive visualisations to explore patterns and relationships in the student dataset.

An additional About Project section explains the dataset, machine learning methodology, model evaluation, and project limitations.

Main Features
1. Student Performance Predictor
Accepts student information through an interactive form.
Uses 11 selected features to estimate academic performance.
Includes student characteristics, study habits, educational support, and previous examination grades.
Predicts one of three academic performance categories:
Needs Improvement
Average
Excellent
Displays estimated prediction probabilities when supported by the trained model.
Provides suggested next steps based on the predicted performance category.

Features used by the prediction model:

Feature	Description
age	Student age
studytime	Weekly study-time category
failures	Previous class failures
schoolsup	Additional school support
famsup	Family educational support
activities	Extracurricular activities
absences	Number of school absences
health	Student health rating
internet	Internet access at home
G1	First-period examination grade
G2	Second-period examination grade

Important: G1 and G2 are included in the prediction model. They represent previous examination grades and are used alongside the other nine features to estimate the student's final performance category based on G3.

2. Personalised Study Planner
Allows students to enter their subjects.
Supports subject selection for additional attention.
Allows users to select available study days.
Provides adjustable daily study hours.
Supports 30-minute and 60-minute study sessions.
Allows users to choose their preferred study start time.
Automatically generates a weekly study timetable.
Displays subject-wise study-time distribution.
Provides an option to download the timetable as a CSV file.
3. Performance Analytics

Provides interactive charts and visualisations to explore student academic performance.

The analytics section includes:

Student performance category distribution.
Average final grades by weekly study time.
School absences compared with final grades.
Previous class failures and academic performance.
Educational support and average final grades.
Previous examination grades (G1 and G2) compared with final grades.
Sample student records.
Downloadable student analytics dataset.
4. About the Project
Explains project objectives and application features.
Provides dataset information.
Describes the 11 prediction features.
Explains the machine learning methodology.
Displays the selected machine learning algorithm.
Presents model evaluation metrics.
Shows cross-validation comparison results.
Displays the classification report and confusion matrix.
Explains project limitations.
Dataset

This project uses the UCI Student Performance Dataset, specifically the Mathematics dataset (student-mat.csv).

The dataset contains:

395 student records.
33 original variables.

It includes information about:

Student demographics.
Family background.
Parental education and occupations.
Study habits.
School and family educational support.
School attendance.
Previous academic grades.
Final Mathematics grades.

The final examination grade (G3) is used to create three academic performance categories.

Performance Categories

Students are classified into three categories according to their final examination grade.

Performance Category	Final Grade
Needs Improvement	Below 10
Average	10 to below 15
Excellent	15 to 20

These categories are used as the target variable for the machine learning classification model.

Machine Learning Methodology

Seven classification algorithms are compared during model training:

Logistic Regression
Random Forest
Extra Trees
Decision Tree
K-Nearest Neighbors
Support Vector Machine
Gradient Boosting
Data Preprocessing

The project uses the following preprocessing techniques:

Median imputation for missing numerical values.
Most-frequent imputation for missing categorical values.
Standard scaling for numerical features.
One-hot encoding for categorical features.
Scikit-learn preprocessing pipelines.
Model Training and Selection

The dataset is divided into training and testing sets using stratified sampling.

Training records: 316
Testing records: 79
Test size: 20%
Cross-validation: 5-fold Stratified Cross-Validation
Random state: 42

The seven classification algorithms are compared using:

Mean cross-validation accuracy.
Mean cross-validation Macro F1-score.
Cross-validation Macro F1 standard deviation.

The model with the highest mean cross-validation Macro F1-score is selected.

The selected model is subsequently trained on the training dataset and evaluated using the separate test dataset.

Selected Model

Gradient Boosting Classifier

Gradient Boosting achieved the highest mean cross-validation Macro F1-score among the seven evaluated algorithms.

Model Evaluation Results

The selected Gradient Boosting model was evaluated using the separate test dataset containing 79 student records.

Final Test Metrics
Evaluation Metric	Result
Accuracy	83.54%
Macro Precision	87.32%
Macro Recall	81.60%
Macro F1-score	83.73%
Cross-Validation Model Comparison

The following table presents the mean cross-validation results for all seven algorithms.

Algorithm	Mean CV Accuracy	Mean CV Macro F1
Gradient Boosting	90.18%	90.66%
Random Forest	88.93%	89.26%
Decision Tree	85.44%	86.37%
Extra Trees	84.49%	84.72%
Logistic Regression	83.23%	83.83%
Support Vector Machine	82.59%	82.88%
K-Nearest Neighbors	75.64%	75.52%

Gradient Boosting was selected because it achieved the highest mean cross-validation Macro F1-score.

Classification Report

The selected model achieved the following class-specific results on the test dataset.

Performance Category	Precision	Recall	F1-score
Needs Improvement	81.48%	84.62%	83.02%
Average	80.49%	86.84%	83.54%
Excellent	100.00%	73.33%	84.62%
Confusion Matrix

The confusion matrix compares actual student performance categories with the model's predictions.

Actual / Predicted	Needs Improvement	Average	Excellent
Needs Improvement	22	4	0
Average	5	33	0
Excellent	0	4	11

The results show that the model correctly classified most students in all three performance categories, although some students were assigned to a neighbouring performance category.

Technologies Used
Technology	Purpose
Python	Main programming language
Streamlit	Interactive web application
Pandas	Data manipulation and analysis
NumPy	Numerical operations
Scikit-learn	Machine learning and preprocessing
Joblib	Saving and loading the trained model
Plotly	Interactive data visualisations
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
1. Clone the Repository
bash
git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the Project Directory
bash
cd "Student Success Predictor"

3. Create a Virtual Environment
bash
python -m venv venv

4. Activate the Virtual Environment

Windows PowerShell:

powershell
.\venv\Scripts\Activate.ps1

5. Install Dependencies
bash
pip install -r requirements.txt

6. Run the Application
bash
streamlit run app.py


The application will open in your default web browser.

Model Training

To train and compare the machine learning algorithms again, run:

bash
python model/train_model.py


The training process saves two files inside the model/ directory:

best_model.pkl — Contains the selected and trained machine learning pipeline.
model_info.json — Contains model information, selected features, cross-validation results, test evaluation metrics, classification report, and confusion matrix.

The application loads the saved trained model to make predictions.

Note: The dataset must be available at data/student-mat.csv before training.

Project Limitations
The dataset contains a relatively small number of student records.
The dataset represents a specific educational context.
The model uses previous examination grades G1 and G2, which contribute to predicting final performance.
Predictions depend partly on the availability and accuracy of previous examination grades.
Some factors influencing academic performance are not included in the prediction model.
Model performance may differ when applied to other student populations or educational environments.
The test dataset contains only 79 records, so evaluation results should be interpreted cautiously.
Relationships identified through descriptive analytics do not necessarily establish cause and effect.
Important Disclaimer

This project is developed for educational and demonstration purposes.

The predicted performance categories are estimates based on patterns learned from historical student data. They are not guaranteed academic outcomes or definitive judgements of a student's intelligence, ability, or future success.

The application is intended to demonstrate how machine learning, data analytics, and study planning can be combined in an educational application.

Predictions should support educational exploration and planning rather than replace teachers' assessments or professional academic guidance.

Author

Developed as an educational project using Python, Machine Learning, Data Analytics, and Streamlit.
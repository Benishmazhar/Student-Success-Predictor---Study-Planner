
from pathlib import Path
import json
import warnings

import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_model.pkl"
INFO_PATH = MODEL_DIR / "model_info.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# 11 FEATURES INCLUDING PREVIOUS GRADES

FEATURES = [
    "age",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "activities",
    "absences",
    "health",
    "internet",
    "G1",
    "G2"
]

CLASS_LABELS = [
    "Needs Improvement",
    "Average",
    "Excellent"
]


# ==========================================
# 2. PERFORMANCE CATEGORIES
# ==========================================

def categorize_performance(grade):

    if grade < 10:
        return "Needs Improvement"

    elif grade < 15:
        return "Average"

    return "Excellent"


# ==========================================
# 3. PREPROCESSING
# ==========================================

def build_pipeline(X, classifier):

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


# ==========================================
# 4. LOAD DATASET
# ==========================================

print("\nSTUDENT SUCCESS PREDICTOR")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, sep=";")

print("Dataset loaded:", df.shape)

required_columns = FEATURES + ["G3"]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Convert grades into numeric values

for column in ["G1", "G2", "G3"]:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove records without a valid final grade

df = df.dropna(subset=["G3"]).copy()

# Create performance categories

df["performance"] = df["G3"].apply(
    categorize_performance
)

X = df[FEATURES].copy()
y = df["performance"]

print("\nPerformance distribution:")
print(y.value_counts())

print("\nPrediction features:", len(FEATURES))
print("Previous grades G1 and G2: INCLUDED")


# ==========================================
# 5. TRAIN/TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    ),

    "Support Vector Machine": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_STATE
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=RANDOM_STATE
    )
}


# ==========================================
# 7. CROSS-VALIDATION
# ==========================================

minimum_class_count = y_train.value_counts().min()

cv_splits = min(5, int(minimum_class_count))

cv = StratifiedKFold(
    n_splits=cv_splits,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []
pipelines = {}

print("\nMODEL COMPARISON")
print("=" * 60)

for model_name, classifier in models.items():

    print(f"\nTraining: {model_name}")

    pipeline = build_pipeline(X_train, classifier)

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1_macro": "f1_macro"
        },
        n_jobs=1
    )

    mean_accuracy = float(
        scores["test_accuracy"].mean()
    )

    mean_f1 = float(
        scores["test_f1_macro"].mean()
    )

    std_f1 = float(
        scores["test_f1_macro"].std()
    )

    results.append({
        "Model": model_name,
        "Mean CV Accuracy": mean_accuracy,
        "Mean CV Macro F1": mean_f1,
        "CV F1 Standard Deviation": std_f1
    })

    pipelines[model_name] = pipeline

    print(f"Accuracy: {mean_accuracy:.4f}")
    print(f"Macro F1: {mean_f1:.4f}")


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean CV Macro F1",
    ascending=False
).reset_index(drop=True)

print("\nCOMPLETE MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]

best_model = pipelines[best_model_name]

print("\nSelected model:", best_model_name)


# ==========================================
# 9. TRAIN FINAL MODEL
# ==========================================

best_model.fit(
    X_train,
    y_train
)

print("\nBest model trained successfully!")


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\nFINAL TEST RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {f1:.4f}")


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    predictions,
    labels=CLASS_LABELS,
    output_dict=True,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    labels=CLASS_LABELS,
    zero_division=0
))


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=CLASS_LABELS
)

print("\nCONFUSION MATRIX")
print(matrix)


# ==========================================
# 13. SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\nModel saved:", MODEL_PATH)


# ==========================================
# 14. SAVE MODEL INFORMATION
# ==========================================

model_info = {

    "best_model": best_model_name,

    "best_experiment": "With Previous Grades",

    "features": FEATURES,

    "class_labels": CLASS_LABELS,

    "target_definition": {
        "Needs Improvement": "G3 below 10",
        "Average": "G3 from 10 to below 15",
        "Excellent": "G3 of 15 or higher"
    },

    "training_records": int(len(X_train)),

    "testing_records": int(len(X_test)),

    "cross_validation_folds": int(cv_splits),

    "cross_validation_comparison":
        results_df.to_dict(orient="records"),

    "test_metrics": {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1)
    },

    "classification_report": report,

    "confusion_matrix": matrix.tolist(),

    "evaluation_note": (
        "The model includes eleven features: nine student "
        "characteristics and study-related features, together "
        "with first-period (G1) and second-period (G2) grades. "
        "It predicts the final performance category based on G3. "
        "Results should be interpreted cautiously."
    )
}

with open(INFO_PATH, "w", encoding="utf-8") as file:

    json.dump(
        model_info,
        file,
        indent=4
    )

print("\nModel information saved:", INFO_PATH)

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

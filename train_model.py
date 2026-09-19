# ============================================================
# CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR
# MACHINE LEARNING MODEL TRAINING AND EVALUATION
# ============================================================

import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

warnings.filterwarnings("ignore")


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DATA_PATH = "data/diabetes_prediction_dataset.csv"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs/models"

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_diabetes_model.joblib"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 75)

print(
    "CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR"
)

print(
    "MACHINE LEARNING MODEL TRAINING"
)

print("=" * 75)


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset...")

if not os.path.exists(DATA_PATH):

    print("\nERROR: Dataset not found!")

    print(
        "Expected location:",
        DATA_PATH
    )

    raise SystemExit


df = pd.read_csv(DATA_PATH)

print(
    "Dataset loaded successfully!"
)

print(
    "Rows:",
    df.shape[0]
)

print(
    "Columns:",
    df.shape[1]
)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

print("\nRemoving duplicate rows...")

before_duplicates = len(df)

df = df.drop_duplicates().reset_index(drop=True)

after_duplicates = len(df)

duplicates_removed = (
    before_duplicates - after_duplicates
)

print(
    "Duplicates removed:",
    duplicates_removed
)

print(
    "Remaining rows:",
    len(df)
)


# ============================================================
# TARGET
# ============================================================

TARGET = "diabetes"

if TARGET not in df.columns:

    print(
        "\nERROR: Target column not found!"
    )

    raise SystemExit


# ============================================================
# FEATURES AND TARGET
# ============================================================

X = df.drop(
    columns=[TARGET]
)

y = df[TARGET]


print("\nTarget distribution:")

print(
    y.value_counts()
)


# ============================================================
# IDENTIFY COLUMN TYPES
# ============================================================

categorical_features = [
    "gender",
    "smoking_history"
]

numerical_features = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]


# ============================================================
# PREPROCESSING
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]
)


categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[

        (
            "numeric",
            numeric_transformer,
            numerical_features
        ),

        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

print("\nCreating train-test split...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=3,
            random_state=42
        )
}


# ============================================================
# TRAINING
# ============================================================

results = []

trained_models = {}

predictions = {}

probabilities = {}


print("\n" + "=" * 75)

print(
    "MODEL TRAINING"
)

print("=" * 75)


for model_name, classifier in models.items():

    print(
        f"\nTraining {model_name}..."
    )

    pipeline = Pipeline(
        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "classifier",
                classifier
            )
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    y_pred = pipeline.predict(
        X_test
    )

    y_probability = pipeline.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    average_precision = average_precision_score(
        y_test,
        y_probability
    )

    results.append({

        "Model": model_name,

        "Accuracy": round(
            accuracy,
            4
        ),

        "Precision": round(
            precision,
            4
        ),

        "Recall": round(
            recall,
            4
        ),

        "F1_Score": round(
            f1,
            4
        ),

        "ROC_AUC": round(
            roc_auc,
            4
        ),

        "Average_Precision": round(
            average_precision,
            4
        )
    })

    trained_models[
        model_name
    ] = pipeline

    predictions[
        model_name
    ] = y_pred

    probabilities[
        model_name
    ] = y_probability

    print(
        "Accuracy:",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall:",
        round(recall, 4)
    )

    print(
        "F1 Score:",
        round(f1, 4)
    )

    print(
        "ROC AUC:",
        round(roc_auc, 4)
    )


# ============================================================
# MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
).reset_index(
    drop=True
)


print("\n" + "=" * 75)

print(
    "MODEL COMPARISON"
)

print("=" * 75)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE MODEL COMPARISON
# ============================================================

results_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "model_comparison.csv"
    ),

    index=False
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_model_name = results_df.iloc[
    0
]["Model"]


best_model = trained_models[
    best_model_name
]


best_prediction = predictions[
    best_model_name
]


best_probability = probabilities[
    best_model_name
]


print("\nBest Model:")

print(
    best_model_name
)


# ============================================================
# SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    BEST_MODEL_PATH
)


print(
    "\nBest model saved at:"
)

print(
    os.path.abspath(
        BEST_MODEL_PATH
    )
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 75)

print(
    "CLASSIFICATION REPORT"
)

print("=" * 75)


report = classification_report(

    y_test,

    best_prediction,

    output_dict=True,

    zero_division=0
)


report_df = pd.DataFrame(
    report
).transpose()


print(
    report_df.to_string()
)


report_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "classification_report.csv"
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    best_prediction
)


print("\nConfusion Matrix:")

print(cm)


fig, ax = plt.subplots(
    figsize=(7, 6)
)

image = ax.imshow(
    cm
)

ax.set_title(
    "Confusion Matrix - " +
    best_model_name
)

ax.set_xlabel(
    "Predicted Class"
)

ax.set_ylabel(
    "Actual Class"
)

ax.set_xticks(
    [0, 1]
)

ax.set_yticks(
    [0, 1]
)

ax.set_xticklabels(
    ["No Diabetes", "Diabetes"]
)

ax.set_yticklabels(
    ["No Diabetes", "Diabetes"]
)


for i in range(2):

    for j in range(2):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=14
        )


fig.colorbar(
    image,
    ax=ax
)

plt.tight_layout()

plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    ),

    dpi=300
)

plt.close()


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(

    y_test,

    best_probability
)


roc_auc = roc_auc_score(

    y_test,

    best_probability
)


fig, ax = plt.subplots(
    figsize=(8, 6)
)


ax.plot(

    fpr,

    tpr,

    label=f"AUC = {roc_auc:.4f}"
)


ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--"
)


ax.set_title(
    "ROC Curve - " +
    best_model_name
)

ax.set_xlabel(
    "False Positive Rate"
)

ax.set_ylabel(
    "True Positive Rate"
)

ax.legend()

plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "roc_curve.png"
    ),

    dpi=300
)

plt.close()


# ============================================================
# PRECISION RECALL CURVE
# ============================================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test,
        best_probability
    )
)


average_precision = (
    average_precision_score(
        y_test,
        best_probability
    )
)


fig, ax = plt.subplots(
    figsize=(8, 6)
)


ax.plot(

    recall_values,

    precision_values,

    label=f"AP = {average_precision:.4f}"
)


ax.set_title(
    "Precision-Recall Curve - " +
    best_model_name
)

ax.set_xlabel(
    "Recall"
)

ax.set_ylabel(
    "Precision"
)

ax.legend()

plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "precision_recall_curve.png"
    ),

    dpi=300
)

plt.close()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 75)

print(
    "FEATURE IMPORTANCE"
)

print("=" * 75)


try:

    classifier = best_model.named_steps[
        "classifier"
    ]

    fitted_preprocessor = (
        best_model.named_steps[
            "preprocessor"
        ]
    )

    feature_names = (
        fitted_preprocessor
        .get_feature_names_out()
    )


    if hasattr(
        classifier,
        "feature_importances_"
    ):

        importance_values = (
            classifier.feature_importances_
        )

    elif hasattr(
        classifier,
        "coef_"
    ):

        importance_values = np.abs(
            classifier.coef_[0]
        )

    else:

        importance_values = None


    if importance_values is not None:

        feature_importance_df = pd.DataFrame({

            "Feature":
                feature_names,

            "Importance":
                importance_values

        })


        feature_importance_df = (
            feature_importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
            .reset_index(
                drop=True
            )
        )


        print(
            feature_importance_df.to_string(
                index=False
            )
        )


        feature_importance_df.to_csv(

            os.path.join(
                OUTPUT_DIR,
                "feature_importance.csv"
            ),

            index=False
        )


        top_features = (
            feature_importance_df
            .head(10)
            .sort_values(
                by="Importance"
            )
        )


        fig, ax = plt.subplots(
            figsize=(10, 7)
        )


        ax.barh(

            top_features[
                "Feature"
            ],

            top_features[
                "Importance"
            ]
        )


        ax.set_title(
            "Top 10 Feature Importance - "
            + best_model_name
        )

        ax.set_xlabel(
            "Importance"
        )

        ax.set_ylabel(
            "Feature"
        )

        plt.tight_layout()


        plt.savefig(

            os.path.join(
                OUTPUT_DIR,
                "feature_importance.png"
            ),

            dpi=300
        )

        plt.close()


except Exception as error:

    print(
        "Feature importance could not be generated:"
    )

    print(error)


# ============================================================
# MODEL METRICS SUMMARY
# ============================================================

metrics_summary = pd.DataFrame({

    "Metric": [

        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "Average Precision"

    ],

    "Score": [

        accuracy_score(
            y_test,
            best_prediction
        ),

        precision_score(
            y_test,
            best_prediction,
            zero_division=0
        ),

        recall_score(
            y_test,
            best_prediction,
            zero_division=0
        ),

        f1_score(
            y_test,
            best_prediction,
            zero_division=0
        ),

        roc_auc_score(
            y_test,
            best_probability
        ),

        average_precision_score(
            y_test,
            best_probability
        )
    ]
})


metrics_summary["Score"] = (
    metrics_summary["Score"]
    .round(4)
)


metrics_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "best_model_metrics.csv"
    ),

    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)

print(
    "MODEL TRAINING COMPLETED SUCCESSFULLY"
)

print("=" * 75)


print(
    "\nBest Model:",
    best_model_name
)


print(
    "\nSaved model:"
)

print(
    BEST_MODEL_PATH
)


print(
    "\nEvaluation files saved in:"
)

print(
    OUTPUT_DIR
)


print(
    "\nGenerated files:"
)

files_to_check = [

    "model_comparison.csv",

    "classification_report.csv",

    "confusion_matrix.png",

    "roc_curve.png",

    "precision_recall_curve.png",

    "feature_importance.csv",

    "feature_importance.png",

    "best_model_metrics.csv"

]


for file_name in files_to_check:

    file_path = os.path.join(
        OUTPUT_DIR,
        file_name
    )

    if os.path.exists(file_path):

        print(
            "✓",
            file_name
        )

    else:

        print(
            "✗",
            file_name
        )


print(
    "\nProject ML evaluation stage completed!"
)

print("=" * 75)
# ============================================================
# CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR
# FINAL STREAMLIT APPLICATION
# ============================================================

import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Clinical Patient Diagnostic Risk Assessor",

    page_icon="🩺",

    layout="wide",

    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 38px;
        font-weight: bold;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 25px;
    }

    .risk-title {
        text-align: center;
        font-size: 30px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = (
    "models/best_diabetes_model.joblib"
)

DATA_PATH = (
    "data/diabetes_prediction_dataset.csv"
)

OUTPUT_PATH = (
    "outputs/models"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_PATH
    )


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    return pd.read_csv(
        DATA_PATH
    )


# ============================================================
# APPLICATION CHECK
# ============================================================

if not os.path.exists(
    MODEL_PATH
):

    st.error(
        "Model not found. Run train_model.py first."
    )

    st.stop()


if not os.path.exists(
    DATA_PATH
):

    st.error(
        "Dataset not found."
    )

    st.stop()


model = load_model()

df = load_data()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
    🩺 Clinical Patient Diagnostic Risk Assessor
    </div>

    <div class="subtitle">
    Machine Learning Based Diabetes Risk Assessment System
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "Navigation"
)


page = st.sidebar.radio(

    "Select Module",

    [

        "🏠 Home",

        "🔬 Risk Prediction",

        "📊 Dataset Dashboard",

        "📈 Visual Analytics",

        "🤖 Model Evaluation",

        "🔍 Model Explainability",

        "ℹ️ About Project"

    ]
)


# ============================================================
# HOME
# ============================================================

if page == "🏠 Home":

    st.header(
        "Project Overview"
    )

    st.write(
        """
        The Clinical Patient Diagnostic Risk Assessor is a
        machine learning application developed to estimate
        diabetes risk using patient health-related attributes.
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Patients",
            f"{len(df):,}"
        )


    with col2:

        st.metric(
            "Features",
            "8"
        )


    with col3:

        st.metric(
            "Diabetes Cases",
            f"{int(df['diabetes'].sum()):,}"
        )


    with col4:

        st.metric(
            "Diabetes Rate",
            f"{df['diabetes'].mean() * 100:.2f}%"
        )


    st.divider()


    st.subheader(
        "Machine Learning Workflow"
    )


    workflow = pd.DataFrame({

        "Stage": [

            "1. Dataset",

            "2. Data Checking",

            "3. EDA",

            "4. Preprocessing",

            "5. Model Training",

            "6. Evaluation",

            "7. Deployment"

        ]

    })


    st.dataframe(
        workflow,
        width="stretch",
        hide_index=True
    )


    st.warning(
        """
        ⚠️ Academic Disclaimer:
        This application is intended for educational and
        research purposes only. It is not a medical diagnostic
        device and should not replace professional medical advice.
        """
    )


# ============================================================
# RISK PREDICTION
# ============================================================

elif page == "🔬 Risk Prediction":

    st.header(
        "Patient Diabetes Risk Prediction"
    )


    st.write(
        "Enter patient information."
    )


    col1, col2 = st.columns(2)


    with col1:

        gender = st.selectbox(

            "Gender",

            [
                "Female",
                "Male",
                "Other"
            ]
        )


        age = st.number_input(

            "Age",

            min_value=0.0,

            max_value=100.0,

            value=40.0,

            step=1.0
        )


        hypertension = st.selectbox(

            "Hypertension",

            [0, 1],

            format_func=lambda x:
            "Yes" if x == 1 else "No"
        )


        heart_disease = st.selectbox(

            "Heart Disease",

            [0, 1],

            format_func=lambda x:
            "Yes" if x == 1 else "No"
        )


    with col2:

        smoking_history = st.selectbox(

            "Smoking History",

            [
                "never",
                "No Info",
                "current",
                "former",
                "ever",
                "not current"
            ]
        )


        bmi = st.number_input(

            "BMI",

            min_value=5.0,

            max_value=100.0,

            value=27.0,

            step=0.1
        )


        hba1c = st.number_input(

            "HbA1c Level",

            min_value=3.0,

            max_value=15.0,

            value=5.7,

            step=0.1
        )


        glucose = st.number_input(

            "Blood Glucose Level",

            min_value=50,

            max_value=500,

            value=140,

            step=1
        )


    st.divider()


    if st.button(

        "🔍 Assess Diabetes Risk",

        width="stretch"
    ):


        input_data = pd.DataFrame({

            "gender": [gender],

            "age": [age],

            "hypertension": [hypertension],

            "heart_disease": [heart_disease],

            "smoking_history": [
                smoking_history
            ],

            "bmi": [bmi],

            "HbA1c_level": [hba1c],

            "blood_glucose_level": [
                glucose
            ]

        })


        prediction = model.predict(
            input_data
        )[0]


        probability = model.predict_proba(

            input_data

        )[0][1]


        risk_percentage = (
            probability * 100
        )


        st.divider()


        st.subheader(
            "Prediction Result"
        )


        # ----------------------------------------------------
        # RISK CATEGORY
        # ----------------------------------------------------

        if risk_percentage < 20:

            category = "LOW RISK"

            st.success(
                "🟢 LOW RISK"
            )

        elif risk_percentage < 50:

            category = "MODERATE RISK"

            st.warning(
                "🟡 MODERATE RISK"
            )

        else:

            category = "HIGH RISK"

            st.error(
                "🔴 HIGH RISK"
            )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        c1, c2, c3 = st.columns(3)


        with c1:

            st.metric(

                "Prediction",

                (
                    "Diabetes Risk"
                    if prediction == 1
                    else
                    "Lower Diabetes Risk"
                )
            )


        with c2:

            st.metric(

                "Risk Probability",

                f"{risk_percentage:.2f}%"
            )


        with c3:

            st.metric(

                "Risk Category",

                category
            )


        # ----------------------------------------------------
        # PROBABILITY
        # ----------------------------------------------------

        st.subheader(
            "Risk Probability"
        )


        st.progress(
            float(probability)
        )


        # ----------------------------------------------------
        # PATIENT SUMMARY
        # ----------------------------------------------------

        st.subheader(
            "Patient Information"
        )


        summary = pd.DataFrame({

            "Parameter": [

                "Gender",

                "Age",

                "Hypertension",

                "Heart Disease",

                "Smoking History",

                "BMI",

                "HbA1c Level",

                "Blood Glucose"

            ],

            "Value": [

                str(gender),

                str(age),

                (
                    "Yes"
                    if hypertension == 1
                    else "No"
                ),

                (
                    "Yes"
                    if heart_disease == 1
                    else "No"
                ),

                str(smoking_history),

                str(bmi),

                str(hba1c),

                str(glucose)

            ]

        })


        st.dataframe(

            summary,

            width="stretch",

            hide_index=True
        )


        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        report = f"""
CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR
==========================================

PATIENT INFORMATION
-------------------

Gender: {gender}
Age: {age}
Hypertension: {"Yes" if hypertension else "No"}
Heart Disease: {"Yes" if heart_disease else "No"}
Smoking History: {smoking_history}
BMI: {bmi}
HbA1c Level: {hba1c}
Blood Glucose Level: {glucose}

PREDICTION
----------

Prediction:
{"Diabetes Risk" if prediction == 1 else "Lower Diabetes Risk"}

Risk Probability:
{risk_percentage:.2f}%

Risk Category:
{category}

DISCLAIMER
----------

This application is an academic machine learning project.
It is not a medical diagnostic device.
Please consult a qualified healthcare professional.
"""


        st.download_button(

            "📄 Download Prediction Report",

            report,

            file_name="diabetes_risk_report.txt",

            mime="text/plain"
        )


# ============================================================
# DATASET DASHBOARD
# ============================================================

elif page == "📊 Dataset Dashboard":

    st.header(
        "Dataset Dashboard"
    )


    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.metric(
            "Rows",
            f"{len(df):,}"
        )


    with c2:

        st.metric(
            "Columns",
            df.shape[1]
        )


    with c3:

        st.metric(

            "Missing Values",

            int(
                df.isnull()
                .sum()
                .sum()
            )
        )


    with c4:

        st.metric(

            "Duplicate Rows",

            int(
                df.duplicated()
                .sum()
            )
        )


    st.divider()


    st.subheader(
        "Dataset Preview"
    )


    st.dataframe(

        df.head(100),

        width="stretch",

        hide_index=True
    )


    st.subheader(
        "Numerical Statistics"
    )


    numeric_df = df.select_dtypes(
        include=np.number
    )


    st.dataframe(

        numeric_df.describe()
        .transpose(),

        width="stretch"
    )


    st.subheader(
        "Target Distribution"
    )


    target_distribution = (
        df["diabetes"]
        .value_counts()
        .rename(
            {
                0: "No Diabetes",
                1: "Diabetes"
            }
        )
    )


    st.bar_chart(
        target_distribution
    )


# ============================================================
# VISUAL ANALYTICS
# ============================================================

elif page == "📈 Visual Analytics":

    st.header(
        "Interactive Visual Analytics"
    )


    visualization = st.selectbox(

        "Choose Visualization",

        [

            "Diabetes Distribution",

            "Gender Distribution",

            "Age Distribution",

            "BMI Distribution",

            "HbA1c Distribution",

            "Blood Glucose Distribution",

            "Diabetes vs Age",

            "Diabetes vs BMI",

            "Diabetes vs HbA1c",

            "Diabetes vs Blood Glucose",

            "Smoking History vs Diabetes",

            "Hypertension vs Diabetes",

            "Heart Disease vs Diabetes",

            "Correlation Heatmap"

        ]
    )


    # --------------------------------------------------------
    # DIABETES DISTRIBUTION
    # --------------------------------------------------------

    if visualization == "Diabetes Distribution":

        counts = (
            df["diabetes"]
            .value_counts()
            .rename(
                {
                    0: "No Diabetes",
                    1: "Diabetes"
                }
            )
        )

        st.bar_chart(
            counts
        )


    # --------------------------------------------------------
    # GENDER
    # --------------------------------------------------------

    elif visualization == "Gender Distribution":

        counts = (
            df["gender"]
            .value_counts()
        )

        st.bar_chart(
            counts
        )


    # --------------------------------------------------------
    # AGE
    # --------------------------------------------------------

    elif visualization == "Age Distribution":

        fig, ax = plt.subplots()

        ax.hist(
            df["age"],
            bins=30
        )

        ax.set_xlabel(
            "Age"
        )

        ax.set_ylabel(
            "Patients"
        )

        ax.set_title(
            "Age Distribution"
        )

        st.pyplot(
            fig
        )


    # --------------------------------------------------------
    # BMI
    # --------------------------------------------------------

    elif visualization == "BMI Distribution":

        fig, ax = plt.subplots()

        ax.hist(
            df["bmi"],
            bins=40
        )

        ax.set_xlabel(
            "BMI"
        )

        ax.set_ylabel(
            "Patients"
        )

        ax.set_title(
            "BMI Distribution"
        )

        st.pyplot(
            fig
        )


    # --------------------------------------------------------
    # HBA1C
    # --------------------------------------------------------

    elif visualization == "HbA1c Distribution":

        fig, ax = plt.subplots()

        ax.hist(
            df["HbA1c_level"],
            bins=30
        )

        ax.set_xlabel(
            "HbA1c Level"
        )

        ax.set_ylabel(
            "Patients"
        )

        ax.set_title(
            "HbA1c Distribution"
        )

        st.pyplot(
            fig
        )


    # --------------------------------------------------------
    # GLUCOSE
    # --------------------------------------------------------

    elif visualization == "Blood Glucose Distribution":

        fig, ax = plt.subplots()

        ax.hist(
            df["blood_glucose_level"],
            bins=30
        )

        ax.set_xlabel(
            "Blood Glucose"
        )

        ax.set_ylabel(
            "Patients"
        )

        ax.set_title(
            "Blood Glucose Distribution"
        )

        st.pyplot(
            fig
        )


    # --------------------------------------------------------
    # AGE VS DIABETES
    # --------------------------------------------------------

    elif visualization == "Diabetes vs Age":

        grouped = (
            df.groupby("age")["diabetes"]
            .mean()
        )

        st.line_chart(
            grouped
        )


    # --------------------------------------------------------
    # BMI VS DIABETES
    # --------------------------------------------------------

    elif visualization == "Diabetes vs BMI":

        temp = df.copy()

        temp["BMI_Category"] = pd.cut(

            temp["bmi"],

            bins=[
                0,
                18.5,
                25,
                30,
                100
            ],

            labels=[
                "Underweight",
                "Normal",
                "Overweight",
                "Obese"
            ]
        )


        grouped = (
            temp.groupby(
                "BMI_Category",
                observed=False
            )["diabetes"]
            .mean()
        )


        st.bar_chart(
            grouped
        )


    # --------------------------------------------------------
    # HBA1C VS DIABETES
    # --------------------------------------------------------

    elif visualization == "Diabetes vs HbA1c":

        grouped = (
            df.groupby(
                "HbA1c_level"
            )["diabetes"]
            .mean()
        )


        st.line_chart(
            grouped
        )


    # --------------------------------------------------------
    # GLUCOSE VS DIABETES
    # --------------------------------------------------------

    elif visualization == "Diabetes vs Blood Glucose":

        grouped = (
            df.groupby(
                "blood_glucose_level"
            )["diabetes"]
            .mean()
        )


        st.line_chart(
            grouped
        )


    # --------------------------------------------------------
    # SMOKING
    # --------------------------------------------------------

    elif visualization == "Smoking History vs Diabetes":

        grouped = (
            df.groupby(
                "smoking_history"
            )["diabetes"]
            .mean()
        )


        st.bar_chart(
            grouped
        )


    # --------------------------------------------------------
    # HYPERTENSION
    # --------------------------------------------------------

    elif visualization == "Hypertension vs Diabetes":

        grouped = (
            df.groupby(
                "hypertension"
            )["diabetes"]
            .mean()
        )


        grouped.index = [

            "No Hypertension",

            "Hypertension"

        ]


        st.bar_chart(
            grouped
        )


    # --------------------------------------------------------
    # HEART DISEASE
    # --------------------------------------------------------

    elif visualization == "Heart Disease vs Diabetes":

        grouped = (
            df.groupby(
                "heart_disease"
            )["diabetes"]
            .mean()
        )


        grouped.index = [

            "No Heart Disease",

            "Heart Disease"

        ]


        st.bar_chart(
            grouped
        )


    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    elif visualization == "Correlation Heatmap":

        correlation = (
            df.select_dtypes(
                include=np.number
            )
            .corr()
        )


        fig, ax = plt.subplots(
            figsize=(10, 7)
        )


        image = ax.imshow(
            correlation,
            aspect="auto"
        )


        ax.set_xticks(
            range(
                len(correlation.columns)
            )
        )


        ax.set_yticks(
            range(
                len(correlation.columns)
            )
        )


        ax.set_xticklabels(
            correlation.columns,
            rotation=45,
            ha="right"
        )


        ax.set_yticklabels(
            correlation.columns
        )


        for i in range(
            len(correlation.columns)
        ):

            for j in range(
                len(correlation.columns)
            ):

                ax.text(

                    j,

                    i,

                    f"{correlation.iloc[i, j]:.2f}",

                    ha="center",

                    va="center"
                )


        ax.set_title(
            "Correlation Heatmap"
        )


        fig.colorbar(
            image,
            ax=ax
        )


        plt.tight_layout()


        st.pyplot(
            fig
        )


# ============================================================
# MODEL EVALUATION
# ============================================================

elif page == "🤖 Model Evaluation":

    st.header(
        "Machine Learning Model Evaluation"
    )


    comparison_path = os.path.join(

        OUTPUT_PATH,

        "model_comparison.csv"
    )


    metrics_path = os.path.join(

        OUTPUT_PATH,

        "best_model_metrics.csv"
    )


    report_path = os.path.join(

        OUTPUT_PATH,

        "classification_report.csv"
    )


    if os.path.exists(
        comparison_path
    ):

        results = pd.read_csv(
            comparison_path
        )


        st.subheader(
            "Model Comparison"
        )


        st.dataframe(

            results,

            width="stretch",

            hide_index=True
        )


        st.subheader(
            "Model Performance"
        )


        metric = st.selectbox(

            "Select Metric",

            [

                "Accuracy",

                "Precision",

                "Recall",

                "F1_Score",

                "ROC_AUC",

                "Average_Precision"

            ]
        )


        chart = results.set_index(
            "Model"
        )[[metric]]


        st.bar_chart(
            chart
        )


    else:

        st.error(
            "Model comparison file not found."
        )


    # --------------------------------------------------------
    # BEST MODEL METRICS
    # --------------------------------------------------------

    if os.path.exists(
        metrics_path
    ):

        st.subheader(
            "Best Model Metrics"
        )


        metrics = pd.read_csv(
            metrics_path
        )


        st.dataframe(

            metrics,

            width="stretch",

            hide_index=True
        )


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    if os.path.exists(
        report_path
    ):

        st.subheader(
            "Classification Report"
        )


        report = pd.read_csv(
            report_path
        )


        st.dataframe(

            report,

            width="stretch",

            hide_index=True
        )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    confusion_path = os.path.join(

        OUTPUT_PATH,

        "confusion_matrix.png"
    )


    if os.path.exists(
        confusion_path
    ):

        st.subheader(
            "Confusion Matrix"
        )


        st.image(
            confusion_path,
            width="stretch"
        )


    # --------------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------------

    roc_path = os.path.join(

        OUTPUT_PATH,

        "roc_curve.png"
    )


    if os.path.exists(
        roc_path
    ):

        st.subheader(
            "ROC Curve"
        )


        st.image(
            roc_path,
            width="stretch"
        )


    # --------------------------------------------------------
    # PRECISION RECALL
    # --------------------------------------------------------

    pr_path = os.path.join(

        OUTPUT_PATH,

        "precision_recall_curve.png"
    )


    if os.path.exists(
        pr_path
    ):

        st.subheader(
            "Precision-Recall Curve"
        )


        st.image(
            pr_path,
            width="stretch"
        )


# ============================================================
# MODEL EXPLAINABILITY
# ============================================================

elif page == "🔍 Model Explainability":

    st.header(
        "Model Explainability"
    )


    st.write(

        """
        Feature importance shows which input variables contributed
        most strongly to the trained model's predictions.
        """
    )


    importance_path = os.path.join(

        OUTPUT_PATH,

        "feature_importance.csv"
    )


    image_path = os.path.join(

        OUTPUT_PATH,

        "feature_importance.png"
    )


    if os.path.exists(
        importance_path
    ):

        importance = pd.read_csv(
            importance_path
        )


        st.subheader(
            "Feature Importance Table"
        )


        st.dataframe(

            importance,

            width="stretch",

            hide_index=True
        )


    if os.path.exists(
        image_path
    ):

        st.subheader(
            "Top Features"
        )


        st.image(

            image_path,

            width="stretch"
        )


    else:

        st.warning(
            "Feature importance file not found."
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.header(
        "About the Project"
    )


    st.subheader(
        "Project Title"
    )


    st.write(
        "Clinical Patient Diagnostic Risk Assessor"
    )


    st.subheader(
        "Objective"
    )


    st.write(

        """
        The objective of this project is to develop a machine
        learning based application for estimating diabetes risk
        from patient health-related information.
        """
    )


    st.subheader(
        "Technologies Used"
    )


    technologies = pd.DataFrame({

        "Technology": [

            "Python",

            "Pandas",

            "NumPy",

            "Scikit-learn",

            "Matplotlib",

            "Seaborn",

            "Joblib",

            "Streamlit"

        ],

        "Purpose": [

            "Programming",

            "Data Processing",

            "Numerical Computing",

            "Machine Learning",

            "Visualization",

            "Statistical Visualization",

            "Model Saving",

            "Application Deployment"

        ]

    })


    st.dataframe(

        technologies,

        width="stretch",

        hide_index=True
    )


    st.subheader(
        "Project Pipeline"
    )


    st.write(

        """
        Dataset Collection
        ↓
        Data Validation
        ↓
        Data Cleaning
        ↓
        Exploratory Data Analysis
        ↓
        Feature Preprocessing
        ↓
        Model Training
        ↓
        Model Evaluation
        ↓
        Best Model Selection
        ↓
        Streamlit Deployment
        ↓
        Patient Risk Prediction
        """
    )


    st.warning(

        """
        This project is intended for academic purposes only.
        It should not be used as a substitute for professional
        medical diagnosis or treatment.
        """
    )
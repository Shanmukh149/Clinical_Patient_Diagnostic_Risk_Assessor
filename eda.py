import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR
# EXPLORATORY DATA ANALYSIS
# ============================================================

FILE_PATH = "data/diabetes_prediction_dataset.csv"
OUTPUT_DIR = "outputs/eda"

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(FILE_PATH)

print("Dataset loaded successfully!")


# ============================================================
# BASIC INFORMATION
# ============================================================

print("\n1. DATASET INFORMATION")
print("-" * 50)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# DATA TYPES
# ============================================================

print("\n2. DATA TYPES")
print("-" * 50)

print(df.dtypes)


# ============================================================
# MISSING VALUES
# ============================================================

print("\n3. MISSING VALUES")
print("-" * 50)

missing = df.isnull().sum()

print(missing)

print("\nTotal missing values:", missing.sum())


# ============================================================
# DUPLICATES
# ============================================================

print("\n4. DUPLICATE VALUES")
print("-" * 50)

duplicates = df.duplicated().sum()

print("Duplicate rows:", duplicates)


# ============================================================
# TARGET DISTRIBUTION
# ============================================================

print("\n5. DIABETES DISTRIBUTION")
print("-" * 50)

print(df["diabetes"].value_counts())

print("\nPercentage:")
print(
    df["diabetes"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ============================================================
# GRAPH 1 - DIABETES DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="diabetes"
)

plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/01_diabetes_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 2 - GENDER DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="gender"
)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/02_gender_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 3 - AGE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.histplot(
    data=df,
    x="age",
    bins=30,
    kde=True
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/03_age_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 4 - BMI DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.histplot(
    data=df,
    x="bmi",
    bins=30,
    kde=True
)

plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/04_bmi_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 5 - HbA1c DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.histplot(
    data=df,
    x="HbA1c_level",
    bins=20,
    kde=True
)

plt.title("HbA1c Level Distribution")
plt.xlabel("HbA1c Level")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/05_hba1c_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 6 - BLOOD GLUCOSE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

sns.histplot(
    data=df,
    x="blood_glucose_level",
    bins=30,
    kde=True
)

plt.title("Blood Glucose Level Distribution")
plt.xlabel("Blood Glucose Level")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/06_blood_glucose_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 7 - AGE VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="diabetes",
    y="age"
)

plt.title("Age vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("Age")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/07_age_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 8 - BMI VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="diabetes",
    y="bmi"
)

plt.title("BMI vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("BMI")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/08_bmi_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 9 - HbA1c VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="diabetes",
    y="HbA1c_level"
)

plt.title("HbA1c Level vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("HbA1c Level")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/09_hba1c_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 10 - BLOOD GLUCOSE VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="diabetes",
    y="blood_glucose_level"
)

plt.title("Blood Glucose Level vs Diabetes")
plt.xlabel("Diabetes")
plt.ylabel("Blood Glucose Level")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/10_glucose_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 11 - SMOKING HISTORY VS DIABETES
# ============================================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="smoking_history",
    hue="diabetes"
)

plt.title("Smoking History vs Diabetes")
plt.xlabel("Smoking History")
plt.ylabel("Number of Patients")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/11_smoking_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 12 - HYPERTENSION VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="hypertension",
    hue="diabetes"
)

plt.title("Hypertension vs Diabetes")
plt.xlabel("Hypertension")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/12_hypertension_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# GRAPH 13 - HEART DISEASE VS DIABETES
# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="heart_disease",
    hue="diabetes"
)

plt.title("Heart Disease vs Diabetes")
plt.xlabel("Heart Disease")
plt.ylabel("Number of Patients")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/13_heart_disease_vs_diabetes.png",
    dpi=300
)

plt.close()


# ============================================================
# CORRELATION MATRIX
# ============================================================

print("\n6. CORRELATION MATRIX")
print("-" * 50)

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

print(correlation)


# ============================================================
# GRAPH 14 - CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/14_correlation_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# SUMMARY STATISTICS
# ============================================================

print("\n7. NUMERICAL SUMMARY")
print("-" * 50)

print(
    df.describe().round(2)
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGraphs saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print("-", file)
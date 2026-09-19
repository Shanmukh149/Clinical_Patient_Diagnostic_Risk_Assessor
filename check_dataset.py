import pandas as pd
import os

# ============================================================
# CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR
# DATASET CHECKING PROGRAM
# ============================================================

FILE_PATH = "data/diabetes_prediction_dataset.csv"


print("\n" + "=" * 70)
print("CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR")
print("DATASET CHECKING")
print("=" * 70)


# ============================================================
# CHECK DATASET FILE
# ============================================================

if not os.path.exists(FILE_PATH):

    print("\nERROR: Dataset file was not found!")

    print("\nExpected location:")
    print(FILE_PATH)

    print("\nPlease make sure your CSV is inside:")
    print("data")

    exit()


# ============================================================
# LOAD DATASET
# ============================================================

try:

    df = pd.read_csv(FILE_PATH)

except Exception as error:

    print("\nERROR while reading CSV:")
    print(error)

    exit()


print("\nDataset loaded successfully!")


# ============================================================
# DATASET SIZE
# ============================================================

print("\n1. DATASET SIZE")
print("-" * 50)

print("Rows    :", df.shape[0])
print("Columns :", df.shape[1])


# ============================================================
# COLUMN NAMES
# ============================================================

print("\n2. COLUMN NAMES")
print("-" * 50)

for number, column in enumerate(df.columns, start=1):

    print(number, ".", column)


# ============================================================
# FIRST 10 ROWS
# ============================================================

print("\n3. FIRST 10 ROWS")
print("-" * 50)

print(df.head(10).to_string(index=False))


# ============================================================
# LAST 5 ROWS
# ============================================================

print("\n4. LAST 5 ROWS")
print("-" * 50)

print(df.tail().to_string(index=False))


# ============================================================
# DATA TYPES
# ============================================================

print("\n5. DATA TYPES")
print("-" * 50)

print(df.dtypes)


# ============================================================
# MISSING VALUES
# ============================================================

print("\n6. MISSING VALUES")
print("-" * 50)

missing_values = df.isnull().sum()

print(missing_values)


# ============================================================
# TOTAL MISSING VALUES
# ============================================================

print("\nTotal missing values:")

print(
    df.isnull().sum().sum()
)


# ============================================================
# DUPLICATES
# ============================================================

print("\n7. DUPLICATE ROWS")
print("-" * 50)

duplicates = df.duplicated().sum()

print(
    "Number of duplicate rows:",
    duplicates
)


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

print("\n8. STATISTICAL SUMMARY")
print("-" * 50)

print(
    df.describe(include="all").to_string()
)


# ============================================================
# TARGET COLUMN CHECK
# ============================================================

print("\n9. TARGET COLUMN")
print("-" * 50)

if "diabetes" in df.columns:

    print(
        "Target column 'diabetes' FOUND."
    )

    print("\nTarget value counts:")

    print(
        df["diabetes"].value_counts()
    )

    print("\nTarget percentages:")

    print(
        (df["diabetes"].value_counts(normalize=True) * 100)
        .round(2)
    )

else:

    print(
        "WARNING: Target column 'diabetes' NOT FOUND."
    )

    print("\nAvailable columns:")

    print(
        df.columns.tolist()
    )


# ============================================================
# UNIQUE VALUES FOR CATEGORICAL COLUMNS
# ============================================================

print("\n10. CATEGORICAL COLUMN VALUES")
print("-" * 50)

categorical_columns = df.select_dtypes(
    include="object"
).columns


for column in categorical_columns:

    print(
        f"\n{column}:"
    )

    print(
        df[column].unique()
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("DATASET CHECK COMPLETED SUCCESSFULLY")
print("=" * 70)
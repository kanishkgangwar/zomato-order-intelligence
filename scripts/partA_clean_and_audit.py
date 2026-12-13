from pathlib import Path
import sys
import pandas as pd

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test,
    log_stage,
    NUMERIC_COLS
)

# Load raw dataset
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Clean and validate
cleaned = clean_orders(raw)

log = cleaned.attrs["cleaning_log"].copy()

audit_table = pd.DataFrame(log)

assert audit_table["Rows"].tolist() == [
    12400, 12000, 12000, 12000, 11960
]

assert audit_table["Missing cells"].tolist() == [
    1245, 1200, 1440, 1440, 1437
]

print("\nCleaned row count:", len(cleaned))
print("All cleaning assertions passed.")

# Stratified 80:20 train-test split
train, test = train_test_split(
    cleaned,
    test_size=0.2,
    random_state=42,
    stratify=cleaned["cancelled"]
)

assert len(train) == 9568
assert len(test) == 2392

print("\nTraining rows:", len(train))
print("Testing rows:", len(test))

# Training-only IQR statistics
q1 = train["order_value_inr"].quantile(0.25)
q3 = train["order_value_inr"].quantile(0.75)

iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

# Flag outliers
train, test = flag_outliers(train, test)

train_outliers = int(train["is_value_outlier"].sum())
test_outliers = int(test["is_value_outlier"].sum())

log_stage(log, "Outlier flagging - train", train)
log_stage(log, "Outlier flagging - test", test)

# Save non-imputed datasets for Part B
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# Record training-only imputation parameters
medians = train[NUMERIC_COLS].median()
weather_mode = train["weather"].mode().iloc[0]

# Impute missing values
train_imp, test_imp = impute_train_test(
    train, test
)

log_stage(log, "Imputation - train", train_imp)
log_stage(log, "Imputation - test", test_imp)

# Save imputed datasets
train_imp.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imp.to_csv(
    "data/test_imputed.csv",
    index=False
)

# Additional validation
assert len(train_imp) == len(train)
assert len(test_imp) == len(test)

assert train_imp.isna().sum().sum() == 0
assert test_imp.isna().sum().sum() == 0

# Verify extreme order values are unchanged
pd.testing.assert_series_equal(
    train["order_value_inr"],
    train_imp["order_value_inr"]
)

pd.testing.assert_series_equal(
    test["order_value_inr"],
    test_imp["order_value_inr"]
)

# Prepare report tables
audit_table = pd.DataFrame(log)

split_table = pd.DataFrame({
    "Dataset": ["Training", "Test"],
    "Rows": [len(train), len(test)],
    "Cancellation rate": [
        train["cancelled"].mean(),
        test["cancelled"].mean()
    ]
})

outlier_table = pd.DataFrame({
    "Dataset": ["Training", "Test"],
    "Flagged outliers": [
        train_outliers,
        test_outliers
    ]
})

imputation_table = pd.DataFrame({
    "Feature": NUMERIC_COLS + ["weather"],
    "Method": [
        "Median", "Median", "Median", "Mode"
    ],
    "Training replacement value": [
        *medians.tolist(),
        weather_mode
    ]
})

# Generate Markdown report
report = [
    "# Part A - Data Foundation and Statistical Audit",
    "",
    "## 1. Cleaning and Preprocessing Audit",
    "",
    audit_table.to_markdown(index=False),
    "",
    "## 2. Validation Results",
    "",
    f"- Cleaned row count: {len(cleaned)}",
    "- All cleaning assertions passed.",
    "- All five city names verified.",
    "- Items and distances validated.",
    "- Timestamps parsed and validated.",
    "- Order values converted to numeric format.",
    "",
    "## 3. Dataset Splitting",
    "",
    "The cleaned data was split into 80% training "
    "and 20% testing using random seed 42, "
    "stratified on cancelled.",
    "",
    split_table.to_markdown(index=False),
    "",
    "## 4. Outlier Detection",
    "",
    f"- Q1: {q1:.6f}",
    f"- Q3: {q3:.6f}",
    f"- IQR: {iqr:.6f}",
    f"- Lower fence: {lower:.6f}",
    f"- Upper fence: {upper:.6f}",
    "",
    outlier_table.to_markdown(index=False),
    "",
    "All flagged rows were retained.",
    "Outlier fences were computed from training only.",
    "",
    "## 5. Missing Value Imputation",
    "",
    imputation_table.to_markdown(index=False),
    "",
    f"- Training missing cells: "
    f"{train_imp.isna().sum().sum()}",
    f"- Test missing cells: "
    f"{test_imp.isna().sum().sum()}",
    "",
    "All medians and the weather mode were learned "
    "exclusively from the training dataset.",
    "",
    "## 6. Generated Datasets",
    "",
    "- data/train.csv",
    "- data/test.csv",
    "- data/train_imputed.csv",
    "- data/test_imputed.csv",
    "",
    "The non-imputed files retain missing values "
    "for preprocessing inside Part B cross-validation.",
    "",
    "The test dataset was not used to learn "
    "any outlier fence or imputation parameter."
]

Path("reports").mkdir(exist_ok=True)

Path("reports/partA_data_audit.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

# Display final results
print("\nCleaning and Preprocessing Audit:")
print(audit_table.to_string(index=False))

print("\nTraining outliers:", train_outliers)
print("Test outliers:", test_outliers)

print("\nTraining missing values:",
      train_imp.isna().sum().sum())

print("Test missing values:",
      test_imp.isna().sum().sum())

print("\nAll preprocessing assertions passed.")
print("All four datasets generated successfully.")
print("Audit report updated successfully.")
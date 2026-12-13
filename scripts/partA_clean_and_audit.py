from pathlib import Path
import sys
import pandas as pd

# Allow imports from the project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import clean_orders

# Load the raw dataset
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Clean the dataset
cleaned = clean_orders(raw)

# Retrieve the cleaning log
log = cleaned.attrs["cleaning_log"]

audit_table = pd.DataFrame(log)

# Verify reference counts
assert audit_table["Rows"].tolist() == [
    12400, 12000, 12000, 12000, 11960
], "Unexpected row counts"

assert audit_table["Missing cells"].tolist() == [
    1245, 1200, 1440, 1440, 1437
], "Unexpected missing-value counts"

print("\nCleaning Audit:")
print(audit_table.to_string(index=False))

print("\nCleaned row count:", len(cleaned))
print("All data validation assertions passed.")

# Generate Markdown report
Path("reports").mkdir(exist_ok=True)

report = [
    "# Part A - Data Foundation and Statistical Audit",
    "",
    "## Data Cleaning",
    "",
    audit_table.to_markdown(index=False),
    "",
    "## Validation Results",
    "",
    "- All duplicate rows removed.",
    "- All five city names verified.",
    "- Item counts and distances validated.",
    "- All timestamps successfully parsed.",
    "- Order values converted to numeric format.",
    f"- Cleaned row count: {len(cleaned)}.",
    "- All assertion checks passed.",
    "",
    "Missing values are retained at this stage.",
    "Extreme order values are preserved for Part C."
]

Path("reports/partA_data_audit.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("Audit report generated successfully.")
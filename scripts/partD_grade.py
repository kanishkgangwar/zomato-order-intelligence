from pathlib import Path
import pandas as pd
from app.support_common import read, table

key = read("reports/partD_grading_key.json")
ratings = pd.read_csv("data/partD_human.csv", keep_default_na=False)
expected = pd.DataFrame(key["questions"])
assert len(ratings) == 8 and ratings.drop(columns="human_accuracy").equals(
    expected.drop(columns="human_accuracy")), "Use the original rows and edit only human_accuracy."
scores = pd.to_numeric(ratings.human_accuracy, errors="coerce")
if not scores.isin(range(1, 6)).all():
    raise SystemExit("Enter eight whole-number accuracy ratings from 1 to 5 in data/partD_human.csv.")
comparison = pd.DataFrame({"question": ratings.number, "human": scores.astype(int), "judge": key["judge"]})
delta = (comparison.human - comparison.judge).abs()
comparison["absolute difference"] = delta
summary = f"Mean absolute difference {delta.mean():.3f}. Share within one point {(delta <= 1).mean():.1%}."
path = Path("reports/partD_support_assistant.md")
marker = "## Human accuracy assessment"
base = path.read_text(encoding="utf-8").split(marker)[0].rstrip()
path.write_text("\n\n".join([base, marker, table(comparison), summary]) + "\n", encoding="utf-8")
print(summary)

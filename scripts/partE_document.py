"""Append the current Part E reproduction commands; preserve earlier README material."""
from pathlib import Path
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--local", action="store_true")
args = parser.parse_args()
log = Path("docs/verification_log.md").read_text(encoding="utf-8")
assert "Docker or local serving verification" in log
path = Path("README.md")
text = path.read_text(encoding="utf-8")
begin, end = "<!-- PART E SERVING START -->", "<!-- PART E SERVING END -->"
docker = "python scripts/partE_docker_check.py" + (" --local" if args.local else "")
new = f"""{begin}
## Part E — Serving and MLOps

From the repository root, using the same Python 3.11 or 3.12 environment used to train the models:

```cmd
set PYTHONPATH=.
python -m pip install -r requirements.txt
python scripts/partE_verify.py api
{docker}
python scripts/partE_verify.py gates
python scripts/partE_verify.py monitor
python scripts/partE_drift_report.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API checks compare offline and online predictions for five orders and test request validation and injection refusal. Docker/local verification prints the health response. Gate verification prints real passing/failing decisions and exit codes. Monitoring prints percentiles for 200 predictions and anonymised sample events. Drift reporting prints the original and shifted tables. The final command starts the service; open /docs locally for interactive API testing.

Serving uses the fitted training pipelines, including stored frequency counts, and the saved cancellation threshold. The Part D backend configuration is read at startup. Rebuild the Chroma index if absent. Packaging uses {"local Uvicorn (Docker build could not be executed)" if args.local else "Docker with a slim Python base and CPU PyTorch support"}. Prediction logs omit request bodies and identifiers.

`app/main.py` contains the service, `src/serving.py` shares artefact loading, and `mlops/` contains the data gates, logging and drift calculations. Actual verification results are in docs/verification_log.md.
{end}"""
if begin in text:
    a, b = text.split(begin, 1)
    text = a + new + b.split(end, 1)[1]
else:
    text = text.rstrip() + "\n\n" + new + "\n"
path.write_text(text, encoding="utf-8")
print("Part E serving section updated.")

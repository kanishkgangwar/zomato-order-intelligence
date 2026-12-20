import json
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from mlops.monitoring import LOG, reset_metrics, metrics
from src.serving import eligible, payload

orders = eligible(pd.read_csv("data/test.csv"))
sample = orders.sample(100, random_state=42)
assert len(sample) == 100
reset_metrics()
with TestClient(app) as client:
    for _, row in sample.iterrows():
        for endpoint in ("/predict/eta", "/predict/cancel-risk"):
            r = client.post(endpoint, json=payload(row))
            assert r.status_code == 200, r.text
    result = client.get("/metrics").json()

assert result["total_predictions"] == 200
assert result["total_errors"] == 0
assert result["latency_count"] == 200
print("200 successful prediction requests")
print("| Metric | Value |\n| --- | ---: |")
for k, v in result.items():
    print(f"| {k} | {v:.4f} |")
print("P99 matters because slow requests near the tail reveal delays hidden by the average.")
print("20 sample JSONL entries:")
lines = LOG.read_text(encoding="utf-8").splitlines()[-20:]
assert len(lines) == 20
for line in lines:
    parsed = json.loads(line)
    assert set(parsed) == {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms", "error"}
    print(json.dumps(parsed))

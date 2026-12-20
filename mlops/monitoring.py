"""Thread-safe, local counters and privacy-minimised JSONL logs."""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import json
import numpy as np

LOG = Path("logs/predictions.jsonl")
lock = Lock()
latencies = []
flags = deque(maxlen=100)
counters = {"total_predictions": 0, "total_errors": 0}


def record(endpoint, version, prediction, confidence, ms, *, flag=None, error=False):
    # Never retain payloads, identifiers, tracebacks, keys or support questions.
    event = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                 model_version=version, endpoint=endpoint, prediction=prediction,
                 confidence=confidence, latency_ms=round(ms, 4), error=bool(error))
    with lock:
        LOG.parent.mkdir(exist_ok=True, parents=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
        counters["total_predictions"] += 1
        counters["total_errors"] += int(error)
        latencies.append(ms)
        if flag is not None and not error:
            flags.append(int(flag))


def metrics():
    with lock:
        p = np.percentile(latencies, [50, 95, 99]) if latencies else [0]*3
        return {**counters, "last_100_flag_share": sum(flags)/len(flags) if flags else 0.,
                "latency_count": len(latencies), "P50_ms": float(p[0]),
                "P95_ms": float(p[1]), "P99_ms": float(p[2])}


def reset_metrics():
    with lock:
        latencies.clear()
        flags.clear()
        counters.update(total_predictions=0, total_errors=0)

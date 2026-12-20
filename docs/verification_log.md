# Verification log

<!-- API verification-START -->
## API verification

```text
python tests/api_checks.py
All GET requests returned 200; health ok
Parity: ETA error 0; cancel error 0
Parity: ETA error 0; cancel error 0
Parity: ETA error 0; cancel error 0
Parity: ETA error 0; cancel error 0
Parity: ETA error 0; cancel error 0
Invalid items=0 returned 422
Support returned 200; guardrails: {'input': {'keyword': False, 'classifier': False, 'combined': False}, 'threshold': 'pass', 'output': 'clear', 'content': 'allow', 'similarity': 0.7337040305137634}
Injection refused; guardrails: {'input': {'keyword': True, 'classifier': False, 'combined': True}, 'threshold': 'skipped', 'output': 'clear', 'content': 'allow'}
API checks passed

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   4%|▍         | 12/290 [00:00<00:02, 118.91it/s]
Loading weights:   9%|▉         | 26/290 [00:00<00:02, 122.70it/s]
Loading weights:  13%|█▎        | 39/290 [00:00<00:02, 112.85it/s]
Loading weights:  21%|██▏       | 62/290 [00:00<00:01, 140.74it/s]
Loading weights:  26%|██▌       | 76/290 [00:00<00:01, 124.43it/s]
Loading weights:  32%|███▏      | 92/290 [00:00<00:01, 130.78it/s]
Loading weights:  37%|███▋      | 107/290 [00:00<00:01, 130.50it/s]
Loading weights:  52%|█████▏    | 150/290 [00:00<00:00, 214.43it/s]
Loading weights: 100%|██████████| 290/290 [00:00<00:00, 306.94it/s]

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 1939.53it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 1386.48it/s]
Exit code: 0
```
<!-- API verification-END -->

<!-- Docker or local serving verification-START -->
## Docker or local serving verification

Docker image build could not be executed on this machine. The same API was tested locally using Uvicorn.

Command: python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

GET /health: {"status": "ok"}
<!-- Docker or local serving verification-END -->

<!-- Release gates on original data-START -->
## Release gates on original data

```text
python -m mlops.pipeline_gates
eta: transformed count 31, expected 31
cancel: transformed count 36, expected 36
ETA baseline RMSE 14.749624; model RMSE 4.919567; target <= 10.324737
Cancellation AP 0.342620; required >= 0.131271
data-quality: PASS — all checks met
model: PASS — all checks met
output: PASS — all checks met
A configurable minority floor avoids impossible gates for naturally rare events while checking adequate positive support.
Exit code: 0
```
<!-- Release gates on original data-END -->

<!-- Deliberately failed release gate-START -->
## Deliberately failed release gate

```text
python -m mlops.pipeline_gates --fail
Deliberate negative test: items set to 1 in memory only.
eta: transformed count 31, expected 31
cancel: transformed count 36, expected 36
ETA baseline RMSE 14.749624; model RMSE 4.919567; target <= 10.324737
Cancellation AP 0.342620; required >= 0.131271
data-quality: FAIL — Constant raw feature(s): items; eta: constant transformed inputs num__items; cancel: constant transformed inputs num__items
model: PASS — all checks met
output: PASS — all checks met
A configurable minority floor avoids impossible gates for naturally rare events while checking adequate positive support.
Exit code: 1
```
<!-- Deliberately failed release gate-END -->

<!-- Monitoring 200 requests-START -->
## Monitoring 200 requests

```text
python scripts/partE_monitor.py
200 successful prediction requests
| Metric | Value |
| --- | ---: |
| total_predictions | 200.0000 |
| total_errors | 0.0000 |
| last_100_flag_share | 0.2100 |
| latency_count | 200.0000 |
| P50_ms | 23.4285 |
| P95_ms | 28.6225 |
| P99_ms | 32.3456 |
P99 matters because slow requests near the tail reveal delays hidden by the average.
20 sample JSONL entries:
{"timestamp": "2026-12-20T07:30:03.873920+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 55.82197328723456, "confidence": 0.8887434461876057, "latency_ms": 24.3758, "error": false}
{"timestamp": "2026-12-20T07:30:03.905649+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.22651539742946625, "confidence": 0.7734846025705338, "latency_ms": 25.4416, "error": false}
{"timestamp": "2026-12-20T07:30:03.936369+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 55.29907760380728, "confidence": 0.8887434461876057, "latency_ms": 24.0597, "error": false}
{"timestamp": "2026-12-20T07:30:03.965237+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.34505587816238403, "confidence": 0.654944121837616, "latency_ms": 22.4583, "error": false}
{"timestamp": "2026-12-20T07:30:03.993465+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 42.087067759595186, "confidence": 0.8887434461876057, "latency_ms": 21.9051, "error": false}
{"timestamp": "2026-12-20T07:30:04.025390+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.05732601881027222, "confidence": 0.9426739811897278, "latency_ms": 25.8619, "error": false}
{"timestamp": "2026-12-20T07:30:04.054949+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 61.187439336822266, "confidence": 0.8887434461876057, "latency_ms": 22.9, "error": false}
{"timestamp": "2026-12-20T07:30:04.084779+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.7406624555587769, "confidence": 0.7406624555587769, "latency_ms": 22.5558, "error": false}
{"timestamp": "2026-12-20T07:30:04.118109+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 56.97049800990757, "confidence": 0.8887434461876057, "latency_ms": 26.5884, "error": false}
{"timestamp": "2026-12-20T07:30:04.147600+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.2735147476196289, "confidence": 0.7264852523803711, "latency_ms": 23.1542, "error": false}
{"timestamp": "2026-12-20T07:30:04.184751+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 30.378748840299135, "confidence": 0.8887434461876057, "latency_ms": 29.1753, "error": false}
{"timestamp": "2026-12-20T07:30:04.213392+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.14961233735084534, "confidence": 0.8503876626491547, "latency_ms": 22.3596, "error": false}
{"timestamp": "2026-12-20T07:30:04.243132+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 52.72284019472444, "confidence": 0.8887434461876057, "latency_ms": 23.2144, "error": false}
{"timestamp": "2026-12-20T07:30:04.272822+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.2000565528869629, "confidence": 0.7999434471130371, "latency_ms": 23.6438, "error": false}
{"timestamp": "2026-12-20T07:30:04.301642+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 54.24092812065032, "confidence": 0.8887434461876057, "latency_ms": 22.0981, "error": false}
{"timestamp": "2026-12-20T07:30:04.331548+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.1511707603931427, "confidence": 0.8488292396068573, "latency_ms": 23.0787, "error": false}
{"timestamp": "2026-12-20T07:30:04.369059+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 57.172237067596186, "confidence": 0.8887434461876057, "latency_ms": 30.5347, "error": false}
{"timestamp": "2026-12-20T07:30:04.397610+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.1287098079919815, "confidence": 0.8712901920080185, "latency_ms": 22.2124, "error": false}
{"timestamp": "2026-12-20T07:30:04.426593+00:00", "model_version": "884b540473e3", "endpoint": "/predict/eta", "prediction": 48.38046104154495, "confidence": 0.8887434461876057, "latency_ms": 21.6551, "error": false}
{"timestamp": "2026-12-20T07:30:04.457341+00:00", "model_version": "89d400ed1cc3", "endpoint": "/predict/cancel-risk", "prediction": 0.2059982866048813, "confidence": 0.7940017133951187, "latency_ms": 23.6045, "error": false}
Exit code: 0
```
<!-- Monitoring 200 requests-END -->

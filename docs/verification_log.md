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

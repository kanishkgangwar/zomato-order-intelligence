"""Build the final README runbook and audit the actual Git repository without changing history."""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import re
import subprocess
import sys
import pandas as pd
from mlops.responsible_ai import replace_section

REQUIRED = '''README.md requirements.txt Dockerfile .dockerignore .gitignore
 data/generate_data.py data/orders.csv data/restaurants.csv data/customers.csv data/interactions.csv data/tickets.csv data/help_center.json data/golden_set.json data/anomaly_truth.csv data/train.csv data/test.csv data/train_imputed.csv data/test_imputed.csv data/oos_questions.json data/partD_human.csv
 src/cleaning.py src/features.py src/serving.py
 reports/partA_data_audit.md reports/partB_eta_model.md reports/partB_cancel_risk.md reports/partB_neural_challenger.md reports/partC_customer_intelligence.md reports/partD_support_assistant.md reports/partE_serving_and_responsible_ai.md
 experiments/experiment_log.csv experiments/oversight_cost_sweep.csv
 models/eta_pipeline.joblib models/cancel_pipeline.joblib models/cancel_threshold.json models/cancel_mlp.pt
 prompts/triage_zero_shot.txt prompts/triage_few_shot.txt prompts/rag_answer.txt prompts/judge_rubric.txt
 app/main.py app/partD_config.json app/rag.py app/retrieval.py guardrails/input_guard.py guardrails/output_guard.py mlops/pipeline_gates.py mlops/monitoring.py mlops/drift.py mlops/responsible_ai.py tests/api_checks.py tests/partD_checks.py
 scripts/partD_build_index.py scripts/partE_responsible.py scripts/partE_finalize.py
 docs/verification_log.md docs/model_card_eta.md docs/model_card_cancel_risk.md docs/decisions.md'''.split()


def git(*args):
    return subprocess.check_output(['git', *args], text=True, encoding='utf-8', errors='replace').strip()


def choose_scripts():
    groups = [('Part A', 'partA_*.py', 'Cleaned row count, split and statistical audit'),
              ('Part B ETA', 'partB_*eta*.py', 'ETA model validation and evaluation in minutes'),
              ('Part B cancellation', 'partB_*cancel*.py', 'Cancellation classification, threshold costs and explanation'),
              ('Part B neural challenger', 'partB_*neural*.py', 'Epoch metrics and challenger evaluation'),
              ('Part C', 'partC_*.py', 'Clustering, anomaly detection and recommender metrics')]
    selected = []
    for title, pattern, typical in groups:
        paths = sorted(Path('scripts').glob(pattern))
        if not paths and 'neural' in title:
            paths = sorted(set(Path('scripts').glob('partB_*mlp*.py')) | set(Path('scripts').glob('partB_*torch*.py')))
        paths = [p.as_posix() for p in paths if p.is_file()]
        print(f'\n{title}:')
        for i,p in enumerate(paths,1): print(f'  {i}. {p}')
        default = ','.join(str(i) for i in range(1,len(paths)+1))
        raw = input(f'Enter script numbers in actual run order [{default}], or exact scripts/path.py separated by commas: ').strip() or default
        assert raw, f'No script selected for {title}'
        for entry in raw.split(','):
            entry = entry.strip().replace('\\','/')
            chosen = paths[int(entry)-1] if entry.isdigit() and 1 <= int(entry) <= len(paths) else entry
            assert chosen.startswith('scripts/') and Path(chosen).is_file() and chosen.endswith('.py'), f'Invalid command script: {chosen}'
            result = input(f'Actual one-line result for {chosen} (Enter for description: {typical}): ').strip() or typical
            selected.append((f'python {chosen}', result))
    return selected


def document():
    selected = choose_scripts()
    config = json.loads(Path('app/partD_config.json').read_text(encoding='utf-8'))
    log = Path('docs/verification_log.md').read_text(encoding='utf-8')
    local = 'Docker image build could not be executed' in log
    stub = config['stub']
    tfidf = config['embedding'] == 'TF-IDF'
    skip = config['skip']
    docker = 'python scripts/partE_docker_check.py' + (' --local' if local else '')
    entries = [('python data/generate_data.py','Writes the eight deterministic synthetic files.'),*selected,
        ('python scripts/partD_triage.py','Zero/few-shot accuracy, F1 and invalid outputs.'),
        ('python scripts/partD_build_index.py','Indexed policy count and metadata-filtered matches.'),
        ('python scripts/partD_evaluate.py','Retriever ranks, threshold sweep, guardrails and judge scores.'),
        ('python tests/partD_checks.py','Support assistant assertion checks.'),
        ('python scripts/partD_grade.py','Actual mean absolute difference and share within one point.'),
        ('python scripts/partD_document.py','Updates the Part D README section.'),
        ('python scripts/partE_verify.py api','API/offline parity, 422, injection refusal and real exit code.'),
        (docker,'Actual health response and packaging verification.'),
        ('python scripts/partE_verify.py gates','Original PASS and intentionally failed gate exit 1.'),
        ('python scripts/partE_verify.py monitor','200 requests, P50/P95/P99 and 20 sample events.'),
        ('python scripts/partE_drift_report.py','KS/PSI tables and shift assertions.'),
        ('python scripts/partE_document.py' + (' --local' if local else ''),'Updates the Part E serving section.'),
        ('python scripts/partE_responsible.py','City fairness, privacy inventory, model cards and oversight bands.'),
        ('python scripts/partE_finalize.py --audit','Checks required paths and real Git history.')]
    rows = '\n'.join(f'| `{cmd}` | {result.replace("|", "/")} |' for cmd,result in entries)
    settings = '\n'.join(['set PYTHONPATH=.',f'set PARTD_STUB={int(stub)}',f'set PARTD_TFIDF={int(tfidf)}',f'set PARTD_SKIP_RERANK={int(skip)}'])
    body = f'''## Final reproduction guide (Parts A–E)

This fictional, synthetic food-delivery intelligence project estimates ETA, predicts cancellation risk, compares a neural challenger, segments customers, detects abnormal baskets, recommends restaurants and answers policy questions using guarded retrieval. The API serves the saved Part B pipelines and Part D support assistant. `data/` holds generator outputs and the common split; `src/` holds reusable modelling code; `scripts/` runs all stages; `experiments/` records runs; `models/` contains fitted artifacts; `reports/` and `docs/` hold evidence; `app/`, `prompts/`, `guardrails/` and `mlops/` implement serving/support; `tests/` verifies behaviour. Chroma and runtime logs are rebuilt, not committed.

### Environment (Windows CMD, repository root)

Use Python 3.11 or 3.12 matching the training environment and the pinned requirements. Create a virtual environment in a clean clone before running the commands; do not overwrite the existing training environment. Run:

```cmd
python -m venv venv
venv\\Scripts\\activate.bat
python -m pip install -r requirements.txt
python -m pip check
{settings}
```

On Bash, activate with `source venv/bin/activate` and use `export` rather than `set`. Free-path settings from the committed Part D configuration: language model/judge = {'deterministic stub' if stub else 'local Qwen model'}; embedding = {config['embedding']}; reranking = {'hybrid unchanged fallback' if skip else 'local cross-encoder'}; packaging = {'local Uvicorn fallback, see verification log' if local else 'Docker, check actual verification log'}. Explain any fallback reason in the relevant README section and verification log. No API credentials are required by the intended path.

### Full reproduction (run from top to bottom)

Run in a fresh clone, not over the submitted artifacts. Stop on unexpected failures. Training and model downloads can take time. Before grading after Part D evaluation, compare the regenerated eight answers against the committed rating sheet from the original clone; transfer ratings only when answers are identical, otherwise rate the new answers yourself. Recomputed models can differ by package/platform; never change the held-out split to improve a metric.

| Command | Key result printed or written |
|---|---|
{rows}

Use the original committed reports and `docs/verification_log.md` for actual results. The final audit is a file/history check, not an independent proof of every rubric item. In the case of a model gate failure, retain the actual failure and investigate.

### Serve the committed models without retraining

After installing dependencies and rebuilding the index with `python scripts/partD_build_index.py`, run:

```cmd
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` in the browser on the local port 8000, test GET `/health`, then submit valid ETA, cancellation and support requests. `tests/api_checks.py` verifies the saved pipeline predictions before any retraining. Prediction logs and Chroma files are excluded from version control. Only the public repository main branch is submitted; no separate deployment link is needed.
'''
    replace_section('README.md','FINAL RUNBOOK',body)
    print('Final README runbook updated. Review actual A–C command order and output descriptions before committing.')


def audit():
    issues = []
    tracked = set(git('ls-files').splitlines())
    for name in REQUIRED:
        if not Path(name).is_file(): issues.append(f'MISSING {name}')
        elif name not in tracked: issues.append(f'NOT TRACKED {name}')
        elif not Path(name).stat().st_size: issues.append(f'EMPTY {name}')
    for name in ('models/eta_pipeline.joblib','models/cancel_pipeline.joblib','models/cancel_mlp.pt'):
        if Path(name).exists() and Path(name).stat().st_size >= 25_000_000: issues.append(f'MODEL >=25 MB: {name}')
    for name in tracked:
        parts = Path(name).parts
        if any(p in {'venv','.venv','env','__pycache__','chroma_store','logs'} for p in parts) or Path(name).name == '.env':
            issues.append(f'RUNTIME/SECRET FILE TRACKED: {name} (review immediately)')
        if Path(name).suffix.lower() in {'.ipynb','.png','.jpg','.jpeg','.pdf','.mp4','.pptx','.zip'}:
            issues.append(f'DISALLOWED SUBMISSION FORMAT: {name}')
    for pattern in ('partA_*.py','partB_*eta*.py','partB_*cancel*.py','partC_*.py','partD_*.py','partE_*.py'):
        if not list(Path('scripts').glob(pattern)): issues.append(f'NO SCRIPT MATCH: {pattern}')
    if Path('experiments/experiment_log.csv').is_file():
        exp = pd.read_csv('experiments/experiment_log.csv')
        if 'run_id' not in exp or (exp.run_id=='FINAL').sum()!=1 or len(exp)<12: issues.append('ETA experiment log needs >=12 runs and one FINAL')
        for col in ['test_rmse','test_mae','test_r2']:
            if col not in exp: issues.append(f'ETA experiment log missing {col}')
            elif 'run_id' in exp and (exp.loc[exp.run_id!='FINAL',col].notna().any() or exp.loc[exp.run_id=='FINAL',col].isna().any()):
                issues.append(f'ETA experiment log invalid FINAL-only values: {col}')
    if Path('docs/verification_log.md').is_file():
        log=Path('docs/verification_log.md').read_text(encoding='utf-8')
        for title in ('API verification','Docker or local serving verification','Release gates on original data','Deliberately failed release gate','Monitoring 200 requests'):
            match=re.search(r'<!-- '+re.escape(title)+r'-START -->(.*?)<!-- '+re.escape(title)+r'-END -->',log,re.S)
            if not match: issues.append(f'VERIFICATION MISSING: {title}'); continue
            expected=1 if title=='Deliberately failed release gate' else 0
            if 'Docker' not in title and f'Exit code: {expected}' not in match.group(1): issues.append(f'VERIFICATION NEEDS REVIEW: {title}')
            if 'Docker' in title and 'GET /health' not in match.group(1): issues.append('Health evidence missing')
    status=git('status','--porcelain','--untracked-files=no')
    if status: print('Tracked working tree changes (review before submission):\n'+status)
    if git('branch','--show-current') != 'main': issues.append('Not on main')
    ist = timezone(timedelta(hours=5, minutes=30))
    dates, subjects = set(), []
    for line in git('log','main','--format=%aI%x09%s').splitlines():
        when, subject=line.split('\t',1)
        day=datetime.fromisoformat(when).astimezone(ist).date()
        if '2026-12-01' <= day.isoformat() <= '2026-12-20' and len(subject.split())>=5:
            dates.add(day.isoformat()); subjects.append(subject)
    print(f'Qualifying commits: {len(subjects)}; distinct IST dates: {len(dates)}: {", ".join(sorted(dates))}')
    if len(subjects)<12 or len(dates)<8: issues.append('History needs >=12 meaningful five-word commits on >=8 distinct dates in the required window. Do not backdate or fabricate history.')
    for issue in issues: print('REVIEW:',issue)
    print('Audit:', 'PASS (file/history checks only)' if not issues else f'{len(issues)} issue(s) to review')
    return 1 if issues else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--document',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    if args.document: document()
    else: sys.exit(audit())

"""Run real checks and record their actual stdout, stderr and exit codes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

LOG = Path("docs/verification_log.md")


def record_section(title, content):
    LOG.parent.mkdir(exist_ok=True)
    old = LOG.read_text(encoding="utf-8") if LOG.exists() else "# Verification log\n"
    start = f"<!-- {title}-START -->"
    end = f"<!-- {title}-END -->"
    block = start + "\n## " + title + "\n\n" + content + "\n" + end
    if start in old:
        before, remainder = old.split(start, 1)
        old = before + block + remainder.split(end, 1)[1]
    else:
        old = old.rstrip() + "\n\n" + block + "\n"
    LOG.write_text(old, encoding="utf-8")


def run(title, args):
    env = dict(os.environ, PYTHONPATH=".", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, *args]
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    output = completed.stdout + completed.stderr
    print(output, end="", flush=True)
    print("Exit code", completed.returncode)
    record_section(title, "```text\npython " + " ".join(args) + "\n" + output.rstrip() +
                   f"\nExit code: {completed.returncode}\n```")
    return completed.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["api", "gates", "monitor"])
    args = parser.parse_args()
    if args.phase == "api":
        sys.exit(run("API verification", ["tests/api_checks.py"]))
    if args.phase == "gates":
        passed = run("Release gates on original data", ["-m", "mlops.pipeline_gates"])
        failed = run("Deliberately failed release gate", ["-m", "mlops.pipeline_gates", "--fail"])
        sys.exit(0 if passed == 0 and failed == 1 else 1)
    sys.exit(run("Monitoring 200 requests", ["scripts/partE_monitor.py"]))

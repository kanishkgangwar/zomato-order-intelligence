"""Record actual Docker build and run, or the assessment's local Uvicorn alternative."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen
from partE_verify import record_section


def health(port):
    for _ in range(60):
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                result = json.load(response)
                assert result == {"status": "ok"}
                return result
        except OSError:
            time.sleep(1)
    raise RuntimeError("Health endpoint did not start")


def main(local):
    port = 8000
    notes = []
    pyver = f"{sys.version_info.major}.{sys.version_info.minor}"
    if local:
        notes.append("Docker image build could not be executed on this machine. The same API was tested locally using Uvicorn.")
        cmd = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]
        notes.append("Command: python " + " ".join(cmd[1:]))
        p = subprocess.Popen(cmd)
        try:
            notes.append("GET /health: " + json.dumps(health(port)))
        finally:
            p.terminate()
            p.wait(timeout=15)
    else:
        if not shutil.which("docker"):
            raise SystemExit("Docker unavailable. Use --local if you cannot install it.")
        build = ["docker", "build", "--build-arg", f"PYTHON_VERSION={pyver}", "-t", "zomato-intelligence", "."]
        notes.append("Command: " + " ".join(build))
        subprocess.run(build, check=True)
        notes.append("Build exit code: 0")
        run = ["docker", "run", "--rm", "-d", "-p", "127.0.0.1:8000:8000", "zomato-intelligence"]
        notes.append("Command: " + " ".join(run))
        cid = subprocess.check_output(run, text=True).strip()
        try:
            notes.append("GET /health: " + json.dumps(health(port)))
            notes.append("The Chroma store and local model downloads are excluded from the image. Support can return the specified refusal until those resources are provided.")
        finally:
            subprocess.run(["docker", "stop", cid], check=True)
    record_section("Docker or local serving verification", "\n\n".join(notes))
    print("\n".join(notes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    main(parser.parse_args().local)

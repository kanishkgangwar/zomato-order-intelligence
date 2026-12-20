"""Pin direct dependencies using your working environment, avoiding Windows-only freeze entries."""
from importlib.metadata import version, PackageNotFoundError, packages_distributions
from pathlib import Path
import ast
import sys

required = {"numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost",
            "shap", "torch", "joblib", "fastapi", "uvicorn", "pydantic",
            "chromadb", "tabulate"}
optional = {"transformers", "sentence-transformers", "httpx", "httpx2", "rank-bm25",
            "langchain-text-splitters"}
package_map = packages_distributions()
# Pin directly imported dependencies beyond the required list, if installed.
for folder in ("src", "scripts", "app", "mlops", "tests", "guardrails", "data"):
    for file in Path(folder).glob("*.py"):
        tree = ast.parse(file.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [n.name.split(".")[0] for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module.split(".")[0]]
            for module in modules:
                if module not in sys.stdlib_module_names and module not in {"app", "src", "mlops", "scripts", "tests", "guardrails"}:
                    optional.update(package_map.get(module, []))

pins = []
missing = []
for pkg in sorted(required | optional, key=str.casefold):
    try:
        v = version(pkg)
    except PackageNotFoundError:
        if pkg in required:
            missing.append(pkg)
        continue
    if pkg == "torch" and "+cu" in v:
        raise SystemExit("Install the CPU PyTorch wheel for portability before pinning requirements.")
    pins.append(f"{pkg}=={v}")
if missing:
    raise SystemExit("Install missing dependencies first: " + ", ".join(missing))
assert any(p.startswith(("httpx==", "httpx2==")) for p in pins)
Path("requirements.txt").write_text("--extra-index-url https://download.pytorch.org/whl/cpu\n" +
                                    "\n".join(pins) + "\n", encoding="utf-8")
print(f"Pinned {len(pins)} installed direct dependencies")

from pathlib import Path

path = Path(".gitignore")
text = path.read_text(encoding="utf-8") if path.exists() else ""
for pattern in ["__pycache__/", "*.pyc", "venv/", ".venv/", "env/", ".env", "chroma_store/", "logs/"]:
    if pattern not in text.splitlines():
        text = text.rstrip() + "\n" + pattern + "\n"
path.write_text(text.lstrip("\n"), encoding="utf-8")
print("Gitignore checked; previous patterns preserved.")

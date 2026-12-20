"""Append a reproducibility section once, preserving all other README text."""
from pathlib import Path
from app.support_common import read, MODEL
from app.retrieval import RERANK

config = read("app/partD_config.json")
assert "## Human accuracy assessment" in Path("reports/partD_support_assistant.md").read_text(encoding="utf-8")
start, end = "<!-- PARTD-START -->", "<!-- PARTD-END -->"
path = Path("README.md")
text = path.read_text(encoding="utf-8")
if start in text:
    assert end in text
    text = text.split(start)[0].rstrip() + "\n" + text.split(end, 1)[1]
settings = ["set PYTHONPATH=."]
for flag, enabled in [("STUB", config["stub"]), ("TFIDF", config["embedding"] == "TF-IDF"),
                      ("SKIP_RERANK", config["skip"])]:
    settings.append("set PARTD_" + flag + "=" + ("1" if enabled else "0"))
lines = [start, "## Part D — Support assistant", "",
         "Run from the project root in CMD after dataset generation. Keep these settings for the API.",
         "Language model and judge — " + ("deterministic stubs" if config["stub"] else MODEL),
         "Embedding — " + config["embedding"],
         "Reranking — " + ("hybrid unchanged" if config["skip"] else RERANK),
         f"Selected {config['method']} with dense cutoff {config['threshold']:.2f}.", "",
         "    " + "\n    ".join(settings),
         "    python scripts/partD_triage.py",
         "    python scripts/partD_build_index.py",
         "    python scripts/partD_evaluate.py",
         "    python scripts/partD_grade.py", "",
         "Triage prints accuracy and invalid rates. Indexing prints 18 records and refund matches. "
         "Evaluation prints ranks, gate results and progress through 16 questions. "
         "Grading prints the mean absolute difference and share within one point for eight human ratings. "
         "If generated answers change, archive the previous grading sheet outside the project and regrade.",
         "Use app.rag.answer(question) for the API. The persisted Chroma store is rebuilt locally.", end]
path.write_text(text.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
print("Updated the Part D README section.")

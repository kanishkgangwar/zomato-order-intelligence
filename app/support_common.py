"""Local inference helpers. Run from the repository root."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

STUB = os.getenv("PARTD_STUB") == "1"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def template(name):
    return Path("prompts", name + ".txt").read_text(encoding="utf-8")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def table(rows):
    df = pd.DataFrame(rows)
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.5f}"
        return str(v).replace("|", r"\|").replace("\n", " ")
    def line(values):
        return "| " + " | ".join(map(cell, values)) + " |"
    return "\n".join([line(df.columns), line(["---"] * len(df.columns))] +
                     [line(row) for row in df.itertuples(index=False, name=None)])


@lru_cache(maxsize=1)
def llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    return tokenizer, model


def generate(prompt, limit=64):
    import torch
    tokenizer, model = llm()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=limit)
    return tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def report(path, sections):
    Path("reports").mkdir(exist_ok=True)
    Path(path).write_text("\n\n".join(sections) + "\n", encoding="utf-8")

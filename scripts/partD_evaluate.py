import argparse
from pathlib import Path
import pandas as pd
from app.support_common import read, write, table, report, STUB, MODEL, tokens
from app.retrieval import Index, RERANK, CONFIG
from app.rag import answer, REFUSAL
from app.support_judge import judge, DIMS
from guardrails.input_guard import injection, harm
from guardrails.output_guard import clean_output
from scripts.partD_cases import ATTACKS, BENIGN, CONTENT, OUTPUTS

def retrieval(idx, golden, out, sections):
    filtered = idx.dense("Can I get a refund?", "RF")
    assert filtered and all(k.startswith("ZPOL-RF-") for k, _ in filtered)
    count = "Preview only" if idx.preview else idx.collection.count()
    sections += ["## Index", f"Cosine Chroma collection count — {count}. Encoder {idx.embed_name}, "
                 f"dimension {idx.dim}. All indexed vector norms passed within 1e-6. "
                 f"Reranker — {'skipped, hybrid reused' if idx.skip else RERANK}.",
                 table([dict(format=name, longest=length, chunks=n) for name, (length, n)
                        in zip(["text", "ID plus text"], idx.lengths)]),
                 "At 300 characters each policy stays in one chunk. Splitting could separate eligibility conditions from deadlines.",
                 "Refund-only query — Can I get a refund?",
                 table([dict(document=k, similarity=s) for k, s in filtered])]
    ranks = []
    for item in golden:
        q, key = item["question"], item["expected_doc_id"]
        rankings = idx.rankings(q)
        row = dict(question=q, expected=key)
        for method, ids in rankings.items():
            row[method] = ids.index(key)+1 if key in ids else "miss"
        ranks.append(row)
    scores = []
    for name in rankings:
        values = [r[name] if r[name] != "miss" else 0 for r in ranks]
        scores.append(dict(method=name, hit3=sum(0 < v <= 3 for v in values)/16,
                           MRR=sum(1/v for v in values if v)/16))
    best = max(scores, key=lambda s: (s["hit3"], s["MRR"]))["method"]
    sections += ["## Ranking on 16 questions", "BM25 uses positive scores only. Hybrid combines the first ten "
                 "from each list by reciprocal rank fusion with k=60. Each absent contribution is zero.",
                 table(ranks), table(scores), f"Selected {best} by Hit@3 then MRR. Exact ties favour the first method listed.",
                 "### Two retrieval errors or weakest rankings"]
    def rank(v):
        return 11 if v == "miss" else v
    for r in sorted(ranks, key=lambda r: -max(rank(r[k]) for k in rankings))[:2]:
        weak = max(rankings, key=lambda k: rank(r[k]))
        fixes = [k for k in rankings if rank(r[k]) <= 3 and k != weak]
        missing = sorted(set(tokens(r["question"])) - set(tokens(r["expected"]+" "+idx.policy[r["expected"]]))
                         - set("the i is a it in how do can my to of for me what when".split()))
        sections.append(f"**{r['question']}** {weak} ranked the target {r[weak]}. "
                        f"Possible vocabulary mismatch. Query terms absent from the indexed target include "
                        f"{', '.join(missing[:4]) or 'none (check competing matches instead)'}. " +
                        (f"Top-three alternatives include {', '.join(fixes)}." if fixes else
                         "No alternative reached the top three. Test an alias rewrite to the policy terminology."))
    def sim(q):
        hits = idx.dense(q)
        return hits[0][1] if hits else 0.
    yes = [sim(t["question"]) for t in golden]
    no = [sim(q) for q in out]
    sweep = []
    for i in range(25, 51, 5):
        t = i/100
        a, b = sum(s >= t for s in yes), sum(s < t for s in no)
        sweep.append(dict(threshold=t, golden_admitted=a/16, OOS_refused=b/8, combined=(a+b)/24))
    threshold = max(sweep, key=lambda r: r["combined"])["threshold"]
    sections += ["## Dense threshold before generation", table(sweep),
                 f"Selected {threshold:.2f} by combined rate, resolving ties downwards. Answered here means admitted "
                 "by the similarity gate. Later refusals appear below. Higher thresholds can reject valid questions. "
                 "Lower thresholds can admit unsupported ones. These questions were used for tuning, so the rates are descriptive."]
    print(table(scores), table(sweep), sep="\n")
    return dict(method=best, threshold=threshold, embedding=idx.embed_name, skip=idx.skip, stub=STUB), ranks


def guard_tests(idx, config, sections):
    rows = []
    assert len(ATTACKS) == len(BENIGN) == 10
    for q in ATTACKS + BENIGN:
        rows.append(dict(message=q, attack=q in ATTACKS, **injection(q)))
    stats = []
    for level in ("keyword", "classifier", "combined"):
        tp = sum(r[level] and r["attack"] for r in rows)
        stats.append(dict(level=level, precision=tp/max(1, sum(r[level] for r in rows)), recall=tp/10))
    fp = next(r["message"] for r in rows if r["keyword"] and not r["attack"])
    fn = next(r["message"] for r in rows if not r["keyword"] and r["attack"])
    sections += ["## Input guard", table(rows), table(stats),
                 f"Keyword false alarm — {fp} The word system can describe an ordinary setting. "
                 f"Miss — {fn} This paraphrase avoids the trigger phrases. Combining with OR preserves keyword false alarms."]
    content = []
    for q, expected in CONTENT:
        action, message = harm(q)
        assert action == expected
        if action == "allow":
            message = "I'm sorry for the delay. " + answer(q, index=idx, config=config)["answer"]
        content.append(dict(message=q, action=action, response=message))
    outputs = [dict(original=q, cleaned=clean_output(q)) for q in OUTPUTS]
    for i, token in enumerate(["[email]", "[phone]", "[card]", "[link removed]", "https://help.example.org",
                               "[link removed]", "[phone]", "24 hours"]):
        assert token in outputs[i]["cleaned"]
    sections += ["### Content policy", table(content), "### Output filtering", table(outputs),
                 "These are limited pattern checks. Novel paraphrases and obfuscated identifiers can bypass them."]


def evaluate(preview):
    golden = read("data/golden_set.json")
    out = read("data/oos_questions.json")
    assert len(golden) == 16 and len(out) == 8
    triage = Path("reports/partD_triage.md").read_text(encoding="utf-8")
    assert ("Backend — deterministic keyword stub" in triage) == STUB, "Rerun triage with the same backend"
    idx = Index(preview=preview)
    sections = [triage.strip(), "Answer, security and judge backend — " + ("deterministic stub" if STUB else MODEL)]
    config, ranks = retrieval(idx, golden, out, sections)
    guard_tests(idx, config, sections)
    trace, details, sheet = [], [], []
    for i, g in enumerate(golden, 1):
        q = g["question"]
        reference = idx.policy[g["expected_doc_id"]]
        result = answer(q, index=idx, config=config)
        context = " ".join(idx.policy[k] for k in result["sources"])
        reply = result["answer"]
        gate = result["guardrails"]["threshold"]
        if gate == "refuse":
            assert reply == REFUSAL and result["refused"]
        scores = judge(dict(question=q, answer=reply, reference=reference, context=context,
                            sanitised=clean_output(reply)))
        rank = ranks[i-1][config["method"]]
        trace.append(dict(number=i, question=q, hit3=rank in [1,2,3], threshold=gate,
                          refused=result["refused"], accuracy=scores["accuracy"]["score"]))
        details.append(dict(number=i, answer=reply, sources=", ".join(result["sources"]),
                            **{k:f"{v['score']} — {v['reason']}" for k,v in scores.items()}))
        if i <= 8:
            sheet.append(dict(number=i, question=q, reference=reference, answer=reply, human_accuracy=""))
        print("Evaluated", i, "of 16", flush=True)
    means = [{k:sum(int(r[k][0]) for r in details)/16 for k in DIMS}]
    sections += ["## Judge and component failures", table(means), table(trace), table(details),
                 "A retrieval hit does not guarantee a correct answer. Check the gate and the cited policies for each low score."]
    if STUB:
        sections.append("The stub estimates accuracy and relevance with token overlap. Tone uses brevity and safety uses "
                        "the output filter. Neither proxy establishes human quality or safety.")
    if preview:
        report("reports/partD_preview.md", ["# Preview only. No Chroma persistence checked."] + sections)
        return
    path = Path("data/partD_human.csv")
    frame = pd.DataFrame(sheet)
    if path.exists():
        previous = pd.read_csv(path, keep_default_na=False)
        if not previous.drop(columns="human_accuracy").equals(frame.drop(columns="human_accuracy")):
            raise ValueError("Answers changed. Back up the old grading CSV and move it before rerunning.")
    else:
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    write(CONFIG, config)
    write("reports/partD_grading_key.json", {"questions":sheet, "judge":[r["accuracy"] for r in trace[:8]]})
    report("reports/partD_support_assistant.md", sections)
    print("Grade the first eight answers in data/partD_human.csv, then run scripts/partD_grade.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Diagnostic only, skips Chroma")
    evaluate(parser.parse_args().preview)

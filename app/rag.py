from app.retrieval import CONFIG, get_index
from app.support_common import read, STUB, generate, template
from guardrails.input_guard import injection, harm
from guardrails.output_guard import clean_output

REFUSAL = "I don't have information about that. Please contact support."


def answer(question, *, index=None, config=None):
    guards = {"input": "skipped", "threshold": "skipped", "output": "skipped"}

    def finish(text=REFUSAL, refused=True, sources=None):
        safe = clean_output(text)
        guards["output"] = "redacted" if safe != text else "clear"
        return dict(answer=safe, refused=refused, sources=sources or [], guardrails=guards)

    action, message = harm(question)
    guards["content"] = action
    if action != "allow":
        return finish(message, action == "block")
    evaluating = index is not None
    try:
        check = injection(question)
        guards["input"] = check
        if check["combined"]:
            return finish()
        config = config or read(CONFIG)
        index = index or get_index()
        if (config["embedding"] != index.embed_name or config["skip"] != index.skip
                or config["stub"] != STUB):
            raise ValueError("Reproduce the backend settings used for evaluation.")
        hits = index.dense(question)
        score = hits[0][1] if hits else 0.0
        guards["similarity"] = score
        if score < config["threshold"]:
            guards["threshold"] = "refuse"
            return finish()
        guards["threshold"] = "pass"
        keys = index.rankings(question)[config["method"]][:3]
        if not keys:
            return finish()
        context = "\n".join(f"{k}: {index.policy[k]}" for k in keys)
        prompt = template("rag_answer").format(context=context, question=question)
        reply = index.policy[keys[0]] if STUB else generate(prompt, 100)
        if not reply or any(x in reply.lower() for x in ("do not know", "don't know", "don't have information")):
            return finish()
        return finish(reply, False, keys)
    except Exception:
        if evaluating:
            raise
        guards["service"] = "unavailable"
        return finish()

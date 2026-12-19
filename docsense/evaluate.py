"""Score retrieval and answers against a set of questions with known sources."""
from .answer import UNKNOWN, answer


def evaluate(index, cases, k=3, model=None):
    hits1 = hitsk = correct = refused = 0
    reciprocal = 0.0
    failures = []
    answerable = [c for c in cases if c.get("source")]
    unanswerable = [c for c in cases if not c.get("source")]
    for case in answerable:
        ranked = [c.source for c in index.search(case["question"], k)]
        rank = ranked.index(case["source"]) + 1 if case["source"] in ranked else 0
        hits1 += rank == 1
        hitsk += rank > 0
        reciprocal += 1 / rank if rank else 0
        result = answer(index, case["question"], model)
        if case["expect"].lower() in result["answer"].lower():
            correct += 1
        else:
            failures.append((case["question"], result["answer"]))
    for case in unanswerable:
        result = answer(index, case["question"], model)
        if result["answer"] == UNKNOWN:
            refused += 1
        else:
            failures.append((case["question"], result["answer"]))
    n = len(answerable) or 1
    return {
        "questions": len(cases),
        "hit@1": hits1 / n,
        f"hit@{k}": hitsk / n,
        "mrr": reciprocal / n,
        "answer_accuracy": correct / n,
        "refusal_accuracy": refused / len(unanswerable) if unanswerable else None,
        "failures": failures,
    }

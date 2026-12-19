"""Turn retrieved chunks into a cited answer, or admit there is none."""
import json
import re
import urllib.request

from .index import words

UNKNOWN = "I could not find that in these documents."
THRESHOLD = 0.3


def citation(chunk):
    return f"{chunk.source}:{chunk.line}"


def extractive(index, question, chunks):
    """Quote the sentences that share the most informative words with the question."""
    query = set(words(question))
    scored = []
    for rank, chunk in enumerate(chunks):
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            overlap = query & set(words(sentence))
            score = sum(index.idf(t) for t in overlap) + 0.5 * index.coverage(question, chunk) / (rank + 1)
            scored.append((score, -rank, sentence, chunk))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    best = scored[0]
    picked = [best] + [s for s in scored[1:2] if s[0] > 0.8 * best[0]]
    return " ".join(f"{s[2]} [{citation(s[3])}]" for s in picked), [s[3] for s in picked]


def ollama(question, chunks, model, url="http://127.0.0.1:11434/api/generate"):
    """Optional: let a local model phrase the answer from the sources."""
    sources = "\n".join(f"[{citation(c)}] {c.heading}: {c.text}" for c in chunks)
    prompt = (f"Answer using only these sources and cite them in brackets. "
              f"If they do not contain the answer, reply exactly: {UNKNOWN}\n\n"
              f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:")
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(url, body, {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["response"].strip()


def answer(index, question, model=None, **options):
    chunks = index.search(question)
    if not chunks or max(index.coverage(question, c) for c in chunks) < THRESHOLD:
        return {"answer": UNKNOWN, "sources": []}
    if model:
        text, used = ollama(question, chunks, model, **options), chunks
    else:
        text, used = extractive(index, question, chunks)
    sources = {citation(c): {"cite": citation(c), "heading": c.heading, "text": c.text} for c in used}
    return {"answer": text, "sources": list(sources.values())}

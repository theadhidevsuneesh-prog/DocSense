# DocSense

Ask questions about your own documents and get answers with citations, plus an evaluation command that scores how good the answers are. Standard library only; works offline.

![DocSense](docs/screenshot.png)

## Use it

Needs Python 3.10 or newer.

```sh
python -m docsense serve sample_docs                       # http://localhost:3000
python -m docsense ask sample_docs "How long must passwords be?"
python -m docsense eval sample_docs eval/cases.json
python -m unittest discover -v
```

Point it at any folder of `.md` or `.txt` files.

## How it works

1. Documents are split on headings and paragraphs, keeping line numbers for citations.
2. Two rankings, BM25 over words and cosine similarity over character trigrams, are merged with reciprocal rank fusion.
3. The answer quotes the best-matching sentences. If too few of the question's informative words appear, it says it does not know.

With [Ollama](https://ollama.com) installed, `--model <name>` lets a local model phrase the answer from the retrieved passages. That path is tested against a stand-in server, not a real model.

## Evaluation

`eval/cases.json` holds 12 answerable and 3 unanswerable questions about the sample documents. All currently pass (hit@1, answer and refusal accuracy of 1.00).

Treat that as a regression check, **not** as a measure of real-world accuracy: the set is tiny, and the questions were written alongside the documents and share much of their wording. Write cases for your own documents to get a meaningful score.

## Limits

Matching is by words, not meaning, so a question phrased with synonyms can be missed. English only. The index lives in memory and is rebuilt on each start. The sample documents describe a made-up company.

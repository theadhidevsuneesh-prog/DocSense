"""Chunking and hybrid retrieval: BM25 over words plus character-trigram similarity."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("""a an and are as at be before by can do does for from get has have how i if in into is it its
many may me much my of on or our should so that the their them then there these they this to was we what when
where which who will with would you your""".split())


def stem(word):
    """A deliberately light stemmer: plurals and common verb endings."""
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)] + replacement
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def words(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def trigrams(terms):
    grams = Counter()
    for term in terms:
        padded = f" {term} "
        grams.update(padded[i:i + 3] for i in range(len(padded) - 2))
    return grams


def cosine(a, b):
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


@dataclass
class Chunk:
    source: str
    line: int
    heading: str
    text: str


def chunk_document(source, text, max_chars=700):
    """Split on headings and blank lines, keeping the line number for citations."""
    chunks, heading, buffer, start = [], "", [], 0

    def flush():
        if buffer:
            chunks.append(Chunk(source, start, heading, " ".join(buffer)))
            buffer.clear()

    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith("#"):
            flush()
            heading = line.lstrip("# ")
        elif not line:
            flush()
        else:
            if buffer and sum(map(len, buffer)) + len(line) > max_chars:
                flush()
            if not buffer:
                start = number
            buffer.append(line)
    flush()
    return chunks


class Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.terms = [words(f"{c.heading} {c.text}") for c in chunks]
        self.counts = [Counter(t) for t in self.terms]
        self.grams = [trigrams(t) for t in self.terms]
        self.average = sum(map(len, self.terms)) / len(chunks) if chunks else 0
        self.document_frequency = Counter(term for c in self.counts for term in c)

    @classmethod
    def from_folder(cls, folder):
        root = Path(folder)
        if not root.is_dir():
            raise ValueError(f"not a folder: {folder}")
        chunks = []
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() in (".md", ".txt") and path.is_file():
                chunks += chunk_document(path.relative_to(root).as_posix(),
                                         path.read_text(encoding="utf-8", errors="replace"))
        return cls(chunks)

    def idf(self, term):
        n = self.document_frequency[term]
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def bm25(self, query, i, k1=1.5, b=0.75):
        length = len(self.terms[i])
        return sum(self.idf(t) * self.counts[i][t] * (k1 + 1)
                   / (self.counts[i][t] + k1 * (1 - b + b * length / self.average))
                   for t in query if t in self.counts[i])

    def search(self, question, k=3):
        """Merge the two rankings with reciprocal rank fusion."""
        query = words(question)
        grams = trigrams(query)
        scores = Counter()
        for ranking in ([self.bm25(query, i) for i in range(len(self.chunks))],
                        [cosine(grams, g) for g in self.grams]):
            order = sorted(range(len(ranking)), key=lambda i: -ranking[i])
            for rank, i in enumerate(order):
                if ranking[i] > 0:
                    scores[i] += 1 / (10 + rank)
        return [self.chunks[i] for i, _ in scores.most_common(k)]

    def coverage(self, question, chunk):
        """Share of the question's informative words found in a chunk (rare words weigh more)."""
        query = set(words(question))
        found = set(words(f"{chunk.heading} {chunk.text}"))
        total = sum(self.idf(t) for t in query)
        return sum(self.idf(t) for t in query & found) / total if total else 0.0

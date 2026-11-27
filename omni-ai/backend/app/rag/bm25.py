"""BM25 keyword ranking, from scratch (the classic algorithm behind Elasticsearch/Lucene).

score(q, d) = sum over query terms t of  IDF(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avg|d|))
- IDF  : rare words matter more
- tf   : word frequency in the chunk, with diminishing returns (k1)
- |d|  : long chunks are penalised (b)
"""
import math
import re
from collections import Counter

STOPWORDS = set(
    "a an the and or of to in on for with is are was were be been it this that these those as at by from "
    "what which who how when where why do does did can could should would i you he she we they my your our".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            out.append(s)
        return out

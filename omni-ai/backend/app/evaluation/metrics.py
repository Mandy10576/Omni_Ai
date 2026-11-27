"""Retrieval metrics. For each question you tell us what a good result looks like:
    relevant_keywords  : words/phrases that a useful chunk must contain  (e.g. "30 days")
    relevant_filenames : files that should be retrieved                  (optional)

A retrieved chunk is RELEVANT if it contains any keyword or comes from a listed file.
- Precision@k : of the k chunks we returned, how many were relevant?        (noise level)
- Recall@k    : of all the things we hoped to find (keywords/files), how many did we find? (coverage)
- Hit@k       : did we find at least one relevant chunk?
- MRR         : 1 / rank of the first relevant chunk (rewards putting it at the top)
"""
from statistics import mean


def _relevant(text: str, filename: str | None, item: dict) -> bool:
    t = text.lower()
    kws = [k.lower() for k in item.get("relevant_keywords", [])]
    files = [f.lower() for f in item.get("relevant_filenames", [])]
    return any(k in t for k in kws) or (filename is not None and filename.lower() in files)


def score_retrieval(hits: list[dict], item: dict, k: int) -> dict:
    """hits: [{'text':..., 'filename':...}] in ranked order."""
    top = hits[:k]
    flags = [_relevant(h["text"], h.get("filename"), item) for h in top]
    kws = [x.lower() for x in item.get("relevant_keywords", [])]
    files = [x.lower() for x in item.get("relevant_filenames", [])]
    targets = len(kws) + len(files)
    found = sum(any(kw in h["text"].lower() for h in top) for kw in kws)
    found += sum(any((h.get("filename") or "").lower() == f for h in top) for f in files)
    first = next((i for i, f in enumerate(flags, 1) if f), None)
    return {
        "precision": round(sum(flags) / len(top), 3) if top else 0.0,
        "recall": round(found / targets, 3) if targets else 0.0,
        "hit": 1.0 if any(flags) else 0.0,
        "mrr": round(1 / first, 3) if first else 0.0,
    }


def aggregate(rows: list[dict], keys=("precision", "recall", "hit", "mrr", "latency_ms")) -> dict:
    return {k: round(mean(r[k] for r in rows), 3) for k in keys if rows and k in rows[0]}

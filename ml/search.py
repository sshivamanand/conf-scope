"""Find the papers most similar to a draft.

    .venv/bin/python search.py --title "..." --abstract "..." [-k 10] [--json]

Blends SPECTER2 and TF-IDF rankings, which beat either alone on every
overall measure in eval_search.py. All vectors are compared directly: at this size that takes
milliseconds, so no approximate index is needed.
"""
import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from corpus import norm, squash
from encoder import Encoder

INDEX = Path(__file__).parent / "data/index"


# Of 60 indexed papers sampled, 99% had a top match above 0.919. An off-topic
# paper (wheat farming) peaked at 0.869.
WEAK_MATCH = 0.90


def is_weak(results):
    return max((p["specter2"] for p in results), default=0) < WEAK_MATCH


class Searcher:
    def __init__(self):
        with gzip.open(INDEX / "papers.json.gz", "rt", encoding="utf-8") as fh:
            self.papers = json.load(fh)
        self.vectors = np.load(INDEX / "embeddings.npy").astype(np.float32)
        self.vectorizer, self.matrix = joblib.load(INDEX / "tfidf.joblib")
        if not len(self.papers) == len(self.vectors) == self.matrix.shape[0]:
            raise RuntimeError("Index files do not match. Rerun build_index.py.")
        self.keys = np.array([norm(p["title"]) for p in self.papers])
        self.encoder = Encoder()

    def search(self, title, abstract, k=10):
        title, abstract = squash(title), squash(abstract)
        if not title or not abstract:
            raise ValueError("Both a title and an abstract are needed.")
        dense = self.vectors @ self.encoder.encode([(title, abstract)])[0]
        sparse = (self.matrix @ self.vectorizer.transform([f"{title} {abstract}"]).T).toarray().ravel()
        own = self.keys == norm(title)  # the draft itself, if already published
        fused = np.zeros(len(self.papers))
        for sims in (dense, sparse):
            order = np.argsort(-np.where(own, -np.inf, sims), kind="stable")
            fused[order] += 1 / (61 + np.arange(len(order)))
        fused[own] = -1

        found, seen = [], set()
        for i in np.argsort(-fused, kind="stable"):
            if len(found) == k or fused[i] < 0:
                break
            if self.keys[i] in seen:  # same paper submitted in several years
                continue
            seen.add(self.keys[i])
            found.append({**self.papers[i], "specter2": round(float(dense[i]), 3), "tfidf": round(float(sparse[i]), 3)})
        return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title", required=True)
    ap.add_argument("--abstract", required=True)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    results = Searcher().search(args.title, args.abstract, args.k)
    if args.json:
        print(json.dumps({"weak_match": is_weak(results), "results": results}, indent=2))
        return
    if is_weak(results):
        print("No close match: this draft looks outside the NLP and machine learning papers indexed here.\n")
    for n, p in enumerate(results, 1):
        print(f"{n:2}. {p['title']}\n    {p['venue'].upper()} {p['year']} | {p['outcome']} | {p['url']}")


if __name__ == "__main__":
    main()

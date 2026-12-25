"""Build the search index in data/index. Safe to stop and rerun: finished
embedding parts are reused."""
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import corpus
from encoder import ADAPTER, BASE, Encoder

OUT = Path(__file__).parent / "data/index"
PART = 4000


def main():
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    rows = corpus.load()
    print(f"{len(rows)} papers", flush=True)

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english", dtype=np.float32)
    matrix = vec.fit_transform(f"{r['title']} {r['abstract']}" for r in rows)
    joblib.dump((vec, matrix), OUT / "tfidf.joblib", compress=1)

    enc, done = None, []
    for start in range(0, len(rows), PART):
        papers = [(r["title"], r["abstract"]) for r in rows[start : start + PART]]
        # Named by content, so changed papers or models are never mixed up.
        key = hashlib.sha256(json.dumps([BASE, ADAPTER, papers]).encode()).hexdigest()[:16]
        path = parts / f"{key}.npy"
        if not path.exists():
            enc = enc or Encoder()
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, enc.encode(papers).astype(np.float16))
            tmp.rename(path)
        done.append(np.load(path))
        print(f"{min(start + PART, len(rows))}/{len(rows)}", flush=True)
    np.save(OUT / "embeddings.npy", np.concatenate(done))
    with gzip.open(OUT / "papers.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print("index ready", flush=True)


if __name__ == "__main__":
    main()

"""Venue-fit baseline: TF-IDF + logistic regression, split by year.

Train on 2016-2023, choose alpha on 2024, refit on 2016-2024, test on 2025-2026.
Findings is excluded: it is an overflow track, not a venue authors target.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from textprep import clean

ROOT = Path(__file__).parent


def load():
    with gzip.open(ROOT / "data/interim/acl.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["year"]) >= 2016 and r["venue"] != "findings"]
    text = np.array([clean(r["title"], r["abstract"]) for r in rows], dtype=object)
    return text, np.array([r["venue"] for r in rows]), np.array([int(r["year"]) for r in rows])


def build(alpha):
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=50_000, stop_words="english"),
        LogisticRegression(alpha=alpha, max_iter=300),
    )


def ece(y, p, classes, bins=10):
    """Expected calibration error of the top prediction."""
    conf, hit = p.max(1), classes[p.argmax(1)] == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return sum((which == b).mean() * abs(conf[which == b].mean() - hit[which == b].mean()) for b in set(which))


def score(model, x, y):
    p, classes = model.predict_proba(x), model.classes_
    pred = classes[p.argmax(1)]
    top3 = classes[np.argsort(-p, 1)[:, :3]]
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "top3": float((top3 == y[:, None]).any(1).mean()),
        "log_loss": log_loss(y, p, labels=classes),
        "ece": float(ece(y, p, classes)),
    }


def main():
    x, y, year = load()
    train, val, test = year <= 2023, year == 2024, year >= 2025
    alphas = (1, 3, 10, 30, 100)
    scores = Parallel(n_jobs=3)(
        delayed(lambda a: score(build(a).fit(x[train], y[train]), x[val], y[val]))(a) for a in alphas
    )
    for a, s in zip(alphas, scores):
        print(f"alpha={a}: 2024 log loss {s['log_loss']:.3f}")
    best = alphas[int(np.argmin([s["log_loss"] for s in scores]))]

    final = build(best).fit(x[~test], y[~test])
    prior = DummyClassifier(strategy="prior").fit(x[~test], y[~test])
    # Same model under a random split, to show how much that flatters it.
    a, b = train_test_split(np.arange(len(y)), test_size=float(test.mean()), random_state=42, stratify=y)
    results = {
        "alpha": best,
        "class_prior": score(prior, x[test], y[test]),
        "tfidf_logreg": score(final, x[test], y[test]),
        "tfidf_logreg_random_split": score(build(best).fit(x[a], y[a]), x[b], y[b]),
    }
    for name in ("class_prior", "tfidf_logreg", "tfidf_logreg_random_split"):
        print(name, {k: round(v, 3) for k, v in results[name].items()})
    print(classification_report(y[test], final.predict(x[test]), zero_division=0))

    out = ROOT / "results/venue_baseline.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

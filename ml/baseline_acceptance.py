"""ICLR acceptance baseline: TF-IDF + logistic regression, split by year.

Train on 2018-2023, choose alpha on 2024, refit on 2018-2024, test on 2025.
Input: data/raw/openreview/train-00000-of-00001.parquet from
https://huggingface.co/datasets/ulab-ai/ResearchArcade-openreview-papers
"""
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from textprep import RELEASE_RE, clean, drop_release_sentences

ROOT = Path(__file__).parent
SRC = ROOT / "data/raw/openreview/train-00000-of-00001.parquet"
ALPHAS = (0.3, 1, 3, 10, 30)


def load():
    """ICLR 2018-2025 papers with a clear reviewed accept or reject."""
    rows = []
    for r in pq.read_table(SRC).to_pylist():
        year = int(re.search(r"\d{4}", r["venue"]).group())
        decision = r["paper_decision"] or ""
        if not r["venue"].startswith("ICLR") or year < 2018 or not decision:
            continue
        if re.search("workshop|desk", decision, re.I) or len(r["abstract"] or "") < 200 or not r["title"]:
            continue
        rows.append((year, int("reject" not in decision.lower()), r["title"], r["abstract"]))
    # A resubmitted paper keeps only its latest year, so no title is in both
    # training and test.
    latest = {}
    for row in sorted(rows, key=lambda r: r[0]):
        latest[re.sub(r"\W+", "", row[2].lower())] = row
    print(f"{len(rows)} labelled papers, {len(rows) - len(latest)} earlier resubmissions removed")
    return list(latest.values())


def tfidf(alpha):
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=50_000, stop_words="english"),
        LogisticRegression(alpha=alpha, max_iter=300),
    )


def numeric(alpha):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha))


def ece(y, p, bins=10):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(p[which == b].mean() - y[which == b].mean()) for b in set(which)))


def score(y, p):
    rng = np.random.default_rng(0)
    boots = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
    top = np.argsort(-p)[: len(y) // 10]
    return {
        "auroc": roc_auc_score(y, p),
        "auroc_95ci": [float(q) for q in np.quantile(boots, [0.025, 0.975])],
        "average_precision": average_precision_score(y, p),
        "accuracy": accuracy_score(y, p >= 0.5),
        "log_loss": log_loss(y, p),
        "ece": ece(y, p),
        "accept_rate_top_10pct": float(y[top].mean()),
    }


def run(name, make, x, y, year):
    train, val, test = year <= 2023, year == 2024, year == 2025
    losses = [log_loss(y[val], make(a).fit(x[train], y[train]).predict_proba(x[val])[:, 1]) for a in ALPHAS]
    alpha = ALPHAS[int(np.argmin(losses))]
    model = make(alpha).fit(x[~test], y[~test])
    result = {"alpha": alpha, **score(y[test], model.predict_proba(x[test])[:, 1])}
    words = None
    if make is tfidf:
        names, w = model[0].get_feature_names_out(), model[1].coef_[0]
        order = np.argsort(w)
        words = {"accept": list(names[order[::-1][:25]]), "reject": list(names[order[:25]])}
    return name, result, words


def main():
    rows = load()
    year, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    as_text = lambda it: np.array(list(it), dtype=object)
    stripped = [drop_release_sentences(a) for *_, a in rows]
    variants = {
        "release_mention_only": (numeric, np.array([[float(bool(RELEASE_RE.search(r[3])))] for r in rows])),
        "length_only": (numeric, np.array([[len(r[2]), len(s)] for r, s in zip(rows, stripped)], dtype=float)),
        "title_only": (tfidf, as_text(clean(r[2], "") for r in rows)),
        "leaky_raw_text": (tfidf, as_text(f"{r[2]}. {r[3]}" for r in rows)),
        "clean_text": (tfidf, as_text(clean(r[2], s) for r, s in zip(rows, stripped))),
    }
    done = Parallel(n_jobs=4)(delayed(run)(n, m, x, y, year) for n, (m, x) in variants.items())

    test = year == 2025
    base = float(y[~test].mean())
    results = {
        "papers_by_year": {str(v): [int((year == v).sum()), round(float(y[year == v].mean()), 3)] for v in sorted(set(year))},
        "constant": {"accuracy": float(max(y[test].mean(), 1 - y[test].mean())), "log_loss": log_loss(y[test], np.full(test.sum(), base))},
        **{n: r for n, r, _ in done},
    }
    print(json.dumps(results["papers_by_year"]), results["constant"])
    for n, r, words in done:
        print(f"{n:21}", {k: np.round(v, 3).tolist() for k, v in r.items()})
        if n in ("clean_text", "leaky_raw_text"):
            print("   accept:", ", ".join(words["accept"]), "\n   reject:", ", ".join(words["reject"]))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/acceptance_baseline.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

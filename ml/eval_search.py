"""Compare SPECTER2 with TF-IDF for finding similar papers.

workshop: papers from 2024+ should retrieve pre-2024 papers of the same
          specialist workshop topic. Workshop names and years are masked.
citation: 2016-17 papers from server/data should retrieve the indexed papers
          they cite. SPECTER2 was trained on citation links, so this test may
          favour it; the workshop test does not have that problem.
"""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import corpus
from encoder import Encoder
from parse_acl import FIELD, SRC, unlatex
from textprep import clean

ROOT = Path(__file__).parent
TOPICS = {
    "biomedical": "bionlp clinicalnlp cl4health", "translation": "wmt wat loresmt", "dialogue": "sigdial",
    "education": "bea", "interpretability": "blackboxnlp", "arabic": "arabicnlp wanlp osact", "legal": "nllp",
    "finance": "finnlp", "online abuse": "woah", "scholarly documents": "sdp", "argument mining": "argmining",
    "morphology": "sigmorphon", "fact checking": "fever", "gender bias": "gebnlp", "multiword": "mwe",
    "indigenous languages": "americasnlp", "cognitive modeling": "cmcl", "mental health": "clpsych",
    "sign language": "signlang", "dialects": "vardial", "ancient languages": "lt4hala", "generation": "inlg gem",
}
SERIES = {s: topic for topic, names in TOPICS.items() for s in names.split()}
NAMES = re.compile(r"\b(" + "|".join(SERIES) + r"|sig\w+|semeval)\b[-' ]*\d*", re.I)


def workshop_papers():
    rows = []
    for entry in re.split(r"^@", gzip.open(SRC, "rt", encoding="utf-8").read(), flags=re.M)[1:]:
        f = dict(FIELD.findall(entry))
        m = re.fullmatch(r"(\d{4})\.([a-z0-9]+)-[a-z0-9]+\.(\d+)", f.get("url", "").rstrip("/").rsplit("/", 1)[-1])
        if m and m[2] in SERIES and int(m[1]) >= 2020 and int(m[3]) and f.get("title") and len(f.get("abstract", "")) > 200:
            mask = lambda s: NAMES.sub(" ", clean(unlatex(s), ""))
            rows.append((SERIES[m[2]], int(m[1]), mask(f["title"]), mask(f["abstract"])))
    return rows


def citation_queries(index):
    """(title, abstract, year, set of index positions it cites)"""
    where = {corpus.norm(r["title"]): i for i, r in enumerate(index)}
    out = []
    for folder in ("acl", "conll", "iclr"):
        for path in sorted((ROOT.parent / "server/data" / folder).glob("*.json")):
            md = json.loads(path.read_text())["metadata"]
            title = corpus.squash(md.get("title"))
            refs = {where[t] for t in {corpus.norm(x.get("title")) for x in md.get("references") or []} if t in where}
            refs -= {where.get(corpus.norm(title))}
            if title and md.get("abstractText") and len(refs) >= 2:
                out.append((title, corpus.squash(md["abstractText"]), refs))
    return out


def rrf(*sims, k=60):
    """Reciprocal rank fusion of several similarity matrices."""
    return sum(1 / (k + 1 + np.argsort(np.argsort(-s, axis=1), axis=1)) for s in sims)


def tfidf_sims(queries, pool):
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
    p = vec.fit_transform([f"{t} {a}" for t, a in pool])
    return (vec.transform([f"{t} {a}" for t, a in queries]) @ p.T).toarray()


def compare(name, tf, sp, metrics, groups=None):
    """metrics: {label: f(similarity) -> one value per query}"""
    rng, result = np.random.default_rng(0), {"queries": len(tf)}
    for label, f in metrics.items():
        per = {"tfidf": f(tf), "specter2": f(sp), "hybrid": f(rrf(tf, sp))}
        result[label] = {m: float(v.mean()) for m, v in per.items()}
        idx = rng.integers(0, len(tf), (2000, len(tf)))
        for m in ("specter2", "hybrid"):
            result[label][f"{m}_gain_95ci"] = [float(q) for q in np.quantile((per[m] - per["tfidf"])[idx].mean(1), [0.025, 0.975])]
        print(name, label, json.dumps(result[label], default=float))
        if groups is not None and label == "precision@10":
            result["by_topic"] = {g: {m: round(float(v[groups == g].mean()), 3) for m, v in per.items()} for g in sorted(set(groups))}
            for g, row in result["by_topic"].items():
                print(f"   {g:22}{(groups == g).sum():4}", row)
    return result


def main():
    enc, results = Encoder(), {}

    rows = workshop_papers()
    pool = [r for r in rows if r[1] < 2024]
    sizes = Counter(r[0] for r in pool)
    rng = np.random.default_rng(0)
    queries = [r for r in rows if r[1] >= 2024 and sizes[r[0]] >= 20]
    keep = []
    for topic in sizes:  # at most 30 queries per topic, so big workshops do not dominate
        mine = [i for i, r in enumerate(queries) if r[0] == topic]
        keep += list(rng.permutation(mine)[:30])
    queries = [queries[int(i)] for i in keep]
    print(f"workshop: {len(queries)} queries, {len(pool)} candidates")
    q, p = [r[2:] for r in queries], [r[2:] for r in pool]
    same = np.array([r[0] for r in queries])[:, None] == np.array([r[0] for r in pool])
    hits = lambda s, k: np.take_along_axis(same, np.argsort(-s, axis=1)[:, :k], axis=1).mean(1)
    results["workshop"] = compare(
        "workshop", tfidf_sims(q, p), enc.encode(q) @ enc.encode(p).T,
        {"precision@10": lambda s: hits(s, 10), "precision@1": lambda s: hits(s, 1)},
        np.array([r[0] for r in queries]),
    )

    index = [r for r in corpus.load() if r["year"] <= 2017]
    cq = citation_queries(index)
    print(f"citation: {len(cq)} queries, {len(index)} candidates")
    q, p = [c[:2] for c in cq], [(r["title"], r["abstract"]) for r in index]
    own = [[i for i, r in enumerate(index) if corpus.norm(r["title"]) == corpus.norm(c[0])] for c in cq]

    def ranks(s):
        s = s.copy()
        for i, mine in enumerate(own):
            s[i, mine] = -np.inf  # a paper must not retrieve itself
        return np.argsort(np.argsort(-s, axis=1), axis=1)

    recall = lambda s, k: np.array([np.mean([r[j] < k for j in c[2]]) for r, c in zip(ranks(s), cq)])
    results["citation"] = compare(
        "citation", tfidf_sims(q, p), enc.encode(q) @ enc.encode(p).T,
        {"recall@10": lambda s: recall(s, 10), "recall@50": lambda s: recall(s, 50)},
    )
    (ROOT / "results/search_eval.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

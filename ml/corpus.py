"""The searchable papers: ACL Anthology main venues plus ICLR submissions."""
import csv
import gzip
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).parent
ICLR = ROOT / "data/raw/openreview/train-00000-of-00001.parquet"


def norm(title):
    return re.sub(r"\W+", "", (title or "").lower())


def squash(text):
    return re.sub(r"\s+", " ", text or "").strip()


def outcome(decision):
    if not decision:
        return "unknown"
    d = decision.lower()
    if "desk" in d:
        return "desk rejected"
    if "reject" in d:
        return "rejected"
    return "workshop invite" if "workshop" in d else "accepted"


def load():
    """Rows with id, venue, year, title, abstract, outcome, url."""
    rows = []
    with gzip.open(ROOT / "data/interim/acl.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({**r, "year": int(r["year"]), "outcome": "accepted", "url": f"https://aclanthology.org/{r['id']}/"})
    for r in pq.read_table(ICLR).to_pylist():
        if r["venue"].startswith("ICLR") and r["title"] and len(r["abstract"] or "") >= 200:
            pid = r["paper_openreview_id"]
            rows.append({
                "id": pid, "venue": "iclr", "year": int(re.search(r"\d{4}", r["venue"]).group()),
                "title": squash(r["title"]), "abstract": squash(r["abstract"]),
                "outcome": outcome(r["paper_decision"]), "url": f"https://openreview.net/forum?id={pid}",
            })
    return rows

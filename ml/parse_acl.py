"""Parse the ACL Anthology bibliography into one row per main-venue paper.

Input : data/raw/acl/anthology+abstracts.bib.gz
        (https://aclanthology.org/anthology+abstracts.bib.gz)
Output: data/interim/acl.csv.gz  (id, venue, year, title, abstract)

The Anthology only lists accepted papers, so this data supports venue fit,
never acceptance prediction.
"""
import collections
import csv
import gzip
import re
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "data/raw/acl/anthology+abstracts.bib.gz"
OUT = ROOT / "data/interim/acl.csv.gz"

VENUES = {"acl", "emnlp", "naacl", "eacl", "aacl", "conll", "coling", "tacl", "findings"}
# Pre-2020 ids look like P19-1001: the letter is the venue.
OLD_VENUES = {"P": "acl", "D": "emnlp", "N": "naacl", "E": "eacl", "K": "conll", "C": "coling", "Q": "tacl"}
# Demo, tutorial, student and industry volumes are not main-track papers.
MAIN_VOLUMES = {"long", "short", "main", "1", "2"}
FINDINGS_VOLUMES = {"acl", "emnlp", "naacl", "eacl"}

FIELD = re.compile(r'^    (title|abstract|url|year|booktitle) = "(.*?)",?$', re.M | re.S)


def unlatex(text):
    text = re.sub(r"\\[a-zA-Z]+\s*", " ", text)
    text = re.sub(r"\\.", "", text)
    return re.sub(r"\s+", " ", text.replace("{", "").replace("}", "")).strip()


def classify(paper_id, booktitle):
    """Return the venue for a main-track paper, or None."""
    new = re.fullmatch(r"(\d{4})\.([a-z0-9]+)-([a-z0-9]+)\.(\d+)", paper_id)
    if new:
        venue, volume, number = new.group(2), new.group(3), int(new.group(4))
        if venue not in VENUES or number == 0:
            return None
        allowed = FINDINGS_VOLUMES if venue == "findings" else MAIN_VOLUMES
        return venue if volume in allowed else None
    old = re.fullmatch(r"([A-Z])(\d\d)-(\d)(\d{3})", paper_id)
    if old and old.group(1) in OLD_VENUES and int(old.group(4)) != 0:
        if re.search(r"workshop|tutorial|demonstration|student|industry|shared task", booktitle, re.I):
            return None
        return OLD_VENUES[old.group(1)]
    return None


def main():
    raw = gzip.open(SRC, "rt", encoding="utf-8").read()
    entries = re.split(r"^@", raw, flags=re.M)[1:]
    rows, seen, dropped = [], set(), collections.Counter()
    for entry in entries:
        if not entry.startswith(("inproceedings", "article")):
            continue
        f = dict(FIELD.findall(entry))
        paper_id = f.get("url", "").rstrip("/").rsplit("/", 1)[-1]
        venue = classify(paper_id, f.get("booktitle", ""))
        if not venue:
            continue
        title, abstract = unlatex(f.get("title", "")), unlatex(f.get("abstract", ""))
        if not title or len(abstract) < 200:
            dropped["missing or short abstract"] += 1
        elif paper_id in seen:
            dropped["duplicate id"] += 1
        else:
            seen.add(paper_id)
            rows.append((paper_id, venue, int(f["year"]), title, abstract))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "venue", "year", "title", "abstract"])
        writer.writerows(rows)

    print(f"{len(entries)} entries -> {len(rows)} papers; dropped {dict(dropped)}")
    table = collections.Counter((r[1], r[2]) for r in rows)
    years = sorted({y for _, y in table if y >= 2016})
    print("venue    " + " ".join(f"{y:>5}" for y in years) + "  older")
    for venue in sorted(VENUES):
        older = sum(n for (v, y), n in table.items() if v == venue and y < 2016)
        print(f"{venue:9}" + " ".join(f"{table[venue, y]:>5}" for y in years) + f"  {older:>5}")


if __name__ == "__main__":
    main()

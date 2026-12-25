"""Check server/pdf_text.py against ACL Anthology records.

Needs PDFs in data/raw/acl/pdf named by Anthology id, listed in sample.json.
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "server"))
from pdf_text import read_paper  # noqa: E402

PDFS = ROOT / "data/raw/acl/pdf"


def same(a, b):
    a, b = (re.sub(r"[\W_]+", "", s.lower()) for s in (a, b))
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def check(row):
    try:
        got = read_paper((PDFS / f"{row['id']}.pdf").read_bytes())
    except ValueError as exc:
        return row, {"title": f"ERROR {exc}", "abstract": ""}, 0, 0
    return row, got, same(got["title"], row["title"]), same(got["abstract"], row["abstract"])


def main():
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(check, json.loads((PDFS / "sample.json").read_text())))
    print(f"{len(done)} PDFs: title right {sum(t > 0.95 for *_, t, _ in done)}, abstract right {sum(a > 0.9 for *_, a in done)}")
    for row, got, t, a in done:
        if t <= 0.95:
            print(f"  title {t:.2f} {row['id']}: {got['title'][:110]!r} != {row['title'][:80]!r}")
        if a <= 0.9:
            print(f"  abstract {a:.2f} {row['id']}: len {len(got['abstract'])} vs {len(row['abstract'])} | {got['abstract'][:90]!r} ... {got['abstract'][-90:]!r}")


if __name__ == "__main__":
    main()

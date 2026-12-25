# ConfScope baselines and similar-paper search

## Results so far

**The original dataset has a shortcut.** A model given only the publication
year scores 84.5% on it (mean of 20 random 80/20 splits; the majority class is
55.3%). The project's reported accuracy is 85.9%. 94.8% of "rejected" papers
predate 2016, and no conference paper does. That score is not evidence of
predicting acceptance.

**Title and abstract do not separate the ACL-family venues.** Trained on
2016-2024 and tested on 11,024 papers from 2025-2026:

| Model | Accuracy | Macro F1 | Top 3 | Log loss |
|---|---|---|---|---|
| Class frequencies only | 40.9% | 0.073 | 83.4% | 1.498 |
| TF-IDF + logistic regression | 40.4% | 0.078 | 84.0% | 1.471 |

A random split gives the same picture (37.8% accuracy), so this is not just
drift over time. ACL, EMNLP, NAACL and similar venues publish the same topics.

**Acceptance is only weakly predictable from title and abstract.** Trained on
ICLR 2018-2024 and tested on 8,631 papers from ICLR 2025 (42.9% accepted):

| Input | AUROC (95% CI) | Accuracy | Accept rate in top 10% |
|---|---|---|---|
| Always "reject" | 0.500 | 57.1% | - |
| Abstract length only | 0.521 (0.506-0.533) | 57.1% | 42.4% |
| Title only | 0.562 (0.551-0.573) | 57.2% | 54.1% |
| Mentions a link or release, nothing else | 0.581 (0.572-0.591) | 61.9% | 65.0% |
| **Clean title + abstract** | **0.610 (0.598-0.623)** | **59.0%** | **59.0%** |
| Raw title + abstract (leaky) | 0.697 (0.687-0.708) | 66.6% | 93.2% |

**0.610 is the number later models must beat.** The raw score is inflated:
18.8% of accepted abstracts contain a URL against 3.1% of rejected ones, which
fits authors adding code links after acceptance. The raw model's strongest
"accept" words are `github` and `https`. `textprep.py` drops those sentences.
Other edits made after acceptance may remain and cannot be ruled out without
the originally submitted abstracts.

**Blending SPECTER2 with TF-IDF finds similar papers best.** Two tests:

| Test | TF-IDF | SPECTER2 | Blend | Blend gain over TF-IDF (95% CI) |
|---|---|---|---|---|
| Same workshop topic, precision@10 | 0.442 | 0.538 | **0.555** | +0.098 to +0.129 |
| Same workshop topic, precision@1 | 0.550 | 0.587 | **0.623** | +0.034 to +0.112 |
| Cited papers, recall@10 | 0.247 | 0.264 | **0.291** | +0.010 to +0.081 |
| Cited papers, recall@50 | 0.480 | 0.591 | **0.619** | +0.097 to +0.183 |

- *Workshop:* 642 papers from 2024+ search 2,895 earlier papers across 22
  specialist topics, with workshop names and years masked. "Same workshop" is a
  strict stand-in for "similar", so useful results can count as misses.
- *Citation:* 116 papers from 2016-17 search 2,075 papers for the ones they
  cite. SPECTER2 was trained on citation links, so this test may favour it.
- SPECTER2 alone is not clearly better than TF-IDF at the very top of the list:
  its gains on precision@1 and recall@10 are within noise. It also loses on some
  niche topics, such as indigenous languages and multiword expressions.

## Reproduce

```bash
cd ml
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p data/raw/acl
curl -o data/raw/acl/anthology+abstracts.bib.gz https://aclanthology.org/anthology+abstracts.bib.gz
.venv/bin/python parse_acl.py
.venv/bin/python audit_old_data.py
.venv/bin/python baseline_venue.py

mkdir -p data/raw/openreview
curl -L -o data/raw/openreview/train-00000-of-00001.parquet https://huggingface.co/datasets/ulab-ai/ResearchArcade-openreview-papers/resolve/main/data/train-00000-of-00001.parquet
.venv/bin/python baseline_acceptance.py

.venv/bin/python eval_search.py    # downloads SPECTER2 (440 MB) on first run
.venv/bin/python build_index.py    # about 20 minutes on an M4; safe to rerun
.venv/bin/python search.py --title "..." --abstract "..."
```

The Anthology file is updated often, so counts will shift. These results use
the copy downloaded on 2026-12-25.

## Data notes

- 44,108 accepted papers from main volumes and Findings; 12,925 without a
  usable abstract were dropped, most visibly 2016 and earlier.
- Findings is excluded from the venue baseline.
- 2024 COLING was held jointly with LREC and is not included.
- URLs, venue names and years are masked in `textprep.py`.
- `data/` is not committed.
- ICLR decisions come from `ulab-ai/ResearchArcade-openreview-papers`, a
  third-party copy of OpenReview data that shows no license. Settle that before
  using anything trained on it commercially. SHA-256 of the file used:
  `bb6e165ee152a95d91a7ffa16abc9d4a6effbdfcf59183b3bb819d09171689d1`.
- That copy has no withdrawn papers, so scores mean "accepted among papers that
  stayed until the decision". Desk rejections and workshop invitations are
  excluded. For papers submitted in several years, only the latest is kept.
- The search index holds 72,753 papers: 44,108 ACL Anthology and 28,645 ICLR
  (11,218 accepted, 17,032 rejected). Only ICLR has rejected papers, so the
  outcomes of similar papers are context, not an acceptance estimate.
- `search.py` warns when the best SPECTER2 similarity is below 0.90. That cutoff
  comes from a small sample and should be tuned on real drafts.
- PDF reading (`server/pdf_text.py`) was tuned on 34 ACL Anthology papers, then
  checked on 20 others: title and abstract were right on all 20. ICLR's layout
  is covered only by a synthetic page in `server/tests`. `eval_pdf.py` reruns
  the check on PDFs placed in `data/raw/acl/pdf` with a `sample.json`.

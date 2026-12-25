# ConfScope

Upload a paper draft and see the most similar NLP and machine learning papers:
where they appeared, and whether ICLR submissions were accepted or rejected.

It searches 72,753 papers: 44,108 from ACL Anthology venues and 28,645 ICLR
submissions.

## How it works

1. **Read the PDF.** `server/pdf_text.py` finds the title and abstract from the
   page layout. You can correct them before searching. Uploads are read in
   memory and never saved.
2. **Search.** `ml/search.py` blends SPECTER2 paper embeddings with TF-IDF
   keyword matching, which beat either one alone in testing.
3. **Show results.** Each match has its venue, year, outcome, link and abstract.
   Drafts unlike anything in the index get a warning.

## What it does not do

It does not predict acceptance. An earlier version reported 85.9% accuracy, but
a model given only the publication year scores 84.5% on the same data. With
real ICLR decisions and leaks removed, title and abstract reach an AUROC of only
0.61. See [ml/README.md](ml/README.md) for the full results.

The old model is still in `server/models` and at `POST /predict`, but the app no
longer uses it. It needs `tensorflow` and `PyPDF2`, which are not in
`requirements.txt`.

## Run it

Needs Python 3.13, Node 20.19+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.13 ml/.venv
uv pip install --python ml/.venv/bin/python -r server/requirements.txt
```

Build the search index once by following "Reproduce" in
[ml/README.md](ml/README.md). It takes about 20 minutes on an M4 Mac.

Start the server, on port 5001 because macOS uses 5000:

```bash
cd server && ../ml/.venv/bin/python app.py
```

Start the app, then open http://localhost:5173:

```bash
cd client && npm install && npm run dev
```

Set `VITE_API_URL` to point the app at another server, and `PORT` to change the
server's port. The first search takes several seconds while the model loads.

## API

| Endpoint | Send | Returns |
|---|---|---|
| `POST /api/extract` | form field `file` (PDF, up to 30 MB) | `title`, `abstract`; either may be empty |
| `POST /api/similar` | JSON `title`, `abstract` | `weak_match`, and 10 `results` |

## Tests

```bash
uv pip install --python ml/.venv/bin/python -r server/requirements-dev.txt
cd server && ../ml/.venv/bin/python -m pytest tests
```

## Data and license

The code is under the MIT License. The ICLR data comes from a third-party copy
of OpenReview that shows no license, so settle that before any commercial use.

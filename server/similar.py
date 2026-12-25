"""Similar-paper endpoints. Uploads are read in memory and never saved."""
import sys
import threading
from pathlib import Path

from flask import Blueprint, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from pdf_text import UnreadablePDF, read_paper

ML = Path(__file__).resolve().parent.parent / "ml"
MAX_UPLOAD = 30 * 1024 * 1024
MAX_TEXT = 20_000

bp = Blueprint("similar", __name__, url_prefix="/api")
_lock = threading.Lock()  # one model, one GPU: searches take turns
_searcher = None


def _search(title, abstract, k):
    global _searcher
    with _lock:
        if _searcher is None:
            if str(ML) not in sys.path:
                sys.path.insert(0, str(ML))
            from search import Searcher

            _searcher = Searcher()
        from search import is_weak

        results = _searcher.search(title, abstract, k)
    return is_weak(results), results


@bp.post("/extract")
def extract():
    request.max_content_length = MAX_UPLOAD
    try:
        file = request.files.get("file")
    except RequestEntityTooLarge:
        return jsonify(error="That PDF is over the 30 MB limit."), 413
    if file is None or not file.filename:
        return jsonify(error="Choose a PDF first."), 400
    try:
        return jsonify(read_paper(file.read()))
    except UnreadablePDF as exc:
        return jsonify(error=str(exc)), 422


@bp.post("/similar")
def similar():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a JSON body with title and abstract."), 400
    title, abstract = body.get("title"), body.get("abstract")
    if not all(isinstance(v, str) and v.strip() for v in (title, abstract)):
        return jsonify(error="Both a title and an abstract are needed."), 400
    if len(title) + len(abstract) > MAX_TEXT:
        return jsonify(error="That text is too long. Paste only the title and abstract."), 400
    try:
        weak, results = _search(title, abstract, 10)
    except FileNotFoundError:
        return jsonify(error="The search index is missing. Run ml/build_index.py first."), 503
    fields = ("title", "venue", "year", "outcome", "url", "abstract")
    return jsonify(weak_match=weak, results=[{f: p[f] for f in fields} for p in results])

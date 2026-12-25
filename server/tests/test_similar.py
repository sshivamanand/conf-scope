"""Run from server/: python -m pytest tests"""
import io
import sys
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import similar  # noqa: E402
from app import app  # noqa: E402

PAPER = {"title": "T", "venue": "iclr", "year": 2024, "outcome": "rejected", "url": "https://x", "abstract": "A", "specter2": 0.95, "id": "1"}


@pytest.fixture
def client():
    return app.test_client()


def small_caps(c, x, y, words, big, small):
    for word in words:
        c.setFont("Times-Roman", big)
        c.drawString(x, y, word[0])
        x += c.stringWidth(word[0], "Times-Roman", big)
        c.setFont("Times-Roman", small)
        c.drawString(x, y, word[1:])
        x += c.stringWidth(word[1:], "Times-Roman", small) + big * 0.3


def iclr_page():
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=letter)
    c.setFont("Times-Roman", 10)
    c.drawString(108, 750, "Under review as a conference paper at ICLR 2025")
    small_caps(c, 108, 700, ["LEARNING", "SPARSE", "ROUTES"], 17.2, 13.8)
    small_caps(c, 108, 680, ["FOR", "GRAPHS"], 17.2, 13.8)
    c.setFont("Times-Roman", 10)
    c.drawString(108, 650, "Anonymous authors")
    small_caps(c, 280, 600, ["ABSTRACT"], 12, 9.6)
    c.setFont("Times-Roman", 10)
    for i, line in enumerate(["We study routing on large graphs with a sparse at-", "tention method. It is fast and accurate."]):
        c.drawString(143, 580 - 11 * i, line)
    small_caps(c, 108, 530, ["1", "INTRODUCTION"], 12, 9.6)
    c.setFont("Times-Roman", 10)
    c.drawString(108, 510, "Graphs are everywhere in modern systems.")
    c.saveState()  # arXiv prints a large stamp up the left margin
    c.translate(30, 300)
    c.rotate(90)
    c.setFont("Times-Roman", 20)
    c.drawString(0, 0, "arXiv:2401.00001v1 [cs.LG]")
    c.restoreState()
    c.save()
    return out.getvalue()


def upload(client, data, name="paper.pdf"):
    return client.post("/api/extract", data={"file": (io.BytesIO(data), name)})


def test_iclr_layout(client):
    got = upload(client, iclr_page()).get_json()
    assert got["title"].replace(" ", "") == "LEARNINGSPARSEROUTESFORGRAPHS"
    assert got["abstract"] == "We study routing on large graphs with a sparse attention method. It is fast and accurate."


def test_bad_uploads(client):
    assert client.post("/api/extract").status_code == 400
    assert upload(client, b"hello").status_code == 422
    assert upload(client, b"%PDF-1.4 broken").status_code == 422
    assert upload(client, b"%PDF-" + b"0" * similar.MAX_UPLOAD).status_code == 413
    empty = io.BytesIO()
    c = canvas.Canvas(empty)
    c.showPage()
    c.save()
    res = upload(client, empty.getvalue())
    assert res.status_code == 422 and "scan" in res.get_json()["error"]


def test_similar(client, monkeypatch):
    monkeypatch.setattr(similar, "_search", lambda *a: (False, [PAPER]))
    res = client.post("/api/similar", json={"title": "t", "abstract": "a"}).get_json()
    assert res["weak_match"] is False
    assert set(res["results"][0]) == {"title", "venue", "year", "outcome", "url", "abstract"}


@pytest.mark.parametrize("body", [None, [], {"title": "t"}, {"title": " ", "abstract": "a"}, {"title": 1, "abstract": "a"}, {"title": "t", "abstract": "a" * 30_000}])
def test_similar_rejects_bad_input(client, body):
    assert client.post("/api/similar", json=body).status_code == 400


def test_missing_index(client, monkeypatch):
    def missing(*_):
        raise FileNotFoundError

    monkeypatch.setattr(similar, "_search", missing)
    assert client.post("/api/similar", json={"title": "t", "abstract": "a"}).status_code == 503

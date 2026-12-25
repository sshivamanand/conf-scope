"""Read the title and abstract from the first pages of a paper PDF."""
import io
import re
import statistics
import unicodedata

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTChar, LTFigure, LTTextBoxHorizontal, LTTextLineHorizontal

# Page headers that can be printed above the title.
_BANNER = re.compile(
    r"^(published (as|in)|under review|accepted (at|to)|preprint|arxiv:|proceedings of|findings of"
    r"|transactions of|anonymous|workshop track|\d+$)",
    re.I,
)
_END = re.compile(r"^(\d+|i)?[.:]?(introduction|keywords?|indexterms|ccsconcepts|generalterms|acmreferenceformat)", re.I)
_MAX_ABSTRACT = 4000


class UnreadablePDF(ValueError):
    pass


def _boxes(container, page):
    for item in container:
        if isinstance(item, LTTextBoxHorizontal):
            yield item
        # Stamped PDFs (all of the ACL Anthology's) wrap the whole page in one
        # embedded object. Smaller ones are real figures, whose text is noise.
        elif isinstance(item, LTFigure) and item.width * item.height > 0.5 * page.width * page.height:
            yield from _boxes(item, page)


def _lines(data):
    """(page, font size, y, text) in reading order, columns kept apart."""
    out = []
    try:
        for number, page in enumerate(extract_pages(io.BytesIO(data), maxpages=2, laparams=LAParams(all_texts=True))):
            for box in _boxes(page, page):
                for line in box:
                    if not isinstance(line, LTTextLineHorizontal):
                        continue
                    sizes = [c.size for c in line if isinstance(c, LTChar) and c.upright and c.get_text().strip()]
                    text = unicodedata.normalize("NFKC", line.get_text()).strip()
                    if sizes and text:
                        # Small-caps headings mix two sizes; the larger is the real one.
                        out.append((number, max(sizes), line.y0 / page.height, text))
    except Exception as exc:  # pdfminer raises many types on damaged files
        raise UnreadablePDF("This file could not be read as a PDF.") from exc
    if not out:
        raise UnreadablePDF("No text found. This PDF may be a scan.")
    return out


def _join(lines):
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}"
    return re.sub(r"\s+", " ", text).strip()


def _title(lines):
    top = [l for l in lines if l[0] == 0 and l[2] > 0.5 and not _BANNER.match(l[3]) and len(l[3]) > 2]
    if not top:
        return ""
    size = max(l[1] for l in top)
    return _join(l[3] for l in sorted((l for l in top if l[1] > size - 0.6), key=lambda l: -l[2]))


def _abstract(lines):
    for i, (_, _, _, text) in enumerate(lines):
        # Small caps can come out as "A BSTRACT", so compare without spaces.
        if not re.match(r"abstract($|[.:\u2014\u2013-])", re.sub(r"\s", "", text), re.I):
            continue
        # Text can follow on the same line, as in "Abstract - We propose".
        first = re.sub(r"^\W*a\s*b\s*s\s*t\s*r\s*a\s*c\s*t\s*[.:\u2014\u2013-]*\s*", "", text, flags=re.I)
        body = []
        for line in lines[i + 1 :]:
            if _END.match(re.sub(r"\s", "", line[3])) and len(line[3]) < 60:
                break
            body.append(line)
            if sum(len(l[3]) for l in body) > _MAX_ABSTRACT:
                break
        # The section number can sit on its own line above "Introduction".
        while body and re.fullmatch(r"(\d+|I)\.?", body[-1][3]):
            body.pop()
        if not body:
            return first
        # Footnotes and page numbers are set smaller than the abstract.
        normal = statistics.median(l[1] for l in body)
        return _join([first] + [l[3] for l in body if l[1] > normal * 0.93])[:_MAX_ABSTRACT]
    return ""


def read_paper(data):
    """bytes -> {"title", "abstract"}; either may be empty if not found."""
    if b"%PDF-" not in data[:1024]:
        raise UnreadablePDF("This file is not a PDF.")
    lines = _lines(data)
    return {"title": _title(lines), "abstract": _abstract(lines)}

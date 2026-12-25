"""Text cleaning shared by training and, later, the app.

Masks strings that reveal the venue or year directly, so a model has to use
the paper's content.
"""
import re

_LEAKS = [
    r"https?://\S+|www\.\S+",
    r"(under review|published|accepted|to appear)( as a conference paper)? (at|in|by) [^.]*",
    r"\b(t?acl|emnlp|e?naacl|eacl|aacl|ijcnlp|conll|coling|lrec|iclr|icml|neurips|nips|openreview)\b[-' ]*\d*",
    r"\b(19|20)\d\d\b",
]
_LEAK_RE = re.compile("|".join(f"(?:{p})" for p in _LEAKS), re.I)


def clean(title, abstract):
    return re.sub(r"\s+", " ", _LEAK_RE.sub(" ", f"{title}. {abstract}")).strip()


# Accepted authors often add a code link after the decision, so sentences about
# links or releases reveal the outcome. Drop them whole: masking only the URL
# would leave "code is available at" behind.
RELEASE_RE = re.compile(
    r"https?:|www\.|github|hugging ?face|project (web)?(page|site)|anonym"
    r"|\b(code|codes|codebase|data|datasets?|models?|weights|checkpoints|implementation|benchmark|demos?|videos?)\b"
    r"[^.]*\b(available|released?|releasing|open[- ]?sourced?|found at|found here)\b"
    r"|\b(release|open[- ]?source)\b[^.]*\b(code|data|datasets?|models?|weights|checkpoints|implementation|benchmark)\b",
    re.I,
)


def drop_release_sentences(abstract):
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    return " ".join(s for s in sentences if not RELEASE_RE.search(s))

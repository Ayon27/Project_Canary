"""WikiText-103 from the local HF cache."""
import re

from ..config import DATA_DIR

TITLE_RE = re.compile(r"^\s*=\s+[^=]+\s+=\s*$")


def load(cache_dir=DATA_DIR):
    from datasets import load_dataset
    return load_dataset("wikitext", "wikitext-103-v1", cache_dir=cache_dir)


def train_articles():
    """Articles as non-empty rows, title first (a title row has empty rows on both sides)."""
    rows = load()["train"].data.column("text").to_pylist()
    starts = [i for i, r in enumerate(rows)
              if TITLE_RE.match(r) and rows[i - 1] == "" and i + 1 < len(rows) and rows[i + 1] == ""]
    assert abs(len(starts) - 28475) < 285, f"{len(starts)} articles, expected about 28,475"
    return [[r for r in rows[s:e] if r] for s, e in zip(starts, starts[1:] + [len(rows)])]


def work_rows(article):
    return article


def passage(article):
    return "\n".join(r.strip() for r in work_rows(article))


def split_rows(split, eos=None, raw=None):
    """Non-empty rows; with eos, eos + "\\n" before each title."""
    rows = (raw or load())[split]["text"]
    return [eos + "\n" + t if eos and TITLE_RE.match(t) and i > 0 else t for i, t in enumerate(rows) if t.strip()]

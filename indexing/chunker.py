"""Split law texts into searchable chunks.

Short texts stay whole. Long acts are cut at their own numbered points (1. 2. 3.), grouped up to
MAX_WORDS, so a chunk ends where the law's point ends. A point that is itself too long, or a long
text with no points, is cut at sentence ends with a small overlap.
"""
import re

MAX_WORDS = 600
OVERLAP_WORDS = 75
MIN_POINTS = 3
MAX_POINT_GAP = 3
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
# A point number starting a capitalized sentence. "3.1." and dates like 21.10.2026 don't match.
_POINT = re.compile(r"(?<![\d.])(\d{1,3})\.\s+(?=[A-Z“\"«‘])")


def _split_sentences(text: str, max_words: int, overlap: int) -> list[str]:
    """Pieces of at most max_words, ending on sentence ends, each repeating the end of the previous."""
    # Flat acts can have huge "sentences": cut those into word windows first.
    units: list[list[str]] = []
    for sentence in _SENTENCE_END.split(text):
        sentence_words = sentence.split()
        for i in range(0, len(sentence_words), max_words - overlap):
            units.append(sentence_words[i:i + max_words - overlap])

    pieces, current = [], []
    for unit in units:
        if current and len(current) + len(unit) > max_words:
            pieces.append(" ".join(current))
            current = current[-overlap:]
        current = current + unit
    if current:
        pieces.append(" ".join(current))
    return pieces


def _point_starts(text: str) -> list[int]:
    """Offsets of real points: numbers count up from 1. Annexes may restart at 1, and a small
    gap is allowed because some points start in lowercase or are glued to a table."""
    starts, last = [], 0
    for match in _POINT.finditer(text):
        number = int(match.group(1))
        if number == 1 or last < number <= last + MAX_POINT_GAP:
            starts.append(match.start())
            last = number
    return starts


def _split_points(text: str, starts: list[int], max_words: int, overlap: int) -> list[str]:
    """Group consecutive points up to max_words; only an oversized point gets cut further."""
    bounds = ([0] if starts[0] > 0 else []) + starts + [len(text)]
    pieces, current = [], []
    for begin, end in zip(bounds, bounds[1:]):
        words = text[begin:end].split()
        if len(words) > max_words:
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.extend(_split_sentences(" ".join(words), max_words, overlap))
        elif current and len(current) + len(words) > max_words:
            pieces.append(" ".join(current))
            current = words
        else:
            current = current + words
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_text(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    starts = _point_starts(text)
    if len(starts) >= MIN_POINTS:
        return _split_points(text, starts, max_words, overlap)
    return _split_sentences(text, max_words, overlap)


def embed_text(law: str, article: str, article_title: str, piece: str) -> str:
    """Every chunk carries its law and article, so a piece from mid-article still says where it's from."""
    header = f"{law}, {article}-modda." if article else f"{law}."
    if article_title:
        header += f" {article_title}"
    return f"{header}\n{piece}"


def chunk_row(row: dict, row_number: int) -> list[dict]:
    """The dataset's `id` is not unique, so chunk ids also use the row's position."""
    law = (row.get("doc_title") or "").strip()
    article = (row.get("article_number") or "").strip()
    article_title = (row.get("article_title") or "").strip()
    parent_id = f"{row['id']}~{row_number}"
    return [{
        "id": f"{parent_id}~{i}",
        "parent_id": parent_id,
        "doc_id": int(row["doc_id"]),
        "law": law,
        "doc_type": row.get("doc_type") or None,
        "doc_number": row.get("doc_number") or None,
        "doc_date": row.get("doc_date") or None,
        "article": article or None,
        "article_title": article_title or None,
        "chunk_index": i,
        "text": piece,
        "url": row.get("source_url") or None,
        "embed_text": embed_text(law, article, article_title, piece),
    } for i, piece in enumerate(split_text(row.get("article_text") or ""))]

"""Find acts replaced by a newer act with the same title.

The dataset marks every act "in-force", but it still holds replaced ones: the 1995 Labour Code
next to the 2022 one, three Tax Codes, and so on. Rule: among laws, codes and constitutional acts
with real article structure (MIN_ROWS rows or more), the same title means the newest one wins.
"""
import re

from app.normalize import search_fold

MIN_ROWS = 15
TYPES = {"law", "code", "constitution"}
# Same title, both in force: the Civil Code was adopted in two parts (1995 and 1996).
KEEP = {-111189}


def title_key(title: str) -> str:
    return re.sub(r"\s+", " ", search_fold(title or "")).strip(" .")


def find_superseded(acts: list[dict]) -> dict[int, int]:
    """acts: dicts with doc_id, title, date, type, rows. Returns {old doc_id: newer doc_id}."""
    groups: dict[str, list[dict]] = {}
    for act in acts:
        if act["type"] in TYPES and act["rows"] >= MIN_ROWS:
            groups.setdefault(title_key(act["title"]), []).append(act)
    replaced = {}
    for group in groups.values():
        group.sort(key=lambda a: a["date"] or "")
        newest = group[-1]["doc_id"]
        for act in group[:-1]:
            if act["doc_id"] not in KEEP:
                replaced[act["doc_id"]] = newest
    return replaced


def acts_from_chunks(chunks: list[dict]) -> list[dict]:
    """Rebuild per-act info from chunk records; rows = how many dataset rows the act had."""
    acts: dict[int, dict] = {}
    for c in chunks:
        act = acts.setdefault(c["doc_id"], {"doc_id": c["doc_id"], "title": c["law"], "date": c["doc_date"],
                                            "type": c["doc_type"], "parents": set()})
        act["parents"].add(c["parent_id"])
    for act in acts.values():
        act["rows"] = len(act.pop("parents"))
    return list(acts.values())

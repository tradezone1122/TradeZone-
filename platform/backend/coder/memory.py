"""Long-term memory for each agent project: durable facts, decisions, preferences, working commands and pitfalls
learned in earlier sessions. Stored as one JSON file per project; retrieval is lexical (BM25-style) over Arabic and
English tokens, with near-duplicates merged on save."""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

from .. import settings

KINDS = ("fact", "decision", "preference", "command", "gotcha")
MAX_ITEMS = 300
_lock = threading.Lock()

_TOKEN = re.compile(r"[a-z0-9_]+|[ء-ي]+")
_DIACRITICS = re.compile(r"[ً-ْٰـ]")
_STOP = set("""the a an and or of to in on for is are was were be it this that with as by at from not no but if then so do does
use used using we you i they he she its our your their can should must will would there here also into about
في من على الى إلى عن مع هذا هذه ذلك تلك هو هي هم انا أنا انت أنت كان كانت يكون لا لم لن ما ماذا او أو ثم كل بعض قد
ان أن إن اللي ده دي كده مش بس عشان علشان لو""".split())


class MemoryError_(ValueError):
    pass


def _normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text.lower())
    return (text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي"))


_AR_PREFIXES = ("وبال", "وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف", "ك")


def _stem(t: str) -> str:
    if "\u0621" <= t[0] <= "\u064a":
        for p in _AR_PREFIXES:
            if t.startswith(p) and len(t) - len(p) >= 3:
                return t[len(p):]
        return t
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(_normalize(text)) if t not in _STOP and len(t) > 1]


def similarity(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _file(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
        raise KeyError(pid)
    d = settings.STORAGE / "agent_memory"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{pid}.json"


def load(pid: str) -> list[dict]:
    try:
        return json.loads(_file(pid).read_text("utf-8"))
    except FileNotFoundError:
        return []
    except ValueError:
        return []


def _save(pid: str, items: list[dict]) -> None:
    f = _file(pid)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, f)


def _clean(text: str, kind: str) -> tuple[str, str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) < 4:
        raise MemoryError_("memory text is too short")
    if len(text) > 1000:
        raise MemoryError_("memory text is too long (max 1000 characters)")
    kind = kind if kind in KINDS else "fact"
    return text, kind


def add(pid: str, text: str, kind: str = "fact", source: str | None = None) -> tuple[dict, bool]:
    """Save a memory. A near-duplicate of an existing one replaces it instead. Returns (item, created)."""
    text, kind = _clean(text, kind)
    now = time.time()
    with _lock:
        items = load(pid)
        best, score = None, 0.0
        for it in items:
            s = similarity(it["text"], text)
            if s > score:
                best, score = it, s
        if best is not None and score >= 0.6:
            best.update({"text": text, "kind": kind, "updated": now})
            _save(pid, items)
            return best, False
        item = {"id": uuid.uuid4().hex[:10], "text": text, "kind": kind, "created": now, "updated": now,
                "source": source, "uses": 0}
        items.append(item)
        if len(items) > MAX_ITEMS:
            items.sort(key=lambda i: (i.get("uses", 0), i.get("updated", 0)))
            items = items[len(items) - MAX_ITEMS:]
        _save(pid, items)
        return item, True


def update(pid: str, mid: str, text: str | None = None, kind: str | None = None) -> dict:
    with _lock:
        items = load(pid)
        for it in items:
            if it["id"] == mid:
                new_text, new_kind = _clean(text if text is not None else it["text"], kind or it["kind"])
                it.update({"text": new_text, "kind": new_kind, "updated": time.time()})
                _save(pid, items)
                return it
    raise KeyError(mid)


def delete(pid: str, mid: str) -> bool:
    with _lock:
        items = load(pid)
        keep = [i for i in items if i["id"] != mid]
        if len(keep) == len(items):
            return False
        _save(pid, keep)
        return True


def search(pid: str, query: str, k: int = 8, items: list[dict] | None = None) -> list[tuple[float, dict]]:
    items = load(pid) if items is None else items
    q = tokens(query)
    if not q or not items:
        return []
    docs = [tokens(i["text"] + " " + i["kind"]) for i in items]
    n = len(docs)
    avg = sum(len(d) for d in docs) / n or 1
    df: dict[str, int] = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    scored = []
    for item, d in zip(items, docs):
        score = 0.0
        for t in set(q):
            tf = d.count(t)
            if not tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(d) / avg))
        if score > 0:
            scored.append((round(score, 4), item))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def _mark_used(pid: str, ids: set[str]) -> None:
    if not ids:
        return
    with _lock:
        items = load(pid)
        for it in items:
            if it["id"] in ids:
                it["uses"] = it.get("uses", 0) + 1
        _save(pid, items)


def for_prompt(pid: str, query: str, budget_chars: int = 6000) -> str:
    """The memories to put in front of the agent for this request: everything if it fits, otherwise the most relevant
    ones plus the most recent, within the budget."""
    items = load(pid)
    if not items:
        return ""
    total = sum(len(i["text"]) + 16 for i in items)
    if total <= budget_chars:
        chosen = items
    else:
        relevant = [it for _, it in search(pid, query, k=25, items=items)]
        recent = sorted(items, key=lambda i: -i.get("updated", 0))[:8]
        chosen, seen, used = [], set(), 0
        for it in relevant + recent:
            if it["id"] in seen:
                continue
            if used + len(it["text"]) + 16 > budget_chars:
                continue
            chosen.append(it)
            seen.add(it["id"])
            used += len(it["text"]) + 16
    order = {k: i for i, k in enumerate(KINDS)}
    chosen = sorted(chosen, key=lambda i: (order.get(i["kind"], 9), i.get("created", 0)))
    _mark_used(pid, {i["id"] for i in chosen})
    return "\n".join(f"- [{i['kind']}] {i['text']}" for i in chosen)

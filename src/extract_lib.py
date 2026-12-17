"""Shared attribute-extraction prompt and checks (used by experiment B and by the B->A study)."""
import json, re
import llm
def n(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())
SYS = """You extract product attributes from a retail product title.
Return JSON: {"brand": {"value": str|null, "evidence": str|null}, "model_number": {"value": str|null, "evidence": str|null}}
Rules:
- brand: the manufacturer or brand name as written in the title.
- model_number: the manufacturer's model / part number (e.g. 'mp2800blk', '27590'). Not sizes, capacities, counts, or compatible-device names (e.g. 'ipad 2', 'galaxy tab p1000' are NOT the product's model number).
- evidence must be copied verbatim from the title and contain the value.
- If the title does not contain the attribute, return null for both value and evidence. Do not guess."""
def ask(title):
    return llm.call(SYS, "Title: " + title, "extract")
def parse(o):
    """Return the parsed dict, or None when the response is not a JSON object."""
    try:
        d = json.loads(o["out"])
        return d if isinstance(d, dict) else None
    except Exception:
        return None
def checked(field, o, title):
    """Evidence check. Returns (value or None, status).
    status: parse_error | null | span_rejected | ok_verbatim | ok_normalized
    ok_verbatim  : evidence occurs in the title as-is (case-insensitive) and contains the value
    ok_normalized: passes only after removing everything except a-z0-9 (e.g. spacing/punctuation differ)"""
    d = parse(o)
    if d is None: return None, "parse_error"
    f = d.get(field)
    if not isinstance(f, dict): return None, "null"
    v, ev = f.get("value"), f.get("evidence")
    if not isinstance(v, str) or not v.strip(): return None, "null"
    if not isinstance(ev, str) or n(ev) not in n(title) or n(v) not in n(ev): return None, "span_rejected"
    if ev.lower() in title.lower() and v.lower() in ev.lower(): return v, "ok_verbatim"
    return v, "ok_normalized"

def in_title(v, t): return bool(n(v)) and n(v) in n(t)
def score(pred, gold, title, strict=False):
    """Outcome per item: correct / wrong / missed / correct_unknown / extra.
    A label counts as extractable only if it occurs in the title (after normalisation).
    relaxed (default): normalised exact match, or the prediction adds at most 3 characters to the label (e.g. colour suffix)
    strict: normalised exact match only"""
    if bool(gold) and in_title(gold, title):
        if pred is None: return "missed"
        ok = n(pred) == n(gold) or (not strict and n(gold) in n(pred) and len(n(pred)) - len(n(gold)) <= 3)
        return "correct" if ok else "wrong"
    return "correct_unknown" if pred is None else "extra"

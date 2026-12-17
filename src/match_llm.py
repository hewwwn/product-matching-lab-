"""Pair-matching prompt shared by match.py and match2.py (identical text keeps the cache valid)."""
import json, llm
SYS = """You decide whether two retail product records refer to the same product (same manufacturer and same model; a different colour, size, capacity, pack count or a compatible accessory is a different product).
Return JSON: {"same": true|false, "reason": "<= 20 words"}"""
def fmt(r): return f"title: {r['title']}\nbrand: {r['brand'] or '-'}\nmodel number: {r['modelno'] or '-'}\nprice: {r['price'] or '-'}"
def ask(A, B, pair):
    l, r, _ = pair
    return llm.call(SYS, f"Record A (Walmart)\n{fmt(A[l])}\n\nRecord B (Amazon)\n{fmt(B[r])}", "match")
def verdict(d):
    """True only for a JSON boolean true. A string such as "false", a missing key or invalid JSON counts as 'not same'."""
    try: v = json.loads(d["out"]).get("same")
    except Exception: return False
    return v is True

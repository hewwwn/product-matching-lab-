"""Pair features for matching: embedding cosine + rule signals on model codes, brand, price."""
import numpy as np
from common import *
A, B = load_table("tableA"), load_table("tableB")
EA, EB = np.load(f"{D}/tableA_bge_m3.npy"), np.load(f"{D}/tableB_bge_m3.npy")
def feats(l, r):
    a, b = A[l], B[r]
    cos = float(EA[l] @ EB[r])
    ca, cb = code_tokens(a["title"]), code_tokens(b["title"])
    code_match = int(bool(ca & cb))
    code_conflict = int(bool(ca) and bool(cb) and not (ca & cb))
    ba, bb = norm(a["brand"]), norm(b["brand"])
    brand_match = int(bool(ba) and ba == bb)
    brand_conflict = int(bool(ba) and bool(bb) and ba != bb and ba not in bb and bb not in ba)
    pa, pb = price(a["price"]), price(b["price"])
    pr = abs(np.log(pa / pb)) if pa and pb and pa > 0 and pb > 0 else 0.0
    pmiss = int(not (pa and pb))
    return [cos, code_match, code_conflict, brand_match, brand_conflict, min(pr, 3.0), pmiss]
NAMES = ["cos", "code_match", "code_conflict", "brand_match", "brand_conflict", "log_price_ratio", "price_missing"]
def matrix(split):
    P = load_pairs(split)
    return P, np.array([feats(l, r) for l, r, _ in P]), np.array([y for _, _, y in P])

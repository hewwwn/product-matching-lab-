"""Richer pair features: cross-field model-number matching, token overlap, numeric-token conflicts."""
import re, numpy as np
from features import A, B, EA, EB, feats, NAMES, load_pairs
from common import norm, code_tokens
def toks(t): return set(re.findall(r"[a-z0-9]+", (t or "").lower()))
def nums(t): return set(re.findall(r"\b\d+(?:\.\d+)?\b", (t or "").lower()))
def feats2(l, r):
    a, b = A[l], B[r]
    base = feats(l, r)
    ma, mb = norm(a["modelno"]), norm(b["modelno"])
    ta, tb = norm(a["title"]), norm(b["title"])
    x_model = int((len(ma) >= 4 and ma in tb + mb) or (len(mb) >= 4 and mb in ta + ma))
    both_model = int(bool(ma) and bool(mb)); model_eq = int(both_model and ma == mb)
    A_t, B_t = toks(a["title"]), toks(b["title"])
    jac = len(A_t & B_t) / max(1, len(A_t | B_t))
    na, nb = nums(a["title"]), nums(b["title"])
    num_conf = len(na ^ nb) / max(1, len(na | nb)) if (na and nb) else 0.0
    ca, cb = code_tokens(a["title"]), code_tokens(b["title"])
    code_in_other = int(any(c in tb for c in ca) or any(c in ta for c in cb))
    return base + [x_model, both_model, model_eq, jac, num_conf, code_in_other]
NAMES2 = NAMES + ["model_cross_match", "both_have_model", "model_equal", "title_jaccard", "number_conflict", "code_in_other_title"]
def matrix2(split):
    P = load_pairs(split)
    return P, np.array([feats2(l, r) for l, r, _ in P]), np.array([y for _, _, y in P])

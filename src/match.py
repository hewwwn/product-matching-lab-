"""Experiment A: Walmart-Amazon product matching.
1) blocking recall with BGE-m3 nearest neighbours
2) pair classification: cosine threshold -> + rule features (logistic regression) -> + LLM on the uncertain band only
All thresholds are chosen on the valid split; numbers are reported on the test split."""
import json, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src")
from features import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support as prf
import llm
out = {}

# ---- 1) blocking
P_test = load_pairs("test"); pos = [(l, r) for l, r, y in P_test if y == 1]
ls = sorted({l for l, _ in pos}); S = EA[ls] @ EB.T
rank = {l: np.argsort(-S[k]) for k, l in enumerate(ls)}
out["blocking"] = {f"recall@{k}": round(np.mean([r in set(rank[l][:k]) for l, r in pos]), 3) for k in [1, 5, 10, 20, 50]}
out["blocking"]["n_pos_pairs"] = len(pos); out["blocking"]["candidates_table_b"] = len(B)

# ---- 2) pair classification
Ptr, Xtr, ytr = matrix("train"); Pva, Xva, yva = matrix("valid"); Pte, Xte, yte = matrix("test")
def m(y, p):
    a, b, c, _ = prf(y, p, average="binary", zero_division=0); return dict(precision=round(a, 3), recall=round(b, 3), f1=round(c, 3))
ths = np.linspace(0.3, 0.95, 131)
t_cos = max(ths, key=lambda t: m(yva, Xva[:, 0] >= t)["f1"])
out["cosine_only"] = dict(threshold=round(float(t_cos), 3), **m(yte, Xte[:, 0] >= t_cos))
lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
pva, pte = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
t_lr = max(np.linspace(0.05, 0.95, 91), key=lambda t: m(yva, pva >= t)["f1"])
out["cosine_plus_rules"] = dict(threshold=round(float(t_lr), 3), coef=dict(zip(NAMES, np.round(lr.coef_[0], 2).tolist())), **m(yte, pte >= t_lr))

# selective table on test (thresholds fixed in a grid; the operating point is picked on valid below)
tab = []
for hi in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    sel = pte >= hi
    tab.append(dict(auto_match_threshold=hi, auto_matches=int(sel.sum()), precision=round(float(yte[sel].mean()), 3) if sel.sum() else None,
                    share_of_true_matches=round(float(yte[sel].sum() / yte.sum()), 3)))
out["auto_match_table_test"] = tab

# operating point from valid: hi = smallest t with valid precision >= 0.97; lo = largest t with valid misses <= 2% of positives
def pick_hi(p, y):
    for t in np.linspace(0.3, 0.99, 70):
        s = p >= t
        if s.sum() and y[s].mean() >= 0.97: return float(t)
    return 0.99
def pick_lo(p, y):
    best = 0.0
    for t in np.linspace(0.0, 0.5, 101):
        if y[p < t].sum() <= 0.02 * y.sum(): best = float(t)
    return best
hi, lo = pick_hi(pva, yva), pick_lo(pva, yva)
band = (pte >= lo) & (pte < hi)

SYS = """You decide whether two retail product records refer to the same product (same manufacturer and same model; a different colour, size, capacity, pack count or a compatible accessory is a different product).
Return JSON: {"same": true|false, "reason": "<= 20 words"}"""
def fmt(r): return f"title: {r['title']}\nbrand: {r['brand'] or '-'}\nmodel number: {r['modelno'] or '-'}\nprice: {r['price'] or '-'}"
def ask(pair):
    l, r, _ = pair
    return llm.call(SYS, f"Record A (Walmart)\n{fmt(A[l])}\n\nRecord B (Amazon)\n{fmt(B[r])}", "match")
def verdict(d):
    try: return bool(json.loads(d["out"])["same"])
    except Exception: return False

idx = np.where(band)[0]
with ThreadPoolExecutor(8) as ex: band_out = list(ex.map(ask, [Pte[i] for i in idx]))
final = pte >= hi
for i, d in zip(idx, band_out): final[i] = verdict(d)
it, ot, usd = llm.cost(band_out)
out["selective_llm"] = dict(hi=round(hi, 3), lo=round(lo, 3), auto_match=int((pte >= hi).sum()), auto_reject=int((pte < lo).sum()),
    llm_calls=int(band.sum()), llm_share=round(float(band.mean()), 3),
    auto_match_precision=round(float(yte[pte >= hi].mean()), 3), auto_reject_missed_matches=int(yte[pte < lo].sum()),
    band_llm=m(yte[idx], np.array([verdict(d) for d in band_out])), final=m(yte, final),
    llm_usd=round(usd, 4), usd_per_1k_pairs=round(usd / len(Pte) * 1000, 3))

# LLM on every test pair (reference upper bound on cost)
with ThreadPoolExecutor(8) as ex: all_out = list(ex.map(ask, Pte))
it2, ot2, usd2 = llm.cost(all_out); lat = sorted(d["sec"] for d in all_out)
out["llm_all_pairs"] = dict(calls=len(Pte), **m(yte, np.array([verdict(d) for d in all_out])), llm_usd=round(usd2, 4),
    usd_per_1k_pairs=round(usd2 / len(Pte) * 1000, 3), p50_s=lat[len(lat) // 2], p95_s=lat[int(len(lat) * .95)])
out["test_pairs"] = len(Pte); out["test_positives"] = int(yte.sum())
json.dump(out, open("results/match_summary.json", "w"), indent=1)
np.save("results/test_lr_prob.npy", pte)
print(json.dumps(out, indent=1))

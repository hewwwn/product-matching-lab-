"""Experiment A, step 2: stronger cheap classifier (gradient boosting on 13 pair features) + LLM only on the uncertain band.
Thresholds are picked on valid; numbers are on test. LLM answers come from the cache written by match.py (same prompt)."""
import json, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src")
from features2 import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support as prf
import match_llm as ml
def m(y, p):
    a, b, c, _ = prf(y, p, average="binary", zero_division=0); return dict(precision=round(a, 3), recall=round(b, 3), f1=round(c, 3))
Ptr, Xtr, ytr = matrix2("train"); Pva, Xva, yva = matrix2("valid"); Pte, Xte, yte = matrix2("test")
out = {}
def fit(cols):
    g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr[:, cols], ytr)
    pv, pt = g.predict_proba(Xva[:, cols])[:, 1], g.predict_proba(Xte[:, cols])[:, 1]
    t = max(np.linspace(.05, .95, 91), key=lambda t: m(yva, pv >= t)["f1"])
    return pv, pt, t
allc = list(range(len(NAMES2)))
# ablation: remove feature groups
groups = {"all_13": allc,
          "no_structured_model_fields": [i for i, n in enumerate(NAMES2) if n not in ("model_cross_match", "both_have_model", "model_equal")],
          "no_embedding_cos": [i for i, n in enumerate(NAMES2) if n != "cos"],
          "title_only(cos,jaccard,number_conflict,code)": [NAMES2.index(n) for n in ["cos", "title_jaccard", "number_conflict", "code_match", "code_conflict", "code_in_other_title"]]}
out["ablation_test_f1"] = {}
for k, c in groups.items():
    _, pt, t = fit(c); out["ablation_test_f1"][k] = m(yte, pt >= t)
pva, pte, t = fit(allc)
out["gb_all"] = dict(threshold=round(float(t), 2), **m(yte, pte >= t))
from sklearn.linear_model import LogisticRegression
_lr = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
_pv, _pt = _lr.predict_proba(Xva)[:, 1], _lr.predict_proba(Xte)[:, 1]
_t = max(np.linspace(.05, .95, 91), key=lambda t: m(yva, _pv >= t)["f1"])
out["logreg_all_13"] = dict(threshold=round(float(_t), 2), **m(yte, _pt >= _t))
llm_all = np.array([ml.verdict(ml.ask(A, B, p)) for p in Pte])  # cached
out["llm_all_pairs"] = m(yte, llm_all)
# selective: confident GB decisions are automatic, uncertain band goes to LLM
rows = []
for lo, hi in [(0.1, 0.9), (0.05, 0.95), (0.2, 0.8), (0.3, 0.7)]:
    band = (pte >= lo) & (pte < hi)
    final = pte >= t
    final_llm = np.where(band, llm_all, pte >= hi)
    auto = ~band
    rows.append(dict(band=f"[{lo},{hi})", llm_calls=int(band.sum()), llm_share=round(float(band.mean()), 3),
                     auto_precision_match=round(float(yte[pte >= hi].mean()), 3), auto_missed=int(yte[pte < lo].sum()),
                     band_positives=int(yte[band].sum()),
                     band_gb=m(yte[band], (pte >= t)[band]), band_llm=m(yte[band], llm_all[band]),
                     final_gb_only=m(yte, final), final_gb_plus_llm=m(yte, final_llm)))
out["selective"] = rows
# auto-match precision table for the GB model
out["auto_match_table"] = [dict(threshold=h, auto_matches=int((pte >= h).sum()), precision=round(float(yte[pte >= h].mean()), 3),
                               share_of_true_matches=round(float(yte[pte >= h].sum() / yte.sum()), 3)) for h in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]]
json.dump(out, open("results/match2_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))

"""Experiment B -> A: does the title-extracted model number (LLM + evidence check) help matching?
Variants (same classifier, same splits, threshold picked on valid):
  baseline : 13 features on the original model-number columns
  fill     : empty model-number cells replaced by the extracted value, same 13 features
  add      : 13 original features + 3 features from extracted values (equal / conflict / cross match)
Groups are defined by the ORIGINAL columns so the 'at least one missing' slice is the same for all variants."""
import json, sys, re, numpy as np
sys.path.insert(0, "src")
import features2 as F
from features2 import NAMES2
from common import load_pairs
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support as prf
import llm, extract_lib as X
A, B = F.A, F.B
E = json.load(open("results/extracted_modelno.json"))
ea = {int(k): v for k, v in E["A"].items()}; eb = {int(k): v for k, v in E["B"].items()}
n = X.n
def m(y, p):
    a, b, c, _ = prf(y, p, average="binary", zero_division=0); return dict(precision=round(a, 3), recall=round(b, 3), f1=round(c, 3))
splits = {s: load_pairs(s) for s in ["train", "valid", "test"]}
Y = {s: np.array([y for _, _, y in P]) for s, P in splits.items()}
def extra(l, r):
    a, b = n(ea.get(l)), n(eb.get(r))
    ta, tb = n(A[l]["title"]), n(B[r]["title"])
    return [int(bool(a) and a == b), int(bool(a) and bool(b) and a != b and a not in b and b not in a),
            int((len(a) >= 4 and a in tb + n(B[r]["modelno"])) or (len(b) >= 4 and b in ta + n(A[l]["modelno"])))]
def mats(use_extra):
    return {s: np.array([F.feats2(l, r) + (extra(l, r) if use_extra else []) for l, r, _ in P]) for s, P in splits.items()}
def run(Xs):
    g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs["train"], Y["train"])
    pv = g.predict_proba(Xs["valid"])[:, 1]
    t = max(np.linspace(.05, .95, 91), key=lambda t: m(Y["valid"], pv >= t)["f1"])
    return g.predict_proba(Xs["test"])[:, 1] >= t
Pte = splits["test"]; yte = Y["test"]
both = np.array([bool(A[l]["modelno"]) and bool(B[r]["modelno"]) for l, r, _ in Pte])
res = {}
res["baseline"] = run(mats(False))
res["add"] = run(mats(True))
orig = {("A", i): A[i]["modelno"] for i in ea} | {("B", i): B[i]["modelno"] for i in eb}
filled = 0
for (t, i), v in orig.items():
    rec = A[i] if t == "A" else B[i]; e = (ea if t == "A" else eb).get(i)
    if not rec["modelno"] and e: rec["modelno"] = e; filled += 1
res["fill"] = run(mats(False))
for (t, i), v in orig.items(): (A[i] if t == "A" else B[i])["modelno"] = v   # restore
out = {k: dict(all=m(yte, p), at_least_one_missing=m(yte[~both], p[~both]), both_present=m(yte[both], p[both])) for k, p in res.items()}
out["cells_filled"] = filled
# agreement between original column and extracted value where both exist
agree = {"A": [0, 0], "B": [0, 0]}
for (t, i), v in orig.items():
    e = (ea if t == "A" else eb).get(i)
    if v and e:
        agree[t][1] += 1; a, b = n(v), n(e)
        agree[t][0] += int(a == b or a in b or b in a)
out["original_vs_extracted_agreement"] = {t: dict(agree=a, both_present=b, rate=round(a / b, 3)) for t, (a, b) in agree.items()}
out["extracted_nonempty"] = {"A": sum(1 for v in ea.values() if v), "A_total": len(ea), "B": sum(1 for v in eb.values() if v), "B_total": len(eb)}
calls = [X.ask(A[i]["title"]) for i in ea] + [X.ask(B[i]["title"]) for i in eb]   # all cached
i_tok, o_tok, usd = llm.cost(calls)
out["extraction_cost"] = dict(calls=len(calls), usd=round(usd, 3), usd_per_1k=round(usd / len(calls) * 1000, 3))
json.dump(out, open("results/eval_b2a.json", "w"), indent=1)
print(json.dumps(out, indent=1))

"""Extra matching evaluation requested in review:
1) leakage check  2) performance by model-number availability  3) end-to-end (retrieval -> classifier)
4) review-policy table with thresholds chosen on valid  5) timing.
No new LLM calls: LLM verdicts on test pairs come from the cache written by match.py."""
import json, sys, time, random, numpy as np
sys.path.insert(0, "src")
from features2 import *
from features2 import feats2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support as prf
import match_llm as ml
def m(y, p):
    a, b, c, _ = prf(y, p, average="binary", zero_division=0); return dict(n=int(len(y)), positives=int(np.sum(y)), precision=round(a, 3), recall=round(b, 3), f1=round(c, 3))
Ptr, Xtr, ytr = matrix2("train"); Pva, Xva, yva = matrix2("valid"); Pte, Xte, yte = matrix2("test")
MODEL_COLS = [NAMES2.index(c) for c in ("model_cross_match", "both_have_model", "model_equal")]
ALL = list(range(len(NAMES2))); NOM = [i for i in ALL if i not in MODEL_COLS]
def fit(cols):
    g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr[:, cols], ytr)
    pv = g.predict_proba(Xva[:, cols])[:, 1]
    t = max(np.linspace(.05, .95, 91), key=lambda t: m(yva, pv >= t)["f1"])
    return g, pv, t
g, pva, t = fit(ALL); pte = g.predict_proba(Xte)[:, 1]; yhat = pte >= t
g2, _, t2 = fit(NOM); yhat_nom = g2.predict_proba(Xte[:, NOM])[:, 1] >= t2
llm = np.array([ml.verdict(ml.ask(A, B, p)) for p in Pte])
out = {"threshold_from_valid": round(float(t), 2)}

# 1) leakage
trt = {(A[l]["title"], B[r]["title"]) for l, r, _ in Ptr + Pva}
dup = np.array([(A[l]["title"], B[r]["title"]) in trt for l, r, _ in Pte])
lab_tr = {(A[l]["title"], B[r]["title"]): y for l, r, y in Ptr + Pva}
out["leakage"] = dict(id_pair_overlap_train_test=len({(l, r) for l, r, _ in Ptr} & {(l, r) for l, r, _ in Pte}),
    test_pairs_with_same_title_pair_in_train_or_valid=int(dup.sum()), positives_among_them=int(yte[dup].sum()),
    same_label_as_train_copy=int(sum(lab_tr[(A[l]["title"], B[r]["title"])] == y for (l, r, y), d in zip(Pte, dup) if d)),
    f1_all=m(yte, yhat), f1_without_duplicates=m(yte[~dup], yhat[~dup]))

# 2) by model-number availability (original structured columns)
hasA = np.array([bool(A[l]["modelno"]) for l, _, _ in Pte]); hasB = np.array([bool(B[r]["modelno"]) for _, r, _ in Pte])
both = hasA & hasB
xm = Xte[:, NAMES2.index("model_cross_match")] == 1
groups = {"both_have_model_number": both, "at_least_one_missing": ~both,
          "both_present_and_consistent": both & xm, "both_present_but_no_cross_match": both & ~xm}
out["by_model_number"] = {k: dict(classifier_13=m(yte[g_], yhat[g_]), classifier_without_model_features=m(yte[g_], yhat_nom[g_]), llm_only=m(yte[g_], llm[g_]))
                          for k, g_ in groups.items()}

# 3) end-to-end: every Walmart record in the test pairs -> top-20 Amazon by cosine -> classifier
labels = {}
for s, P in [("train", Ptr), ("valid", Pva), ("test", Pte)]:
    for l, r, y in P: labels[(l, r)] = (s, y)
Lte = sorted({l for l, _, _ in Pte}); K = 20
S = EA[Lte] @ EB.T
cand = [(l, int(r)) for k, l in enumerate(Lte) for r in np.argsort(-S[k])[:K]]
t0 = time.time(); Xc = np.array([feats2(l, r) for l, r in cand]); t_feat = time.time() - t0
t0 = time.time(); pc = g.predict_proba(Xc)[:, 1]; t_pred = time.time() - t0
pred = [(l, r) for (l, r), p in zip(cand, pc) if p >= t]
cat = {"test_labeled_match": 0, "test_labeled_nonmatch": 0, "train_valid_labeled_match": 0, "train_valid_labeled_nonmatch": 0, "unlabeled": 0}
unl = []
for l, r in pred:
    if (l, r) in labels:
        s, y = labels[(l, r)]; key = ("test" if s == "test" else "train_valid") + ("_labeled_match" if y else "_labeled_nonmatch"); cat[key] += 1
    else: unl.append((l, r)); cat["unlabeled"] += 1
test_pos = [(l, r) for l, r, y in Pte if y]; predset = set(pred); candset = set(cand)
random.seed(0); sample = random.sample(unl, min(40, len(unl)))
with open("results/e2e_unlabeled_sample.csv", "w") as f:
    f.write("walmart_id,amazon_id,prob,walmart_title,walmart_model,amazon_title,amazon_model,verdict\n")
    for l, r in sample:
        p = float(pc[cand.index((l, r))])
        q = lambda s: '"' + (s or "").replace('"', "'") + '"'
        f.write(f"{l},{r},{p:.3f},{q(A[l]['title'])},{q(A[l]['modelno'])},{q(B[r]['title'])},{q(B[r]['modelno'])},\n")
out["end_to_end"] = dict(walmart_records=len(Lte), candidates_per_record=K, candidate_pairs=len(cand), predicted_matches=len(pred),
    known_test_matches=len(test_pos), known_test_matches_in_candidates=sum(p in candset for p in test_pos),
    known_test_matches_found=sum(p in predset for p in test_pos),
    known_match_recall=round(sum(p in predset for p in test_pos) / len(test_pos), 3), predicted_by_label=cat,
    note="unlabeled predictions are not counted as errors; a random sample of 40 is judged by hand in results/e2e_unlabeled_verdicts.csv")
import csv, os
vf = "results/e2e_unlabeled_verdicts.csv"
if os.path.exists(vf):
    V = {(int(r["walmart_id"]), int(r["amazon_id"])): r["verdict"] for r in csv.DictReader(open(vf, encoding="utf-8"))}
    assert set(V) == set(sample), "verdict file does not match the sampled pairs"
    vc = {k: sum(v == k for v in V.values()) for k in ("same", "different", "unsure")}
    lab_ok = cat["test_labeled_match"] + cat["train_valid_labeled_match"]
    est = lambda same: round((lab_ok + cat["unlabeled"] * same / len(V)) / len(pred), 3)
    out["end_to_end"]["unlabeled_sample_judged"] = dict(n=len(V), **vc,
        precision_on_labeled_predictions=round(lab_ok / (len(pred) - cat["unlabeled"]), 3),
        estimated_overall_precision=[est(vc["same"]), est(vc["same"] + vc["unsure"])],
        note="estimate = labeled correct + unlabeled * (sample same rate); range counts 'unsure' as different / same; n=40, no confidence interval")
out["timing"] = dict(feature_ms_per_1k_pairs=round(t_feat / len(cand) * 1e6, 1), classifier_ms_per_1k_pairs=round(t_pred / len(cand) * 1e6, 1),
    embedding_s_per_1k_titles_cpu=round(948.0 / 22074 * 1000, 1), note="4 vCPU container, BGE-m3 on CPU; embedding time from results/embed.log")

# 4) review policy: thresholds chosen on valid, numbers on test; review band assumed to be judged correctly by a person
def policy(lo, hi, p, y):
    link, rej = p >= hi, p < lo; rev = ~link & ~rej
    return dict(auto_link=int(link.sum()), auto_link_precision=round(float(y[link].mean()), 3) if link.sum() else None,
        review=int(rev.sum()), review_share=round(float(rev.mean()), 3), matches_in_review=int(y[rev].sum()),
        auto_reject=int(rej.sum()), matches_lost_in_auto_reject=int(y[rej].sum()),
        recall_if_review_is_correct=round(float((y[link].sum() + y[rev].sum()) / y.sum()), 3))
grid = [(lo, hi) for lo in [0.005, 0.01, 0.02, 0.05, 0.1] for hi in [0.5, 0.7, 0.9, 0.95]]
choices = {}
for target in [0.95, 0.98]:
    ok = [(lo, hi) for lo, hi in grid if (pva >= hi).sum() and yva[pva >= hi].mean() >= target]
    hi = min(h for _, h in ok)
    for budget in [0.05, 0.10]:
        cands = [(lo, h) for lo, h in grid if h == hi and ((pva >= lo) & (pva < h)).mean() <= budget]
        lo = max(cands, key=lambda c: c[0] * 0 - policy(*c, pva, yva)["matches_lost_in_auto_reject"])  # fewest valid misses within budget
        choices[f"valid_precision>={target}, review<={int(budget*100)}%"] = dict(lo=lo[0], hi=lo[1], valid=policy(*lo, pva, yva), test=policy(*lo, pte, yte))
out["review_policy"] = dict(chosen_on_valid=choices, fixed_bands_test={f"[{lo},{hi})": policy(lo, hi, pte, yte) for lo, hi in [(0.05, 0.95), (0.1, 0.9), (0.2, 0.8), (0.3, 0.7)]},
    note="fixed bands were set in advance, not tuned; chosen_on_valid picks thresholds on valid only")
json.dump(out, open("results/eval_matching.json", "w"), indent=1)
print(json.dumps(out, indent=1))

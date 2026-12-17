"""Audited precision for rule and LLM extraction.
Every emitted value that is not a strict (normalised) match of the original label has a manual verdict in results/audit_extraction.csv.
Values that match the label are counted correct (a random 20 of them were spot-checked: 20/20 real model numbers)."""
import csv, json, re
def n(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())
R = list(csv.DictReader(open("results/extract_rows.csv")))
aud = {(a["field"], a["id"], a["method"]): a["verdict"] for a in csv.DictReader(open("results/audit_extraction.csv"))}
out = {}
for field, col in [("brand", "brand"), ("model", "model")]:
    for m in ["rule", "llm"]:
        c = {"correct": 0, "wrong": 0, "ambiguous": 0}
        for r in R:
            p = r[f"{m}_{col}"]
            if not p: continue
            if n(p) == n(r[f"gold_{col}"]): c["correct"] += 1; continue
            c[aud[(field, r["id"], m)]] += 1
        emitted = sum(c.values())
        out[f"{m}_{field}"] = dict(emitted=emitted, **c, precision_ambiguous_as_wrong=round(c["correct"] / emitted, 3),
                                   precision_ambiguous_excluded=round(c["correct"] / (emitted - c["ambiguous"]), 3))
json.dump(out, open("results/audit_summary.json", "w"), indent=1)
for k, v in out.items(): print(k, v)

"""Experiment B: extract brand and model number from a product title.
Rule baseline vs LLM (JSON + evidence span check). Labels = structured columns of the Walmart table.
A label counts as 'extractable' only if it literally occurs in the title; otherwise the correct answer is 'unknown'."""
import json, random, re, sys, csv
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src")
from common import *
import llm
A, B = load_table("tableA"), load_table("tableB")
def n(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())
def in_title(v, t): return bool(n(v)) and n(v) in n(t)

random.seed(42)
pool = [i for i, r in enumerate(A) if r["brand"] or r["modelno"]]
with_m = [i for i in pool if A[i]["modelno"] and in_title(A[i]["modelno"], A[i]["title"])]
without_m = [i for i in pool if i not in set(with_m)]
S = sorted(random.sample(with_m, 100) + random.sample(without_m, 100))
SS = set(S)

# ---- rule baseline: brand dictionary (built from rows NOT in the sample) + model-code heuristic
vocab = {}
for i, r in enumerate(A):
    if i not in SS and r["brand"]: vocab[r["brand"].lower().strip()] = 1
for r in B:
    if r["brand"]: vocab[r["brand"].lower().strip()] = 1
vocab = sorted(vocab, key=len, reverse=True)
def rule(title):
    t = title.lower()
    brand = next((b for b in vocab if len(b) > 1 and (t.startswith(b + " ") or t == b)), None)
    codes = [tok for tok in re.split(r"[\s,()/]+", t) if len(n(tok)) >= 4 and re.search(r"\d", tok) and re.search(r"[a-z]", tok)
             and not re.fullmatch(r"\d+(gb|tb|mb|mp|in|w|v|ft|mm|hz|ct|pk|oz|ghz|mah|x\d+)", n(tok))]
    return brand, (codes[0] if codes else None)

SYS = """You extract product attributes from a retail product title.
Return JSON: {"brand": {"value": str|null, "evidence": str|null}, "model_number": {"value": str|null, "evidence": str|null}}
Rules:
- brand: the manufacturer or brand name as written in the title.
- model_number: the manufacturer's model / part number (e.g. 'mp2800blk', '27590'). Not sizes, capacities, counts, or compatible-device names (e.g. 'ipad 2', 'galaxy tab p1000' are NOT the product's model number).
- evidence must be copied verbatim from the title and contain the value.
- If the title does not contain the attribute, return null for both value and evidence. Do not guess."""
def run_llm(i):
    return llm.call(SYS, "Title: " + A[i]["title"], "extract")
with ThreadPoolExecutor(8) as ex: outs = list(ex.map(run_llm, S))

def checked(field, o, title):
    """Return (value, status) after evidence span check."""
    try: d = json.loads(o["out"]).get(field) or {}
    except Exception: return None, "parse_error"
    v, ev = d.get("value"), d.get("evidence")
    if not v: return None, "null"
    if not ev or n(ev) not in n(title) or n(v) not in n(ev): return None, "span_rejected"
    return v, "ok"

def score(pred, gold, title):
    """outcome per item: correct / wrong / missed / correct_unknown / extra"""
    extractable = bool(gold) and in_title(gold, title)
    if extractable:
        if pred is None: return "missed"
        return "correct" if n(pred) == n(gold) or (n(gold) in n(pred) and len(n(pred)) - len(n(gold)) <= 3) else "wrong"
    return "correct_unknown" if pred is None else "extra"

rows, span_stat = [], {"brand": {}, "model_number": {}}
for i, o in zip(S, outs):
    r = A[i]; t = r["title"]; rb, rm = rule(t)
    lb, sb = checked("brand", o, t); lm, sm = checked("model_number", o, t)
    raw = json.loads(o["out"])
    span_stat["brand"][sb] = span_stat["brand"].get(sb, 0) + 1
    span_stat["model_number"][sm] = span_stat["model_number"].get(sm, 0) + 1
    rows.append(dict(id=i, title=t, gold_brand=r["brand"], gold_model=r["modelno"],
        rule_brand=rb, rule_model=rm, llm_brand=lb, llm_model=lm,
        llm_model_raw=(raw.get("model_number") or {}).get("value"),
        o_rule_brand=score(rb, r["brand"], t), o_llm_brand=score(lb, r["brand"], t),
        o_rule_model=score(rm, r["modelno"], t), o_llm_model=score(lm, r["modelno"], t)))

def summary(key):
    c = {}
    for x in rows: c[x[key]] = c.get(x[key], 0) + 1
    corr, wrong, miss, extra = c.get("correct", 0), c.get("wrong", 0), c.get("missed", 0), c.get("extra", 0)
    pred = corr + wrong + extra
    return dict(counts=c, precision=round(corr / pred, 3) if pred else None, recall=round(corr / (corr + wrong + miss), 3))
res = {k: summary(k) for k in ["o_rule_brand", "o_llm_brand", "o_rule_model", "o_llm_model"]}
i_tok, o_tok, usd = llm.cost(outs)
lat = sorted(o["sec"] for o in outs)
res["n"] = len(S); res["span_check"] = span_stat
res["llm"] = dict(model=llm.MODEL, in_tok=i_tok, out_tok=o_tok, usd=round(usd, 4), usd_per_1k=round(usd / len(S) * 1000, 3),
                  p50_s=lat[len(lat) // 2], p95_s=lat[int(len(lat) * .95)])
json.dump(res, open("results/extract_summary.json", "w"), indent=1)
with open("results/extract_rows.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(res, indent=1))

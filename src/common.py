import csv, re, numpy as np
D = "data/walmart_amazon"
def load_table(t):
    return list(csv.DictReader(open(f"{D}/{t}.csv")))
def load_pairs(split):
    return [(int(r["ltable_id"]), int(r["rtable_id"]), int(r["label"])) for r in csv.DictReader(open(f"{D}/{split}.csv"))]
def norm(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())
def code_tokens(title):
    """Tokens that look like model codes: contain a digit and are >=4 chars after normalisation."""
    out = set()
    for tok in re.split(r"[\s,()/]+", (title or "").lower()):
        n = norm(tok)
        if len(n) >= 4 and re.search(r"\d", n) and not re.fullmatch(r"\d{1,3}(gb|tb|mb|mp|in|w|v|ft|mm|hz|x)?", n):
            out.add(n)
    return out
def price(x):
    try: return float(x)
    except: return None

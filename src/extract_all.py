"""Run the same extraction on every record that appears in train/valid/test pairs (input for the B->A study)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src")
from common import load_table, load_pairs
import extract_lib as X
A, B = load_table("tableA"), load_table("tableB")
ls, rs = set(), set()
for s in ["train", "valid", "test"]:
    for l, r, _ in load_pairs(s): ls.add(l); rs.add(r)
jobs = [("A", i, A[i]["title"]) for i in sorted(ls)] + [("B", i, B[i]["title"]) for i in sorted(rs)]
def run(j):
    t, i, title = j
    o = X.ask(title); v, st = X.checked("model_number", o, title)
    return t, i, v, st
with ThreadPoolExecutor(24) as ex: res = list(ex.map(run, jobs))
out = {"A": {}, "B": {}}; stat = {}
for t, i, v, st in res:
    out[t][str(i)] = v; stat[st] = stat.get(st, 0) + 1
json.dump(out, open("results/extracted_modelno.json", "w"))
print(len(res), stat)

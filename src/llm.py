"""Thin OpenAI wrapper with on-disk cache so reruns cost nothing. The key is injected by the network proxy."""
import os, json, hashlib, time
os.environ.setdefault("OPENAI_API_KEY", "proxy-injected")
from openai import OpenAI
MODEL = "gpt-4.1-mini"
# list price per 1M tokens used for cost estimates (input, output), USD
PRICE = (0.40, 1.60)
_c = OpenAI()
CACHE = "results/llm_cache.jsonl"
_mem = {}
if os.path.exists(CACHE):
    for line in open(CACHE):
        d = json.loads(line); _mem[d["k"]] = d
def call(system, user, schema_name):
    k = hashlib.sha256((MODEL + system + user).encode()).hexdigest()
    if k in _mem: return _mem[k]
    t0 = time.time()
    for i in range(4):
        try:
            r = _c.chat.completions.create(model=MODEL, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            break
        except Exception as e:
            if i == 3: raise
            time.sleep(2 ** i)
    d = {"k": k, "out": r.choices[0].message.content, "in_tok": r.usage.prompt_tokens,
         "out_tok": r.usage.completion_tokens, "sec": round(time.time() - t0, 3), "task": schema_name}
    _mem[k] = d
    with open(CACHE, "a") as f: f.write(json.dumps(d) + "\n")
    return d
def cost(ds):
    i = sum(d["in_tok"] for d in ds); o = sum(d["out_tok"] for d in ds)
    return i, o, i / 1e6 * PRICE[0] + o / 1e6 * PRICE[1]

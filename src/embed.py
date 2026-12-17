"""Embed product titles of both tables with BGE-m3 (same model family used in earlier projects)."""
import csv, sys, numpy as np, time
from sentence_transformers import SentenceTransformer
D = sys.argv[1]
m = SentenceTransformer("BAAI/bge-m3", device="cpu")
for t in ["tableA", "tableB"]:
    rows = list(csv.DictReader(open(f"{D}/{t}.csv")))
    titles = [r["title"] for r in rows]
    t0 = time.time()
    E = m.encode(titles, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(f"{D}/{t}_bge_m3.npy", E.astype(np.float32))
    print(t, len(titles), E.shape, f"{time.time()-t0:.1f}s", flush=True)

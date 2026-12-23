"""Embed the answers, with the questions distributed over several Ollama servers."""
import sys, os, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, ollama
t, ans, ck, hosts = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(",")
tph = int(sys.argv[5]) if len(sys.argv) > 5 else 2
d = ck / t; d.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(ans); df.index = df.index.astype(str)
ids_path = ck / f"ids_{t}.txt"
if ids_path.exists():
    ids = ids_path.read_text().split(); assert set(ids) == set(df.index), "answer file changed since the first run"
else:
    ids = list(df.index); ids_path.write_text("\n".join(ids) + "\n")
df = df.loc[ids]
qcols = [c[:-4] for c in df.columns if c.endswith("_res")]
todo = [q for q in qcols if not (d / f"{q}.npy").exists()]
lock = threading.Lock()
def worker(host):
    cl = ollama.Client(host=host)
    def emb(text):
        for a in range(3):
            try: return cl.embed(model="qwen3-embedding:8b", input=text, dimensions=768)["embeddings"][0]
            except Exception:
                if a == 2: raise
                time.sleep(2 ** a)
    with ThreadPoolExecutor(tph) as ex:
        while True:
            with lock:
                if not todo: return
                q = todo.pop(0)
            t0 = time.time(); texts = df[f"{q}_res"].fillna("").tolist()
            E = np.asarray(list(ex.map(emb, texts)), dtype=np.float32); assert E.shape == (len(ids), 768)
            tmp = d / f".{q}.tmp.npy"; np.save(tmp, E); os.replace(tmp, d / f"{q}.npy")
            print(f"{t} {q} {host} {time.time() - t0:.1f}s", flush=True)
ths = [threading.Thread(target=worker, args=(h,)) for h in hosts]
[x.start() for x in ths]; [x.join() for x in ths]
print("done", t, len(list(d.glob("*.npy"))), "of", len(qcols), flush=True)

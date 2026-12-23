"""Amendment 11: embed the rendered ChatGPT profiles directly."""
import sys, json, time, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, ollama
W = Path("/mnt/secure/a7"); B = "gs://BUCKET_NAME"; REPO = W / "repo" / "big-5"
sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
from build_prompts import build_prompt
src = W / "chatgpt_profiles.parquet"
prof = pd.read_parquet(src); prof.index = prof.index.astype(str)
texts = [build_prompt(prof.loc[u]) for u in prof.index]
def emb(t):
    for a in range(5):
        try: return ollama.embed(model="qwen3-embedding:8b", input=t, dimensions=768)["embeddings"][0]
        except Exception:
            if a == 4: raise
            time.sleep(2 ** a)
t0 = time.time()
with ThreadPoolExecutor(6) as ex: E = np.asarray(list(ex.map(emb, texts)), dtype=np.float32)
p = W / "direct_emb.npz"; np.savez(p, ids=np.array(prof.index), E=E)
h = hashlib.sha256(p.read_bytes()).hexdigest(); Path(str(p) + ".sha256").write_text(h)
for f in (p, Path(str(p) + ".sha256")): subprocess.run(["gcloud", "storage", "cp", "-q", str(f), f"{B}/results_amend7/chatgpt/{f.name}"], check=True)
L = [len(t) for t in texts]; del texts, prof
src.unlink()
print(json.dumps({"n": int(len(E)), "chars_median": int(np.median(L)), "chars_max": int(max(L)), "seconds": round(time.time() - t0),
                  "norm_min": float(np.linalg.norm(E, axis=1).min()), "sha16": h[:16], "profile_copy_deleted": not src.exists()}))

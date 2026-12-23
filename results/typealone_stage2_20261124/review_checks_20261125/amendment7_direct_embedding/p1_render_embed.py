"""Amendment 7, Part 1: render the type-alone profiles again and embed them directly."""
import json, hashlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/a7"); REPO = W / "repo" / "big-5"
TYPES = ["search", "comment", "like", "purchase", "watch"]
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p, obj):
    Path(str(p) + ".sha256").write_text(sha(p)); g("cp", str(p), obj); g("cp", str(p) + ".sha256", obj + ".sha256")
chk = {"started": time.strftime("%FT%TZ", time.gmtime())}; t0 = time.time()

# 1. render
bal = (W / "base313_ids.txt").read_text().split()
od = W / "profiles"
if not (od / "typealone10_ablation_only_watch.parquet").exists():
    r = subprocess.run([sys.executable, str(W / "render_pinned.py"), "produce", "--repo", str(REPO), "--ids-file", str(W / "base313_ids.txt"),
                        "--outdir", str(od), "--date", "2026-08-20T14:12:08", "--seed", "20261120", "--out", str(W / "produce.json")],
                       capture_output=True, text=True, cwd=str(REPO / "src" / "prepare"))
    (W / "produce.log").write_text(r.stdout[-5000:] + r.stderr[-5000:])
    assert r.returncode == 0, "render failed (see produce.log on the VM)"
chk["produce"] = json.loads((W / "produce.json").read_text()).get("produce")
chk["render_seconds"] = round(time.time() - t0)

# 2. acceptance
want = {}
for l in (W / "freeze.tsv").read_text().splitlines():
    if l.strip(): t, u, _ = l.split("\t"); want.setdefault(t, set()).add(u)
prof = {}
for t in TYPES:
    p = pd.read_parquet(od / f"typealone10_ablation_only_{t}.parquet"); p.index = p.index.astype(str); prof[t] = p
    order = (od / f"order_{t}.txt").read_text().split()
    chk[f"{t}_missing_freeze"] = len(want.get(t, set()) - set(p.index))
    chk[f"{t}_missing_313"] = len(set(bal) - set(p.index))
    chk[f"{t}_order_starts_with_313_sorted"] = order[:len(bal)] == sorted(bal)
    chk[f"{t}_n_rendered"] = len(p)
chk["order_comment_sha_equals_runvm"] = sha(od / "order_comment.txt") == (W / "runvm_order_comment.sha256").read_text().split()[0]
sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
from build_prompts import build_prompt
ok = all(chk[f"{t}_missing_freeze"] == 0 and chk[f"{t}_missing_313"] == 0 and chk[f"{t}_order_starts_with_313_sorted"] for t in TYPES) \
     and chk["order_comment_sha_equals_runvm"]
chk["accepted"] = bool(ok)
(W / "p1_checks.json").write_text(json.dumps(chk, indent=1)); g("cp", str(W / "p1_checks.json"), f"{B}/results_amend7/p1/checks.json")
if not ok: print(json.dumps(chk)); sys.exit("ACCEPTANCE FAILED: not embedding")

# 3. embed
import ollama
cli = ollama.Client(host="http://localhost:11434", timeout=600)
def emb(text):
    for k in range(5):
        try: return cli.embed(model="qwen3-embedding:8b", input=text, dimensions=768)["embeddings"][0]
        except Exception: time.sleep(5 * (k + 1))
    raise RuntimeError("embed failed")
chk["chars_median"] = {}; t1 = time.time()
for t in TYPES:
    ids = sorted(want[t] | set(bal))
    texts = [build_prompt(prof[t].loc[u]) for u in ids]
    chk["chars_median"][t] = int(np.median([len(x) for x in texts]))
    with ThreadPoolExecutor(6) as ex: E = np.array(list(ex.map(emb, texts)), dtype=np.float32)
    norms = np.linalg.norm(E, axis=1); chk[f"{t}_norm_min_max"] = [round(float(norms.min()), 4), round(float(norms.max()), 4)]
    p = W / f"emb_{t}.npz"; np.savez(p, ids=np.array(ids), E=E); put(p, f"{B}/results_amend7/p1/emb_{t}.npz")
    chk[f"{t}_embedded"] = len(ids); print(t, len(ids), round(time.time() - t1), "s", flush=True)
    del texts
chk["embed_seconds"] = round(time.time() - t1); chk["finished"] = time.strftime("%FT%TZ", time.gmtime())
(W / "p1_checks.json").write_text(json.dumps(chk, indent=1)); g("cp", str(W / "p1_checks.json"), f"{B}/results_amend7/p1/checks.json")
g("cp", str(W / "p1_checks.json"), f"{B}/results_amend7/p1/DONE")
print(json.dumps({k: v for k, v in chk.items() if k != "produce"}))

"""Assemble the features of the frozen sets and run the type-alone analysis (aggregates only)."""
import sys, os, json, time, hashlib, subprocess, glob
from pathlib import Path
import numpy as np, pandas as pd

MODE = sys.argv[1]; B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/an"); W.mkdir(parents=True, exist_ok=True)
CODE = Path("/mnt/secure/code"); RE = CODE / "re"           # typealone_analysis.py, interaction.py, reanalysis.py
TYPES = ["search", "comment", "like", "purchase", "watch"]; LOG = Path.home() / f"analysis_{MODE}.log"
sys.path[:0] = [str(CODE / "big-5/src/prepare"), str(CODE / "big-5/lib/utils")]

def log(m):
    with open(LOG, "a") as f: f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {m}\n")
def g(*a, timeout=1800):
    r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout, r.stderr
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull_checked(obj, dst):
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0:
            rc, want, _ = g("cat", obj + ".sha256")
            if rc == 0 and want.strip() == sha(dst): return True
        time.sleep(20)
    raise RuntimeError(f"could not pull {obj} with a matching sha256")

if MODE == "final":
    while g("ls", f"{B}/freeze/READY")[0] != 0:
        time.sleep(120)
    log("freeze READY found")
t0 = time.time()
import config as C
QIDS = list(C.load_question_set("ipip120").ids)
pull_checked(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet")
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str)
s = s[s[list(C.TARGET_COLS)].notna().all(axis=1)]
g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
rows = {t: {} for t in TYPES}; stack = []
for t in TYPES:                                   # the 313, hosted-API answers
    ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
    E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])        # [120, n, 768]
    assert E.shape[1] == len(ids) and E.shape[2] == 768
    for j, u in enumerate(ids): rows[t][u] = E[:, j, :]; stack.append((t, u, "gem"))
bal = set((W / "base313" / "ids_comment.txt").read_text().split())
if MODE == "final":
    g("cp", f"{B}/freeze/READY", str(W / "freeze.tsv")); g("cp", f"{B}/freeze/units.txt", str(W / "units.txt"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    (W / "units").mkdir(exist_ok=True)
    for un in (W / "units.txt").read_text().split():
        _, t, src = un.split("__"); p = W / "units" / f"{un}.npz"; pull_checked(f"{B}/emb/{un}.npz", p)
        z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]; order = [zq.index(q) for q in QIDS]
        E = z["E"][order]
        for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
            if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :]
        p.unlink()
    for (t, u), st in want.items():
        assert u in rows[t], f"missing embedding {t}"
        stack.append((t, u, st))
FEAT = W / "features"; FEAT.mkdir(exist_ok=True); counts = {}
for t in TYPES:
    users = sorted(u for u in rows[t] if u in s.index)
    X = np.stack([rows[t][u].reshape(-1) for u in users]).astype(np.float32)          # q-major: q1 dims, q2 dims, ...
    y = s.loc[users, list(C.TARGET_COLS)].to_numpy(np.float32)
    np.savez(FEAT / f"typealone10__ablation_only_{t}__ipip120.npz", X=X, y=y, user_ids=np.array(users),
             feature_names=np.array([f"{q}_emb_{i}" for q in QIDS for i in range(768)]))
    counts[t] = len(users); del X
del rows
(W / "stack.tsv").write_text("\n".join("\t".join(r) for r in stack) + "\n"); (W / "bal313.txt").write_text("\n".join(sorted(bal)) + "\n")
log(f"assembled {counts} in {time.time() - t0:.0f}s")
OUT = W / f"results_{MODE}"
env = dict(os.environ, PYTHONPATH=str(RE))
r1 = subprocess.run([sys.executable, str(RE / "typealone_analysis.py"), str(FEAT), str(W / "inputs.parquet"), str(OUT), "0",
                     str(W / "bal313.txt"), str(W / "stack.tsv")], capture_output=True, text=True, env=env, cwd=str(RE))
(OUT / "typealone_analysis.log").write_text(r1.stdout[-20000:] + r1.stderr[-5000:])
r2 = subprocess.run([sys.executable, str(RE / "interaction.py"), str(OUT)], capture_output=True, text=True, env=env, cwd=str(RE))
(OUT / "interaction.log").write_text(r2.stdout[-20000:] + r2.stderr[-5000:])
(OUT / "RUN.json").write_text(json.dumps({"mode": MODE, "n_per_type": counts, "seconds": round(time.time() - t0),
                                          "rc": [r1.returncode, r2.returncode], "finished": time.strftime("%FT%TZ", time.gmtime())}))
for f in OUT.iterdir():
    if f.suffix in (".json", ".md", ".log", ".npz"): g("cp", str(f), f"{B}/results/{MODE}/{f.name}")
g("cp", str(OUT / "RUN.json"), f"{B}/results/{MODE}/DONE")
log(f"done rc={r1.returncode},{r2.returncode} in {time.time() - t0:.0f}s; aggregates pushed")

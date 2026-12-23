"""Facet part-whole correction: driver."""
import sys, json, time, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd

OUTNAME = sys.argv[1]; B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/fa"); W.mkdir(parents=True, exist_ok=True)
CODE = Path("/mnt/secure/code"); TYPES = ["search", "comment", "like", "purchase", "watch"]
LOG = Path.home() / f"{OUTNAME}.log"
def log(m):
    with open(LOG, "a") as f: f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {m}\n")
    print(m, flush=True)
def g(*a, timeout=1800):
    r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout, r.stderr
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull_checked(obj, dst):
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0:
            rc, want, _ = g("cat", obj + ".sha256")
            if rc == 0 and want.strip() == sha(dst): return
        time.sleep(20)
    raise RuntimeError(f"could not pull {obj} with a matching sha256")

t0 = time.time(); check = {}
pull_checked(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet")
pull_checked(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
check["freeze_sha256"] = sha(W / "freeze.tsv")
assert check["freeze_sha256"].startswith("6adc19808bb2147b"), "not the decisive freeze list"
g("cp", f"{B}/freeze/units.txt", str(W / "units.txt"))
g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
g("cp", f"{B}/results/final/tier_a.json", str(W / "tier_a_decisive.json"))
want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
bal = set((W / "base313" / "ids_comment.txt").read_text().split())
rows = {t: {} for t in TYPES}; stack = []; QIDS = None
(W / "units").mkdir(exist_ok=True)
for un in (W / "units.txt").read_text().split():
    _, t, src = un.split("__"); p = W / "units" / f"{un}.npz"; pull_checked(f"{B}/emb/{un}.npz", p)
    z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
    if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
    E = z["E"][[zq.index(q) for q in QIDS]]
    for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
        if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :]
    p.unlink()
for t in TYPES:
    ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
    E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
    for j, u in enumerate(ids): rows[t][u] = E[:, j, :]; stack.append((t, u, "gem"))
for (t, u), st in want.items():
    assert u in rows[t], "missing embedding"; stack.append((t, u, st))
(W / "stack.tsv").write_text("\n".join("\t".join(r) for r in stack) + "\n")

s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str)
f = pd.read_parquet(W / "facets_in.parquet"); f.index = f.index.astype(str)
DOMS = ["N", "E", "O", "A", "C"]; FAC = [f"b5_{d}_f{i}" for d in DOMS for i in range(1, 7)]; DOMC = [f"b5_{d}_avg" for d in DOMS]
tg = s[DOMC + ["birth_year", "gender"]].join(f[FAC], how="inner")
tg = tg[tg[DOMC].notna().all(axis=1)]
check["facet_rows_joined"] = int(len(tg)); check["facet_nan_cells"] = int(tg[FAC].isna().sum().sum())
check["facet_mean_vs_domain_r"] = {d: round(float(np.corrcoef(tg[[f"b5_{d}_f{i}" for i in range(1, 7)]].mean(1), tg[f"b5_{d}_avg"])[0, 1]), 5) for d in DOMS}
tg.to_parquet(W / "targets.parquet")
FEAT = W / "features"; FEAT.mkdir(exist_ok=True); counts = {}
for t in TYPES:
    users = sorted(u for u in rows[t] if u in s.index and s.loc[u, DOMC].notna().all())
    X = np.stack([rows[t][u].reshape(-1) for u in users]).astype(np.float32)
    y = s.loc[users, DOMC].to_numpy(np.float32)
    np.savez(FEAT / f"typealone10__ablation_only_{t}__ipip120.npz", X=X, y=y, user_ids=np.array(users))
    counts[t] = len(users); del X
del rows
check["n_per_type"] = counts; log(f"assembled {counts} in {time.time() - t0:.0f}s; check {check}")
assert min(check["facet_mean_vs_domain_r"].values()) >= 0.99, "facet scoring does not match the domains"

import os; env = dict(os.environ, PYTHONPATH=str(CODE))
OUT = W / "out"
(OUT).mkdir(parents=True, exist_ok=True); (OUT / "checks.json").write_text(json.dumps(check, indent=1))
g("cp", str(OUT / "checks.json"), f"{B}/results/{OUTNAME}/checks.json")
r = subprocess.run([sys.executable, str(CODE / "facet_analysis_b2.py"), str(FEAT), str(W / "targets.parquet"), str(OUT), "facetsB2", str(W / "stack.tsv")],
                   capture_output=True, text=True, env=env, cwd=str(CODE))
log("facetsB2 rc=%d %s" % (r.returncode, r.stderr[-1500:]))
fn = "facets_facetsB2.json"
if (OUT / fn).exists(): g("cp", str(OUT / fn), f"{B}/results/{OUTNAME}/{fn}")
json.dump({"finished": time.strftime("%FT%TZ", time.gmtime()), "seconds": round(time.time() - t0), "rc": r.returncode}, open(OUT / "RUN.json", "w"))
g("cp", str(OUT / "RUN.json"), f"{B}/results/{OUTNAME}/DONE")
log("done")

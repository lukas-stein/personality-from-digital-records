"""Amendment 9: cross-type agreement of predictions in the 313."""
import json, time, hashlib, subprocess, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra

B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/a9"); W.mkdir(parents=True, exist_ok=True)
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
t0 = time.time(); chk = {}
pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]; assert chk["freeze_sha16"] == "6adc19808bb2147b"
g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str); s = s[s[DOMC].notna().all(axis=1)]
QIDS = None; rows = {t: {} for t in TYPES}; stack = {t: {} for t in TYPES}
for un in (W / "units.txt").read_text().split():
    _, t, src = un.split("__"); p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
    z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
    if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
    E = z["E"][[zq.index(q) for q in QIDS]]
    for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
        if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1); stack[t][u] = src
    p.unlink()
for t in TYPES:
    ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
    E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
    for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1); stack[t][u] = "gem"
assert all(all(u in rows[t] for u in bal) for t in TYPES)
yb = s.loc[bal, DOMC].to_numpy(float); Zb = ra.demo_matrix(s.loc[bal])
ov = np.load(sys.argv[1], allow_pickle=True)

def preds(subset):
    out, rep = {}, {}
    for t in TYPES:
        users = sorted(u for u in rows[t] if u in s.index and (subset == "all" or stack[t][u] == "gem"))
        X = np.stack([rows[t][u] for u in users]).astype(np.float32); K = ra.gram(X); del X
        y = s.loc[users, DOMC].to_numpy(float); pos = {u: i for i, u in enumerate(users)}; ii = np.array([pos[u] for u in bal])
        Ps = [ra.oof(K, y, sd)[ii] for sd in SEEDS]
        out[t] = np.mean(Ps, 0)
        rep[t] = np.array([ra.partial_r(yb, P, Zb) for P in Ps])          # 20 x 5, accuracy in the 313 per seed
        print(subset, t, len(users), round(time.time() - t0), flush=True)
    return out, rep

def resid(Z, V):
    Z1 = np.column_stack([np.ones(len(Z)), Z]); return V - Z1 @ np.linalg.lstsq(Z1, V, rcond=None)[0]
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
PAIRS = list(itertools.combinations(range(5), 2))
def stats(Pr, idx):
    y, Z = yb[idx], Zb[idx]; R = {t: resid(Z, Pr[t][idx]) for t in TYPES}
    same = np.array([[corr(R[TYPES[a]][:, d], R[TYPES[b]][:, d]) for d in range(5)] for a, b in PAIRS])     # 10 x 5
    diff = np.mean([corr(R[TYPES[a]][:, d1], R[TYPES[b]][:, d2]) for a, b in PAIRS for d1 in range(5) for d2 in range(5) if d1 != d2])
    absdiff = np.mean([abs(corr(R[TYPES[a]][:, d1], R[TYPES[b]][:, d2])) for a, b in PAIRS for d1 in range(5) for d2 in range(5) if d1 != d2])
    beyond = np.array([[corr(resid(np.column_stack([Z, y[:, d]]), Pr[TYPES[a]][idx][:, [d]])[:, 0],
                             resid(np.column_stack([Z, y[:, d]]), Pr[TYPES[b]][idx][:, [d]])[:, 0]) for d in range(5)] for a, b in PAIRS])
    acc = {t: ra.partial_r(y, Pr[t][idx], Z) for t in TYPES}
    expect = np.array([[acc[TYPES[a]][d] * acc[TYPES[b]][d] for d in range(5)] for a, b in PAIRS])
    return same, diff, absdiff, beyond, expect

def run(subset):
    Pr, rep = preds(subset); res = {}
    if subset == "all":
        stored = {t: ov[f"overlap|search+comment+like+purchase+watch|{t}|adj_seeds"] for t in TYPES}
        res["reproduction_max_abs_diff_per_seed_vs_stored_overlap"] = {t: float(np.abs(rep[t] - stored[t]).max()) for t in TYPES}
    res["accuracy_in_313_adj_mean_over_seeds"] = {t: [round(float(x), 4) for x in rep[t].mean(0)] for t in TYPES}
    full = np.arange(len(bal)); same, diff, absdiff, beyond, expect = stats(Pr, full)
    bi = ra.boot_idx(len(bal)); B_ = [stats(Pr, r) for r in bi]
    def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
    res["n"] = len(bal)
    res["primary_same_trait_diff_type"] = ci(same.mean(), [b[0].mean() for b in B_])
    res["pairs"] = {f"{TYPES[a]}-{TYPES[b]}": ci(same[k].mean(), [x[0][k].mean() for x in B_]) for k, (a, b) in enumerate(PAIRS)}
    res["traits"] = {d: ci(same[:, j].mean(), [x[0][:, j].mean() for x in B_]) for j, d in enumerate("NEOAC")}
    res["b_beyond_selfreport"] = ci(beyond.mean(), [x[3].mean() for x in B_])
    res["b_expected_if_only_via_selfreport"] = ci(expect.mean(), [x[4].mean() for x in B_])
    res["c_diff_trait_diff_type_signed"] = ci(diff, [x[1] for x in B_])
    res["c_same_minus_diff"] = ci(same.mean() - diff, [x[0].mean() - x[1] for x in B_])
    res["c_diff_trait_abs_descriptive"] = round(float(absdiff), 4)
    rng = np.random.default_rng(42); perm = []
    for _ in range(1000):
        Pp = {t: Pr[t][rng.permutation(len(bal))] for t in TYPES}; perm.append(stats(Pp, full)[0].mean())
    res["d_permutation"] = {"mean": round(float(np.mean(perm)), 4), "p2.5": round(float(np.percentile(perm, 2.5)), 4),
                            "p97.5": round(float(np.percentile(perm, 97.5)), 4), "share_ge_observed": float(np.mean(np.array(perm) >= same.mean()))}
    return res
out = {"all": run("all"), "gemonly_models": run("gem"), "checks": chk, "seconds": None}
out["seconds"] = round(time.time() - t0)
json.dump(out, open(sys.argv[2], "w"), indent=1); g("cp", sys.argv[2], f"{B}/results/amendment9_20261125/amendment9.json")
print(json.dumps({k: out["all"][k] for k in ("primary_same_trait_diff_type", "c_same_minus_diff", "b_beyond_selfreport", "b_expected_if_only_via_selfreport", "reproduction_max_abs_diff_per_seed_vs_stored_overlap")}))

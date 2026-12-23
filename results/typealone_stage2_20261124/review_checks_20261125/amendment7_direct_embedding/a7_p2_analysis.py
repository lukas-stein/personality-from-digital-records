"""Amendment 7, Part 2 scoring (full model)."""
import json, time, hashlib, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra
from sklearn.model_selection import KFold

B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/a7p2"); W.mkdir(parents=True, exist_ok=True)
DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; KS = [None, 64, 128, 256]; AS = [0.01, 0.1, 1, 10, 100, 300, 1000]; SEEDS = [0, 1, 2, 3, 4]
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
t0 = time.time(); chk = {}
pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet")
for n in ("llm_features.npz", "emb_full.npz"): pull(f"{B}/results_amend7/p2/{n}", W / n)
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str)
z = np.load(W / "llm_features.npz", allow_pickle=True); chk["llm_npz_keys"] = list(z.files)
idk = [k for k in ("user_ids", "ids", "user_id") if k in z.files][0]; xk = [k for k in ("X", "E", "features") if k in z.files][0]
lid = np.asarray(z[idk]).astype(str); XL = np.asarray(z[xk], dtype=np.float32).reshape(len(lid), -1)
D = {k: np.load(W / f"emb_{k}.npz", allow_pickle=True) for k in ("full",)}
dmap = {k: dict(zip(np.asarray(v["ids"]).astype(str), v["E"])) for k, v in D.items()}
users = [u for u in lid if u in s.index and s.loc[u, DOMC].notna().all() and u in dmap["full"]]
chk["n_llm_rows"] = len(lid); chk["n_used"] = len(users); chk["n_direct"] = {k: len(v) for k, v in dmap.items()}
pos = {u: i for i, u in enumerate(lid)}
K = {"llm": ra.gram(XL[[pos[u] for u in users]])}; del XL
for k in ("full",):
    X = np.stack([dmap[k][u] for u in users]).astype(np.float64); K[f"direct_{k}"] = X @ X.T
y = s.loc[users, DOMC].to_numpy(float); Zd = ra.demo_matrix(s.loc[users])
if "y" in z.files:
    yz = np.asarray(z["y"], float)[[pos[u] for u in users]]; chk["y_vs_npz_maxdiff"] = float(np.nanmax(np.abs(yz - y)))

def fold_preds(Kmat, Y, tr, te):
    """all (k, alpha) predictions for te from training tr, via one eigendecomposition."""
    Ktt = Kmat[np.ix_(tr, tr)]; rm = Ktt.mean(0); tm = Ktt.mean()
    Kc = Ktt - rm[None, :] - rm[:, None] + tm
    Kte = Kmat[np.ix_(te, tr)]; Kte_c = Kte - Kte.mean(1)[:, None] - rm[None, :] + tm
    lam, V = np.linalg.eigh(Kc); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    keep = lam > 1e-8 * lam[0]; lam, V = lam[keep], V[:, keep]
    ym = Y[tr].mean(0); A = Kte_c @ V; Bm = V.T @ (Y[tr] - ym)
    out = {}
    for k in KS:
        kk = len(lam) if k is None else min(k, len(lam))
        for a in AS: out[(k, a)] = ym + (A[:, :kk] / (lam[:kk] + a)) @ Bm[:kk]
    return out
def nested(Kmat, Y, seed):
    P = np.zeros_like(Y); picks = []
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Y):
        inner = {c: np.zeros((len(tr), Y.shape[1])) for c in [(k, a) for k in KS for a in AS]}
        for itr, ite in KFold(5, shuffle=True, random_state=seed).split(tr):
            for c, v in fold_preds(Kmat, Y, tr[itr], tr[ite]).items(): inner[c][ite] = v
        best = max(inner, key=lambda c: ra.r_cols(Y[tr], inner[c]).mean())
        picks.append([best[0], best[1]]); P[te] = fold_preds(Kmat, Y, tr, te)[best]
    return P, picks
pred, picks = {}, {}
for rd, Km in K.items():
    pred[rd] = {}
    for sd in SEEDS + [ra.BSEED]:
        pred[rd][sd], pk = nested(Km, y, sd)
        if sd == ra.BSEED: picks[rd] = pk
    print(rd, "done", round(time.time() - t0), flush=True)
bi = ra.boot_idx(len(y))
def ci(pt, d, e42):   # decisive convention: interval = point + percentiles(draw - seed-42 estimate)
    d = np.asarray(d) - e42; return [round(float(pt), 4), round(float(pt + np.percentile(d, 2.5)), 4), round(float(pt + np.percentile(d, 97.5)), 4), round(float(e42), 4)]
res = {"n": len(users), "seeds": SEEDS, "picks_seed42": picks, "readers": {}}
st = {}
for rd in K:
    raw_pt = np.mean([ra.r_cols(y, pred[rd][sd]) for sd in SEEDS], 0); adj_pt = np.mean([ra.partial_r(y, pred[rd][sd], Zd) for sd in SEEDS], 0)
    braw = ra.boot_r(y, pred[rd][ra.BSEED], bi); badj = ra.boot_partial(y, pred[rd][ra.BSEED], Zd, bi)
    e_raw = ra.r_cols(y, pred[rd][ra.BSEED]); e_adj = ra.partial_r(y, pred[rd][ra.BSEED], Zd)
    st[rd] = (raw_pt, adj_pt, braw, badj, e_raw, e_adj)
    res["readers"][rd] = {"mean_r_raw": ci(raw_pt.mean(), braw.mean(1), e_raw.mean()), "mean_r_adj": ci(adj_pt.mean(), badj.mean(1), e_adj.mean()),
                          "per_trait_raw": [round(float(x), 4) for x in raw_pt], "per_trait_adj": [round(float(x), 4) for x in adj_pt]}
for a, b in (("llm", "direct_full"),):
    res[f"{a}_minus_{b}"] = {"raw": ci(st[a][0].mean() - st[b][0].mean(), st[a][2].mean(1) - st[b][2].mean(1), st[a][4].mean() - st[b][4].mean()),
                             "adj": ci(st[a][1].mean() - st[b][1].mean(), st[a][3].mean(1) - st[b][3].mean(1), st[a][5].mean() - st[b][5].mean())}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
(W / "a7_p2.json").write_text(json.dumps(res, indent=1)); g("cp", str(W / "a7_p2.json"), f"{B}/results_amend7/p2_results/a7_p2.json")
print(json.dumps(res))

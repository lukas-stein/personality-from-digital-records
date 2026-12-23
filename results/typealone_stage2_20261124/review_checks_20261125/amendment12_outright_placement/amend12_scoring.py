"""Amendment 12 scoring: outright placement."""
import json, time, hashlib, subprocess, sys, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA

B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/a12"); W.mkdir(parents=True, exist_ok=True)
TYPES = os.getenv("A12_TYPES", "search,comment,like,purchase,watch").split(","); DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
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

# LLM-mediated features, as the decisive chain
QIDS = None; rows = {t: {} for t in TYPES}
for un in (W / "units.txt").read_text().split():
    _, t, src = un.split("__")
    if t not in TYPES: continue
    p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
    z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
    if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
    E = z["E"][[zq.index(q) for q in QIDS]]
    for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
        if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1)
    p.unlink()
for t in TYPES:
    ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
    E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
    for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1)

# placements (answers only), columns in DOMC order N, E, O, A, C
place = {}
for t in TYPES:
    pull(f"{B}/results_amend12/placement_{t}.parquet", W / f"pl_{t}.parquet"); d = pd.read_parquet(W / f"pl_{t}.parquet"); d.index = d.index.astype(str)
    chk[f"{t}_placements"] = int(len(d)); chk[f"{t}_parse_failures"] = int((~d["ok"].astype(bool)).sum()); chk[f"{t}_retries_used"] = int((d["tries"] > 1).sum())
    d = d[d["ok"].astype(bool)]; place[t] = {u: d.loc[u, ["N", "E", "O", "A", "C"]].to_numpy(float) for u in d.index}
data = {}
for t in TYPES:
    users = sorted(u for u in rows[t] if u in s.index and u in place[t])
    chk[f"{t}_n"] = len(users); chk[f"{t}_dropped_no_valid_placement"] = sum(1 for u in rows[t] if u in s.index and u not in place[t])
    XL = np.stack([rows[t][u] for u in users]).astype(np.float32); XP = np.stack([place[t][u] for u in users])
    y = s.loc[users, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[users])
    KL = ra.gram(XL); del XL
    data[t] = dict(u=np.array(users), y=y, Z=Z, KL=KL, XP=XP)
del rows
chk["n_per_type"] = {t: len(data[t]["u"]) for t in TYPES}
chk["decisive_n_expected"] = {"search": 913, "comment": 796, "like": 819, "purchase": 813, "watch": 813}

GRID_P = [None, 64, 128, 256]; GRID_A = [0.01, 0.1, 1, 10, 100, 300, 1000]
def fold_preds(Kmat, Y, tr, te):
    """all (components, alpha) predictions for te from training tr, from one eigendecomposition of the centred training
    Gram matrix; identical to PCA fitted on the training rows + sklearn Ridge with intercept ("none" = all components)."""
    Ktt = Kmat[np.ix_(tr, tr)]; rm = Ktt.mean(0); tm = Ktt.mean(); Kc = Ktt - rm[None, :] - rm[:, None] + tm
    Kte = Kmat[np.ix_(te, tr)]; Kte_c = Kte - Kte.mean(1)[:, None] - rm[None, :] + tm
    lam, V = np.linalg.eigh(Kc); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    keep = lam > 1e-8 * lam[0]; lam, V = lam[keep], V[:, keep]
    ym = Y[tr].mean(0); A = Kte_c @ V; Bm = V.T @ (Y[tr] - ym); out = {}
    for k in GRID_P:
        kk = len(lam) if k is None else min(k, len(lam))
        for a in GRID_A: out[(k, a)] = ym + (A[:, :kk] / (lam[:kk] + a)) @ Bm[:kk]
    return out
def oof_nested(Kmat, Y, seed):
    P = np.zeros_like(Y); picks = []
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Y):
        inner = {}
        for itr, ite in KFold(5, shuffle=True, random_state=seed).split(tr):
            for c, v in fold_preds(Kmat, Y, tr[itr], tr[ite]).items(): inner.setdefault(c, np.zeros((len(tr), Y.shape[1])))[ite] = v
        best = max(inner, key=lambda c: ra.r_cols(Y[tr], inner[c]).mean())   # dict order = grid order; first best wins
        picks.append(best); P[te] = fold_preds(Kmat, Y, tr, te)[best]
    return P, picks

from sklearn.linear_model import LinearRegression
def oof_lin(X, Y, seed):
    P = np.zeros_like(Y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Y):
        P[te] = LinearRegression().fit(X[tr], Y[tr]).predict(X[te])
    return P
pred = {}
for t in TYPES:
    d = data[t]; pred[t] = {}
    pred[t]["llm"] = {sd: ra.oof(d["KL"], d["y"], sd) for sd in SEEDS + [ra.BSEED]}
    pred[t]["place"] = {sd: d["XP"] for sd in SEEDS + [ra.BSEED]}
    pred[t]["place_lin"] = {sd: oof_lin(d["XP"], d["y"], sd) for sd in SEEDS + [ra.BSEED]}
    print(t, "predicted", round(time.time() - t0), flush=True)
READERS = ["llm", "place", "place_lin"]
union = sorted(set().union(*[set(data[t]["u"]) for t in TYPES])); rng = np.random.default_rng(ra.BSEED)
draws = rng.integers(0, len(union), size=(ra.NBOOT, len(union)))
res = {"n_per_type": chk["n_per_type"], "readers": READERS, "types": TYPES, "per_type": {}, "boot": {}}
cell_pt, cell_42, cell_dr = {}, {}, {}
for t in TYPES:
    d = data[t]; mem = np.isin(union, d["u"]); loc = np.cumsum(mem) - 1
    for rd in READERS:
        P = pred[t][rd]
        pt = np.array([ra.partial_r(d["y"], P[sd], d["Z"]) for sd in SEEDS]).mean(0)
        e42 = ra.partial_r(d["y"], P[ra.BSEED], d["Z"])
        dr = np.empty((ra.NBOOT, 5))
        for b, row in enumerate(draws):
            sel = loc[row[mem[row]]]; dr[b] = ra.partial_r(d["y"][sel], P[ra.BSEED][sel], d["Z"][sel])
        cell_pt[(t, rd)], cell_42[(t, rd)], cell_dr[(t, rd)] = pt, e42, dr
def ci(pt, dist, e42=None):
    """point and 95% interval; with e42 the draws are shifted to the point (decisive analysis convention):
    interval = point + percentiles(draw - seed-42 estimate)."""
    if e42 is None: return [round(float(pt), 4), round(float(np.percentile(dist, 2.5)), 4), round(float(np.percentile(dist, 97.5)), 4)]
    d = np.asarray(dist) - e42
    return [round(float(pt), 4), round(float(pt + np.percentile(d, 2.5)), 4), round(float(pt + np.percentile(d, 97.5)), 4), round(float(e42), 4)]
res["interval_convention"] = "unshifted: percentiles of seed-42 draws; *_shifted: point + percentiles(draw - seed-42 estimate), 4th value = seed-42 estimate"
for t in TYPES:
    res["per_type"][t] = {rd: {"mean_adj_r": ci(cell_pt[(t, rd)].mean(), cell_dr[(t, rd)].mean(1)),
                               "mean_adj_r_shifted": ci(cell_pt[(t, rd)].mean(), cell_dr[(t, rd)].mean(1), cell_42[(t, rd)].mean()),
                               "per_trait": [round(float(x), 4) for x in cell_pt[(t, rd)]]} for rd in READERS}
    for rd in READERS[1:]:
        res["per_type"][t][f"llm_minus_{rd}"] = ci(cell_pt[(t, "llm")].mean() - cell_pt[(t, rd)].mean(),
                                                    cell_dr[(t, "llm")].mean(1) - cell_dr[(t, rd)].mean(1))
        res["per_type"][t][f"llm_minus_{rd}_shifted"] = ci(cell_pt[(t, "llm")].mean() - cell_pt[(t, rd)].mean(),
                                                    cell_dr[(t, "llm")].mean(1) - cell_dr[(t, rd)].mean(1), cell_42[(t, "llm")].mean() - cell_42[(t, rd)].mean())
for rd in READERS[1:]:
    res[f"avg_over_types_llm_minus_{rd}"] = ci(np.mean([cell_pt[(t, "llm")].mean() - cell_pt[(t, rd)].mean() for t in TYPES]),
                                               np.mean([cell_dr[(t, "llm")].mean(1) - cell_dr[(t, rd)].mean(1) for t in TYPES], 0))
    res[f"avg_over_types_llm_minus_{rd}_shifted"] = ci(np.mean([cell_pt[(t, "llm")].mean() - cell_pt[(t, rd)].mean() for t in TYPES]),
                                               np.mean([cell_dr[(t, "llm")].mean(1) - cell_dr[(t, rd)].mean(1) for t in TYPES], 0),
                                               np.mean([cell_42[(t, "llm")].mean() - cell_42[(t, rd)].mean() for t in TYPES]))
for rd in READERS:
    res[f"avg_over_types_{rd}"] = ci(np.mean([cell_pt[(t, rd)].mean() for t in TYPES]), np.mean([cell_dr[(t, rd)].mean(1) for t in TYPES], 0))
    res[f"avg_over_types_{rd}_shifted"] = ci(np.mean([cell_pt[(t, rd)].mean() for t in TYPES]), np.mean([cell_dr[(t, rd)].mean(1) for t in TYPES], 0),
                                            np.mean([cell_42[(t, rd)].mean() for t in TYPES]))
# Tier A style band for each reader (max-|t| over 25 cells)
for rd in READERS:
    pt = np.stack([cell_pt[(t, rd)] for t in TYPES]); e42 = np.stack([cell_42[(t, rd)] for t in TYPES]); dr = np.stack([cell_dr[(t, rd)] for t in TYPES], 1)
    dev = dr - e42; sdv = dev.std(0, ddof=1); q = float(np.percentile(np.abs(dev / sdv).max((1, 2)), 95))
    lo, hi = pt - q * sdv, pt + q * sdv
    res[f"tierA_{rd}"] = {"r": pt.round(4).tolist(), "sim_lo": lo.round(4).tolist(), "sim_hi": hi.round(4).tolist(), "q": round(q, 3),
                          "count": int(((lo > 0) | (hi < 0)).sum()), "per_type": {t: int(((lo[i] > 0) | (hi[i] < 0)).sum()) for i, t in enumerate(TYPES)}}
# 313 contrast
bal = [u for u in bal if all(u in set(data[t]["u"]) for t in TYPES)]; chk["n_313_with_valid_placements"] = len(bal)
rb = np.random.default_rng(ra.BSEED).integers(0, len(bal), size=(ra.NBOOT, len(bal)))
for rd in READERS:
    pts, drs, e42s = {}, {}, {}
    for t in TYPES:
        d = data[t]; pos = {u: i for i, u in enumerate(d["u"])}; ii = np.array([pos[u] for u in bal])
        y, Z = d["y"][ii], d["Z"][ii]
        pts[t] = np.mean([ra.partial_r(y, pred[t][rd][sd][ii], Z).mean() for sd in SEEDS])
        P42 = pred[t][rd][ra.BSEED][ii]; drs[t] = np.array([ra.partial_r(y[r], P42[r], Z[r]).mean() for r in rb])
        e42s[t] = ra.partial_r(y, P42, Z).mean()
    c = lambda D: (D["comment"] + D["search"]) / 2 - (D["like"] + D["watch"]) / 2
    res[f"contrast313_{rd}"] = ci(c(pts), c(drs)); res[f"contrast313_{rd}_shifted"] = ci(c(pts), c(drs), c(e42s)); res[f"per_type313_{rd}"] = {t: round(float(pts[t]), 4) for t in TYPES}
res["agreement_place_vs_llm_per_type_trait"] = {t: [round(float(np.corrcoef(data[t]["XP"][:, j], np.mean([pred[t]["llm"][sd] for sd in SEEDS], 0)[:, j])[0, 1]), 4) for j in range(5)] for t in TYPES}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
(W / f"amendment12.json").write_text(json.dumps(res, indent=1)); g("cp", str(W / f"amendment12.json"), f"{B}/results_amend12/scoring/amendment12.json")
print(json.dumps({k: v for k, v in res.items() if not k.startswith("tierA") and k != "per_type"}))
print(json.dumps({t: {rd: res["per_type"][t][rd]["mean_adj_r"] for rd in READERS} for t in TYPES}))

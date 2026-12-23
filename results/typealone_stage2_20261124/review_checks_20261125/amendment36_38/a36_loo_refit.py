"""Amendment 36: refitted intervals for the leave-one-out figure."""
import json, os, sys, time, subprocess, hashlib
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A36_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

W = Path(os.getenv("A36_W", "/mnt/secure/a36")); W.mkdir(parents=True, exist_ok=True)
REFD = Path(os.getenv("A36_REF", "/mnt/secure/ref")); INP = Path(os.getenv("A36_INPUTS", "/mnt/secure/a38/analysis_inputs.parquet"))
NPROC = int(os.getenv("A36_NPROC", os.cpu_count() or 1)); B = "gs://BUCKET_NAME/results_amend36_38"
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOM = list("NEOAC"); CONDS = ["all"] + [f"no_{t}" for t in TYPES]
SEED, NDRAW_PUB, NREFIT, CHUNK = 42, 2000, 1000, 250
PUBLISHED = {"comment": (0.053347605899889794, 0.015258751808874767, 0.09234966208008659),
             "search": (0.03896054572629959, 0.006545428207549427, 0.07365917012353876),
             "purchase": (0.018642791632180633, -0.011994165979017687, 0.04936885430371784),
             "like": (0.011189392693851608, -0.017001438716723154, 0.038571041384268985),
             "watch": (-0.0013442032970239493, -0.02386219136681817, 0.021514359566636318)}
def r4(x): return None if x is None or not np.isfinite(x) else round(float(x), 4)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def corr_per_trait(y, p, rows):                       # verbatim logic of 12_shap_datatype_value.corr_per_trait
    a = y[rows].astype(np.float64); b = p[rows].astype(np.float64)
    a = a - a.mean(axis=-2, keepdims=True); b = b - b.mean(axis=-2, keepdims=True)
    den = np.sqrt((a * a).sum(axis=-2) * (b * b).sum(axis=-2))
    return np.divide((a * b).sum(axis=-2), den, out=np.zeros_like(den), where=den > 0)

def published_oof(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED); P = np.zeros_like(y, dtype=np.float32)
    for tr, te in kf.split(X):
        red = PCA(n_components=min(64, len(tr), X.shape[1]), random_state=SEED); Xt = red.fit_transform(X[tr])
        m = Ridge(alpha=100.0).fit(Xt, y[tr]); P[te] = m.predict(red.transform(X[te]))
    return P

def gram_oof(K, y):
    P = np.zeros_like(y, dtype=float)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(y):
        Ztr, Zte = ra.pca_scores(K, tr, te, 64); P[te] = Ridge(alpha=100.0).fit(Ztr, y[tr]).predict(Zte)
    return P

G = {}
def _init(wk):
    global G
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    G = {c: np.load(Path(wk) / f"K_{c}.npy", mmap_mode="r") for c in CONDS}
    G["y"] = np.load(Path(wk) / "y.npy"); G["Z"] = np.load(Path(wk) / "Z.npy"); G["rows"] = np.load(Path(wk) / "refit_rows.npy", mmap_mode="r")

def job(b):
    row = np.asarray(G["rows"][b]); y, Z = G["y"], G["Z"]
    up = np.unique(row); fold_of = np.empty(len(y), int)
    for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(up)): fold_of[up[te]] = k
    f = fold_of[row]; ys, Zs = y[row], Z[row]; raw, par = {}, {}
    for c in CONDS:
        K = np.asarray(G[c]); P = np.zeros((len(row), 5))
        for k in range(5):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
            Ztr, Zte = ra.pca_scores(K, row[tr], row[te], 64); P[te] = Ridge(alpha=100.0).fit(Ztr, ys[tr]).predict(Zte)
        raw[c] = ra.r_cols(ys, P)
        try: par[c] = ra.partial_r(ys, P, Zs)
        except np.linalg.LinAlgError: par[c] = np.full(5, np.nan)
    return b, np.stack([raw[c] for c in CONDS]), np.stack([par[c] for c in CONDS])

def ivals(pt, draws):
    d = np.asarray(draws, float); d = d[np.isfinite(d)]
    plain = [r4(pt), r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]
    cen = d - d.mean(); rec = [r4(pt), r4(pt + np.percentile(cen, 2.5)), r4(pt + np.percentile(cen, 97.5))]
    return {"plain": plain, "recentred": rec, "mean_shift_of_draws": r4(d.mean() - pt)}
def ex0(c): return c[1] is not None and (c[1] > 0 or c[2] < 0)

def main():
    t0 = time.time(); res = {"amendment": 36, "status": "exploratory", "types": TYPES, "domains": DOM, "conditions": CONDS}
    out = W / "amendment36.json"
    runs = {}
    for c in CONDS:
        p = REFD / f"balanced10__ablation_{c}__ipip120.npz"; z = np.load(p, allow_pickle=True)
        runs[c] = dict(X=z["X"].astype(np.float32), y=z["y"].astype(np.float32), u=pd.Index(z["user_ids"].astype(str)), sha16=sha(p)[:16])
    shared = runs["all"]["u"]
    for c in CONDS: shared = shared.intersection(runs[c]["u"])
    shared = shared.sort_values()
    for c in CONDS:
        o = runs[c]["u"].get_indexer(shared); runs[c]["X"] = runs[c]["X"][o]; runs[c]["y"] = runs[c]["y"][o]
        assert np.allclose(runs[c]["y"], runs["all"]["y"], equal_nan=True)
    y = runs["all"]["y"]; n = len(shared)
    s = pd.read_parquet(INP); s.index = s.index.astype(str)
    Z = ra.demo_matrix(s.reindex(shared)); res["checks"] = {"n": n, "file_sha16": {c: runs[c]["sha16"] for c in CONDS},
                                                          "demographics_missing": int(np.isnan(Z).any(1).sum())}
    # ---- 1. reproduction
    P = {c: published_oof(runs[c]["X"], y) for c in CONDS}
    rng = np.random.default_rng(SEED); dd = {t: [] for t in TYPES}; rows_all = []; done = 0
    while done < NDRAW_PUB:
        bt = min(CHUNK, NDRAW_PUB - done); rows = rng.integers(0, n, size=(bt, n)); rows_all.append(rows)
        v = {c: corr_per_trait(y, P[c], rows).mean(axis=-1) for c in CONDS}
        for t in TYPES: dd[t].append(v["all"] - v[f"no_{t}"])
        done += bt
    rows_all = np.concatenate(rows_all)
    pt_raw = {c: ra.r_cols(y.astype(float), P[c].astype(float)) for c in CONDS}
    rep, mx = {}, 0.0
    for t in TYPES:
        d = np.concatenate(dd[t]); lo, hi = np.quantile(d, [0.025, 0.975]); val = pt_raw["all"].mean() - pt_raw[f"no_{t}"].mean()
        now = (float(val), float(lo), float(hi)); rep[t] = {"recomputed": [r4(x) for x in now], "published": [r4(x) for x in PUBLISHED[t]]}
        mx = max(mx, max(abs(a - b) for a, b in zip(now, PUBLISHED[t])))
    res["reproduction"] = {"per_type": rep, "max_abs_diff": round(mx, 6), "within_0.001": bool(mx <= 0.001),
                           "recipe": "12_shap_datatype_value.py per-coalition: sklearn PCA 64 (random_state 42), Ridge 100, KFold 5 shuffle seed 42, pooled OOF, unadjusted mean r over 5 domains; 2,000 paired draws default_rng(42)"}
    if mx > 0.001:
        res["stopped"] = "reproduction failed: nothing else computed"; out.write_text(json.dumps(res, indent=1))
        subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment36.json"]); print(json.dumps(res["reproduction"])); return
    # ---- 2. refit bootstrap
    Kg = {}
    for c in CONDS:
        Kg[c] = ra.gram(runs[c]["X"]); np.save(W / f"K_{c}.npy", Kg[c]); runs[c]["X"] = None
    np.save(W / "y.npy", y.astype(float)); np.save(W / "Z.npy", Z); np.save(W / "refit_rows.npy", rows_all[:NREFIT])
    Pg = {c: gram_oof(Kg[c], y.astype(float)) for c in CONDS}
    res["checks"]["gram_pca_point_vs_sklearn_point_max_abs_diff_mean_r"] = r4(max(abs(ra.r_cols(y.astype(float), Pg[c]).mean() - pt_raw[c].mean()) for c in CONDS))
    pt_par = {c: ra.partial_r(y.astype(float), P[c].astype(float), Z) for c in CONDS}
    RAW = np.empty((NREFIT, len(CONDS), 5)); PAR = np.empty_like(RAW); tb = time.time()
    with mp.get_context("spawn").Pool(NPROC, initializer=_init, initargs=(str(W),)) as pool:
        for k, (b, r_, p_) in enumerate(pool.imap_unordered(job, range(NREFIT))):
            RAW[b], PAR[b] = r_, p_
            if k % 100 == 0: print("refit draw", k, round(time.time() - t0), flush=True)
    # fixed-fit partial intervals on the published draws (fits held fixed)
    fixpar = {c: ra.boot_partial(y.astype(float), P[c].astype(float), Z, rows_all) for c in CONDS}
    fixraw = {c: ra.boot_r(y.astype(float), P[c].astype(float), rows_all) for c in CONDS}
    for lab, PT, DR, FX in (("unadjusted", pt_raw, RAW, fixraw), ("beyond_age_gender", pt_par, PAR, fixpar)):
        blk = {"condition_means": {}, "differences_mean": {}, "differences_type_domain": {}}
        for i, c in enumerate(CONDS):
            blk["condition_means"][c] = {**ivals(PT[c].mean(), DR[:, i, :].mean(1)),
                                         "fixed_fit": [r4(PT[c].mean()), r4(np.percentile(FX[c].mean(1), 2.5)), r4(np.percentile(FX[c].mean(1), 97.5))]}
        for j, t in enumerate(TYPES):
            ci_ = CONDS.index(f"no_{t}"); pt = PT["all"].mean() - PT[f"no_{t}"].mean(); dr = DR[:, 0, :].mean(1) - DR[:, ci_, :].mean(1)
            fx = FX["all"].mean(1) - FX[f"no_{t}"].mean(1)
            blk["differences_mean"][t] = {**ivals(pt, dr), "fixed_fit": [r4(pt), r4(np.percentile(fx, 2.5)), r4(np.percentile(fx, 97.5))]}
            blk["differences_type_domain"][t] = {}
            for k, d in enumerate(DOM):
                ptd = PT["all"][k] - PT[f"no_{t}"][k]; drd = DR[:, 0, k] - DR[:, ci_, k]; fxd = FX["all"][:, k] - FX[f"no_{t}"][:, k]
                blk["differences_type_domain"][t][d] = {**ivals(ptd, drd), "fixed_fit": [r4(ptd), r4(np.percentile(fxd, 2.5)), r4(np.percentile(fxd, 97.5))]}
        res[lab] = blk
    res["n_refit_draws"] = NREFIT; res["n_refit_draws_failed_partial"] = int(np.isnan(PAR).any((1, 2)).sum())
    rd = {}
    for t in TYPES:
        u = res["unadjusted"]["differences_mean"][t]; p_, r_ = ex0(u["plain"]), ex0(u["recentred"])
        rd[t] = ("both conventions exclude zero: removal costs accuracy" if p_ and r_ else
                 "conventions disagree (plain " + ("excludes" if p_ else "includes") + " zero, recentred " + ("excludes" if r_ else "includes") + " zero)" if p_ != r_ else
                 "neither excludes zero")
    keep = [t for t in ("comment", "search") if rd[t].startswith("both")]
    res["reading"] = {"per_type_unadjusted": rd,
                      "sentence_comments_search": ("kept for " + ", ".join(keep)) if keep else
                      ("withdrawn: the figure shows no separable contribution of any single type at this sample size"
                       if not any(ex0(res["unadjusted"]["differences_mean"][t]["plain"]) or ex0(res["unadjusted"]["differences_mean"][t]["recentred"]) for t in ("comment", "search"))
                       else "the conventions disagree for at least one of comments, search; the paper says so"),
                      "rule": "recentred refit intervals are printed for the leave-one-out figure; fixed-fit and plain go to the SI"}
    res["seconds_refit"] = round(time.time() - tb); res["seconds"] = round(time.time() - t0)
    out.write_text(json.dumps(res, indent=1))
    subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment36.json"])
    for c in CONDS: (W / f"K_{c}.npy").unlink(missing_ok=True)
    print(json.dumps({"reproduction": res["reproduction"]["within_0.001"], "reading": res["reading"]}))

if __name__ == "__main__":
    main()

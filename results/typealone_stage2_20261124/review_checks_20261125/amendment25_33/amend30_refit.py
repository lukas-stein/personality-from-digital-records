"""Amendment 30: refitted intervals for all 25 cells."""
import json, time, hashlib, subprocess, sys, os, argparse, shutil
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A30_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A30_W", "/mnt/secure/a30")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A30_LOCAL") == "1"; NPROC = int(os.getenv("A30_NPROC", os.cpu_count() or 1))
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
CACHE = W / "a21_cache"; PERM_CHUNK = 50; OVERLAP_SHA = "00d6c4f6a9af553df6a36b6faabb3b419cc68a16eb667ac58821fee662fd4456"
SET_C = "cohorts|search+comment+like+purchase+watch"; SET_O = "overlap|search+comment+like+purchase+watch"
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    if LOCAL: assert Path(dst).exists(), f"synthetic input missing: {dst}"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)

# ------------------------------------------------------------------ assembly (as a7_p1_analysis.py), cached without ids
def assemble():
    if (CACHE / "DONE").exists(): return json.loads((CACHE / "DONE").read_text())
    shutil.rmtree(CACHE, ignore_errors=True); CACHE.mkdir(parents=True)
    chk = {}
    pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
    chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
    if not LOCAL:
        assert chk["freeze_sha16"] == "6adc19808bb2147b"
        g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str); s = s[s[DOMC].notna().all(axis=1)]
    QIDS = None; rows = {t: {} for t in TYPES}
    for un in (W / "units.txt").read_text().split():
        _, t, src = un.split("__"); p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
        z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
        if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
        E = z["E"][[zq.index(q) for q in QIDS]]
        for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
            if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1)
        if not LOCAL: p.unlink()
    for t in TYPES:
        ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
        E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
        for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1)
    for (t, u) in want: assert u in rows[t]
    users = {t: sorted(u for u in rows[t] if u in s.index) for t in TYPES}
    union = sorted(set().union(*users.values())); upos = {u: i for i, u in enumerate(union)}
    b313 = [u for u in bal if all(u in set(users[t]) for t in TYPES)]; bpos = {u: i for i, u in enumerate(b313)}   # sorted ids
    for t in TYPES:
        X = np.stack([rows[t][u] for u in users[t]]).astype(np.float32); rows[t] = None
        np.save(CACHE / f"{t}_K.npy", ra.gram(X)); del X
        np.save(CACHE / f"{t}_y.npy", s.loc[users[t], DOMC].to_numpy(float)); np.save(CACHE / f"{t}_Z.npy", ra.demo_matrix(s.loc[users[t]]))
        np.save(CACHE / f"{t}_upos.npy", np.array([upos[u] for u in users[t]])); np.save(CACHE / f"{t}_r313.npy", np.array([bpos.get(u, -1) for u in users[t]]))
    chk["n_per_type"] = {t: len(users[t]) for t in TYPES}; chk["n_union"] = len(union); chk["n_313"] = len(b313)
    if not LOCAL: chk["n_matches_decisive"] = chk["n_per_type"] == {"search": 913, "comment": 796, "like": 819, "purchase": 813, "watch": 813}
    (CACHE / "DONE").write_text(json.dumps(chk)); return chk

def load(t, k, mm=False): return np.load(CACHE / f"{t}_{k}.npy", mmap_mode="r" if mm else None)

# ------------------------------------------------------------------ fold-wise ridge operators
def build_M(arg):
    """M with P = M y for split seed sd: rows te, columns tr = (Zte - mean(Ztr)) (Ztr_c'Ztr_c + alpha I)^-1 Ztr_c' + 1/n_tr,
    the closed form of sklearn Ridge(alpha, intercept) on ra.pca_scores; returns the max deviation from ra.oof."""
    t, sd = arg; K = load(t, "K"); y = load(t, "y"); n = len(y); M = np.zeros((n, n))
    for tr, te in KFold(ra.K, shuffle=True, random_state=sd).split(y):
        Ztr, Zte = ra.pca_scores(K, tr, te); m = Ztr.mean(0); Zc = Ztr - m
        A = np.linalg.solve(Zc.T @ Zc + ra.ALPHA * np.eye(Zc.shape[1]), Zc.T)
        M[np.ix_(te, tr)] = (Zte - m) @ A + 1.0 / len(tr)
    np.save(CACHE / f"{t}_M{sd}.npy", M)
    return arg, float(np.abs(M @ y - ra.oof(K, y, sd)).max())

def _init():
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass

def perm_stats(t, perms):
    """mean over the 20 splits of the partial r for each permutation (rows of perms: index arrays); (len(perms), 5)."""
    y = load(t, "y"); Z = load(t, "Z"); n = len(y); Bc = len(perms)
    Z1 = np.column_stack([np.ones(n), Z]); Gi = np.linalg.inv(Z1.T @ Z1); RY = ra.resid(Z, y); nRY = np.sqrt((RY ** 2).sum(0))
    Yp = np.stack([y[p] for p in perms], 1)                    # n, Bc, 5
    RYp = np.stack([RY[p] for p in perms], 1); Z1p = np.stack([Z1[p] for p in perms], 0)   # n,Bc,5 / Bc,n,5
    acc = np.zeros((Bc, 5))
    for sd in SEEDS:
        M = load(t, f"M{sd}", mm=True)
        P = (M @ Yp.reshape(n, -1)).reshape(n, Bc, 5)
        num = np.einsum("nbj,nbj->bj", RYp, P)
        C = np.einsum("bnk,nbj->bkj", Z1p, P); quad = np.einsum("bkj,kl,blj->bj", C, Gi, C)
        acc += num / (nRY[None, :] * np.sqrt((P ** 2).sum(0) - quad))
    return acc / len(SEEDS)

def job_perm(arg):
    t, ti, b0, cnt = arg; n = len(load(t, "y", mm=True))
    perms = [np.random.default_rng([42, ti, b]).permutation(n) for b in range(b0, b0 + cnt)]
    return arg, perm_stats(t, perms)

def job_boot(b):
    """one refit bootstrap draw: per type the five partial r on the drawn cohort and the 313 members' mean partial r."""
    row = np.load(CACHE / "draws.npy", mmap_mode="r")[b]; cells = np.empty((5, 5)); m313 = np.empty(5)
    nu = int(np.load(CACHE / "n_union.npy"))
    for i, t in enumerate(TYPES):
        K = load(t, "K", mm=True); y = load(t, "y"); Z = load(t, "Z"); upos = load(t, "upos"); r313 = load(t, "r313")
        loc = np.full(nu, -1); loc[upos] = np.arange(len(upos))
        sel = loc[row]; sel = sel[sel >= 0]                    # drawn rows of this type (with multiplicity)
        up = np.unique(sel); fold_of = np.empty(len(y), int)
        for k, (_, te) in enumerate(KFold(ra.K, shuffle=True, random_state=ra.BSEED).split(up)): fold_of[up[te]] = k
        f = fold_of[sel]; P = np.zeros((len(sel), 5)); ys, Zs = y[sel], Z[sel]
        for k in range(ra.K):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
            Ztr, Zte = ra.pca_scores(np.asarray(K), sel[tr], sel[te]); P[te] = Ridge(alpha=ra.ALPHA).fit(Ztr, ys[tr]).predict(Zte)
        cells[i] = ra.partial_r(ys, P, Zs); m = r313[sel] >= 0
        m313[i] = ra.partial_r(ys[m], P[m], Zs[m]).mean()
    return b, cells, m313

CON = lambda D: (D[1] + D[0]) / 2 - (D[2] + D[4]) / 2          # TYPES order: search, comment, like, purchase, watch
def pct_int(pt, dr, e42):
    d = np.asarray(dr) - e42; lo, hi = pt + np.percentile(d, 2.5), pt + np.percentile(d, 97.5)
    return [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4), round(float(e42), 4)], float(hi - lo)

A21_REFIT = {"search": [0.1642, 0.0732, 0.1638], "comment": [0.159, 0.0723, 0.1788], "like": [0.0513, -0.0191, 0.0957],
             "purchase": [0.1154, 0.0312, 0.1385], "watch": [0.0705, -0.0217, 0.0904], "contrast313": [0.1262, 0.0237, 0.1745]}
def r4(x): return round(float(x), 4)
def plain(pt, dr, e42): d = np.asarray(dr) - e42; return [r4(pt), r4(pt + np.percentile(d, 2.5)), r4(pt + np.percentile(d, 97.5))]
def recent(pt, dr): d = np.asarray(dr) - np.mean(dr); return [r4(pt), r4(pt + np.percentile(d, 2.5)), r4(pt + np.percentile(d, 97.5))]
def ex0(c): return bool(c[1] > 0 or c[2] < 0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, required=True); a = ap.parse_args()
    t0 = time.time(); chk = assemble(); chk["local_synthetic"] = LOCAL; chk["nproc"] = NPROC
    nu = chk["n_union"]; np.save(CACHE / "n_union.npy", np.array(nu)); ctx = mp.get_context("spawn")
    if (CACHE / "M_DONE").exists(): mdev = float((CACHE / "M_DONE").read_text())
    else:
        with ctx.Pool(NPROC, initializer=_init) as pool: mdev = max(d for _, d in pool.map(build_M, [(t, sd) for t in TYPES for sd in SEEDS + [ra.BSEED]]))
        assert mdev < 1e-8, f"ridge operator does not reproduce ra.oof: {mdev}"; (CACHE / "M_DONE").write_text(repr(mdev))
    chk["max_abs_dev_M_vs_oof"] = mdev
    T = {t: perm_stats(t, [np.arange(chk["n_per_type"][t])])[0] for t in TYPES}          # point: mean over the 20 splits
    np.save(CACHE / "draws.npy", np.random.default_rng(ra.BSEED).integers(0, nu, size=(ra.NBOOT, nu)))
    tb = time.time(); cells = np.empty((a.draws, 5, 5)); m313 = np.empty((a.draws, 5))
    with ctx.Pool(NPROC, initializer=_init) as pool:
        for k, (b, c_, m_) in enumerate(pool.imap_unordered(job_boot, range(a.draws))):
            cells[b], m313[b] = c_, m_
            if k % 100 == 0: print("draw", k, "/", a.draws, round(time.time() - t0), flush=True)
    P42 = {t: load(t, f"M{ra.BSEED}") @ load(t, "y") for t in TYPES}
    e42c = {t: ra.partial_r(load(t, "y"), P42[t], load(t, "Z")) for t in TYPES}
    n3 = chk["n_313"]; o = {}
    for t in TYPES:
        y, Z, r313 = load(t, "y"), load(t, "Z"), load(t, "r313"); ii = np.argsort(np.where(r313 >= 0, r313, 10 ** 9))[:n3]
        Ps = [load(t, f"M{sd}") @ y for sd in SEEDS]
        o[t] = {"pt": np.mean([ra.partial_r(y[ii], P[ii], Z[ii]).mean() for P in Ps]), "e42": ra.partial_r(y[ii], P42[t][ii], Z[ii]).mean()}
    res = {"amendment": 30, "status": "exploratory", "real_data": not LOCAL, "n_refit_draws": a.draws, "types": TYPES, "traits": list("NEOAC"),
           "n_per_type": chk["n_per_type"], "n_313": n3, "cells": {}, "type_means": {}}
    for i, t in enumerate(TYPES):
        res["cells"][t] = {d: {"plain": plain(T[t][j], cells[:, i, j], e42c[t][j]), "recentred": recent(T[t][j], cells[:, i, j])} for j, d in enumerate("NEOAC")}
        res["type_means"][t] = {"plain": plain(T[t].mean(), cells[:, i, :].mean(1), e42c[t].mean()), "recentred": recent(T[t].mean(), cells[:, i, :].mean(1)),
                                "draw_mean_minus_seed42": r4(cells[:, i, :].mean(1).mean() - e42c[t].mean())}
    CON = lambda D: (D[1] + D[0]) / 2 - (D[2] + D[4]) / 2
    cpt, ce42, cdr = CON([o[t]["pt"] for t in TYPES]), CON([o[t]["e42"] for t in TYPES]), CON([m313[:, i] for i in range(5)])
    res["contrast313"] = {"plain": plain(cpt, cdr, ce42), "recentred": recent(cpt, cdr), "draw_mean_minus_seed42": r4(cdr.mean() - ce42)}
    rep = {t: [res["type_means"][t]["plain"], A21_REFIT[t]] for t in TYPES}; rep["contrast313"] = [res["contrast313"]["plain"], A21_REFIT["contrast313"]]
    mx = max(abs(x - y) for a_, b_ in rep.values() for x, y in zip(a_, b_))
    res["reproduction_amendment21"] = {"pairs_recomputed_stored": rep, "max_abs_diff": r4(mx), "within_1e-4": bool(mx <= 1e-4)}
    Tm = np.stack([T[t] for t in TYPES]); dev = cells - cells.mean(0); sd = dev.std(0, ddof=1)
    q = float(np.percentile(np.abs(dev / sd).reshape(a.draws, -1).max(1), 95)); lo, hi = Tm - q * sd, Tm + q * sd
    exc = (lo > 0) | (hi < 0)
    res["simultaneous_band_recentred"] = {"q": round(q, 3), "cells": {t: {d: [r4(Tm[i, j]), r4(lo[i, j]), r4(hi[i, j])] for j, d in enumerate("NEOAC")} for i, t in enumerate(TYPES)},
                                          "cells_excluding_zero": {t: [d for j, d in enumerate("NEOAC") if exc[i, j]] for i, t in enumerate(TYPES)},
                                          "count_cells_excluding_zero": int(exc.sum()), "permutation_count_amendment21": 12}
    both = {}
    for t in TYPES:
        p_, r_ = res["type_means"][t]["plain"], res["type_means"][t]["recentred"]
        both[t] = "above zero under refitting (both conventions exclude zero)" if (p_[1] > 0 and r_[1] > 0) else \
                  ("the conventions disagree: " + ("plain excludes zero, recentred includes zero" if p_[1] > 0 else "recentred excludes zero, plain includes zero") if (p_[1] > 0) != (r_[1] > 0) else "not shown above zero under refitting (both include zero)")
    p_, r_ = res["contrast313"]["plain"], res["contrast313"]["recentred"]
    both["contrast313"] = "above zero under refitting (both conventions exclude zero)" if (p_[1] > 0 and r_[1] > 0) else \
                          ("the conventions disagree" if (p_[1] > 0) != (r_[1] > 0) else "not shown above zero under refitting (both include zero)")
    res["reading"] = {"per_type_mean_and_contrast": both,
                      "rule": "the recentred refit intervals become the intervals printed for the type-alone comparison, the plain ones go to the SI; which cells count is decided by the permutation test of Amendment 21 (unchanged)"}
    res["checks"] = chk; res["refit_seconds"] = round(time.time() - tb); res["seconds"] = round(time.time() - t0)
    out = W / "amendment30.json"; out.write_text(json.dumps(res, indent=1))
    if not LOCAL: g("cp", str(out), f"{B}/results_amend25_33/amendment30.json")
    print(json.dumps({"reproduction": res["reproduction_amendment21"], "type_means": res["type_means"], "contrast313": res["contrast313"],
                      "band_count": res["simultaneous_band_recentred"]["count_cells_excluding_zero"], "seconds": res["seconds"]}))

if __name__ == "__main__":
    main()

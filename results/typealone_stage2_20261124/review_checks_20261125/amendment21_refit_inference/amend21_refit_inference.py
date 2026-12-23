"""Amendment 21: inference with refitting."""
import json, time, hashlib, subprocess, sys, os, argparse, shutil
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A21_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A21_W", "/mnt/secure/a21")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A21_LOCAL") == "1"; NPROC = int(os.getenv("A21_NPROC", os.cpu_count() or 1))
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

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--time-probe", action="store_true")
    ap.add_argument("--perms", type=int); ap.add_argument("--draws", type=int)
    a = ap.parse_args()
    if not a.time_probe and (a.perms is None or a.draws is None): ap.error("run mode needs --perms N and --draws N stated explicitly (run --time-probe first)")
    if a.draws is not None and not 1 <= a.draws <= 1000: ap.error("--draws must be 1..1000 (rule: 1,000, fewer if over about one hour)")
    t0 = time.time(); chk = assemble(); chk["local_synthetic"] = LOCAL; chk["nproc"] = NPROC; t_asm = time.time() - t0
    nu = chk["n_union"]; np.save(CACHE / "n_union.npy", np.array(nu))
    ctx = mp.get_context("spawn")
    # operators (and the check that they reproduce the decisive out-of-fold predictions)
    t1 = time.time()
    if (CACHE / "M_DONE").exists(): mdev = float((CACHE / "M_DONE").read_text())
    else:
        with ctx.Pool(NPROC, initializer=_init) as pool: mdev = max(d for _, d in pool.map(build_M, [(t, sd) for t in TYPES for sd in SEEDS + [ra.BSEED]]))
        assert mdev < 1e-8, f"ridge operator does not reproduce ra.oof: {mdev}"; (CACHE / "M_DONE").write_text(repr(mdev))
    chk["max_abs_dev_M_vs_oof"] = mdev
    t_M = time.time() - t1
    # observed statistics (identity permutation through the same code path) and published-style fixed-prediction quantities
    T = {t: perm_stats(t, [np.arange(chk["n_per_type"][t])])[0] for t in TYPES}
    for t in TYPES:
        y = load(t, "y"); Z = load(t, "Z"); direct = np.mean([ra.partial_r(y, load(t, f"M{sd}") @ y, Z) for sd in SEEDS], 0)
        assert np.abs(direct - T[t]).max() < 1e-10
    np.save(CACHE / "draws.npy", np.random.default_rng(ra.BSEED).integers(0, nu, size=(ra.NBOOT, nu)))

    if a.time_probe:
        nch = -(-2 * NPROC // 5) * 5; jobs = [(TYPES[j % 5], j % 5, (j // 5) * PERM_CHUNK, PERM_CHUNK) for j in range(nch)]
        tp = time.time()
        with ctx.Pool(NPROC, initializer=_init) as pool: list(pool.imap_unordered(job_perm, jobs))
        done_perm = sum(j[3] for j in jobs) / len(TYPES); sp = (time.time() - tp) / done_perm   # seconds per permutation (all 5 types)
        nd = max(10, 2 * NPROC); tb = time.time()
        with ctx.Pool(NPROC, initializer=_init) as pool: list(pool.imap_unordered(job_boot, range(nd)))
        sb = (time.time() - tb) / nd
        probe = {"nproc": NPROC, "assembly_seconds": round(t_asm), "operator_build_seconds": round(t_M),
                 "perm_probe_count": done_perm, "seconds_per_permutation_all_types": round(sp, 5),
                 "projected_seconds_10000_permutations": round(sp * 10000),
                 "boot_probe_draws": nd, "seconds_per_refit_draw": round(sb, 3), "projected_seconds_1000_draws": round(sb * 1000),
                 "largest_draws_within_3600s": int(min(1000, 3600 // sb)),
                 "recommendation": f"--perms 10000 --draws {int(min(1000, 3600 // sb))}  (state this number before the run)"}
        (W / "a21_probe.json").write_text(json.dumps(probe, indent=1)); print(json.dumps(probe, indent=1)); return

    res = {"amendment": 21, "n_permutations": a.perms, "n_refit_draws": a.draws, "types": TYPES, "traits": list("NEOAC"),
           "n_per_type": chk["n_per_type"], "note": "no change to any decisive result; checks, not replacements"}
    # ---------------- (i) permutations
    tp = time.time(); Ts = {t: np.empty((a.perms, 5)) for t in TYPES}
    jobs = [(t, i, b, min(PERM_CHUNK, a.perms - b)) for i, t in enumerate(TYPES) for b in range(0, a.perms, PERM_CHUNK)]
    with ctx.Pool(NPROC, initializer=_init) as pool:
        for k, ((t, i, b0, cnt), st) in enumerate(pool.imap_unordered(job_perm, jobs)):
            Ts[t][b0:b0 + cnt] = st
            if k % 100 == 0: print("perm chunk", k, "/", len(jobs), round(time.time() - t0), flush=True)
    Tobs = np.stack([T[t] for t in TYPES]); Tst = np.stack([Ts[t] for t in TYPES], 1)            # (5, 5) / (N, 5, 5)
    p_cell = (1 + (Tst >= Tobs[None]).sum(0)) / (a.perms + 1)
    p_mean = (1 + (Tst.mean(2) >= Tobs.mean(1)[None]).sum(0)) / (a.perms + 1)
    mu, sdv = Tst.mean(0), Tst.std(0, ddof=1); tz = (Tst - mu) / sdv; tz_obs = (Tobs - mu) / sdv
    mx = tz.reshape(a.perms, -1).max(1); p_fwer = (1 + (mx[:, None, None] >= tz_obs[None]).sum(0)) / (a.perms + 1)
    res["perm"] = {"statistic": "mean over split seeds 0-19 of partial r beyond age, age^2, female, female x age",
                   "observed": Tobs.round(4).tolist(), "observed_type_means": Tobs.mean(1).round(4).tolist(),
                   "p_one_sided_cells": p_cell.round(5).tolist(), "p_one_sided_type_means": p_mean.round(5).tolist(),
                   "p_familywise_maxT_cells": p_fwer.round(5).tolist(),
                   "null_mean_cells": mu.round(4).tolist(), "null_sd_cells": sdv.round(4).tolist(),
                   "count_cells_familywise_p_below_.05": int((p_fwer < .05).sum()),
                   "count_cells_bonferroni_p_below_.05/25": int((p_cell < .05 / 25).sum()),
                   "rule_tierA_count": 12,
                   "level_reading": "decisive rule: simultaneous 95% band over the 25 cells (familywise .05); primary count = max-T familywise one-sided p < .05; Bonferroni (.002) beside it",
                   "permutation_scheme": "within each type's cohort, self-reports and covariates permuted together; rng default_rng([42, type index, b]); max-T pairs permutation index b across types",
                   "seconds": round(time.time() - tp)}
    # ---------------- (ii) refit bootstrap
    tb = time.time(); cells = np.empty((a.draws, 5, 5)); m313 = np.empty((a.draws, 5))
    with ctx.Pool(NPROC, initializer=_init) as pool:
        for k, (b, c_, m_) in enumerate(pool.imap_unordered(job_boot, range(a.draws))):
            cells[b], m313[b] = c_, m_
            if k % 100 == 0: print("draw", k, "/", a.draws, round(time.time() - t0), flush=True)
    # fixed-prediction (published-style) quantities recomputed here, and the published ones from overlap_draws.npz
    draws = np.load(CACHE / "draws.npy"); P42 = {t: load(t, f"M{ra.BSEED}") @ load(t, "y") for t in TYPES}
    rc = {}; e42 = {}; pt = {}
    for i, t in enumerate(TYPES):
        y, Z, upos = load(t, "y"), load(t, "Z"), load(t, "upos"); mem = np.zeros(nu, bool); mem[upos] = True; loc = np.cumsum(mem) - 1
        rc[t] = np.array([ra.partial_r(y[loc[row[mem[row]]]], P42[t][loc[row[mem[row]]]], Z[loc[row[mem[row]]]]).mean() for row in draws])
        e42[t] = ra.partial_r(y, P42[t], Z).mean(); pt[t] = Tobs[i].mean()
    n3 = chk["n_313"]; rb = ra.boot_idx(n3); o = {}
    for t in TYPES:
        y, Z, r313 = load(t, "y"), load(t, "Z"), load(t, "r313"); ii = np.argsort(np.where(r313 >= 0, r313, 10 ** 9))[:n3]   # 313 in sorted-id order
        Ps = [load(t, f"M{sd}") @ y for sd in SEEDS]; P4 = P42[t][ii]; yy, ZZ = y[ii], Z[ii]
        o[t] = {"pt": np.mean([ra.partial_r(yy, P[ii], ZZ).mean() for P in Ps]), "e42": ra.partial_r(yy, P4, ZZ).mean(),
                "dr": ra.boot_partial(yy, P4, ZZ, rb).mean(1)}
    recomputed = {"type_means": {t: pct_int(pt[t], rc[t], e42[t])[0] for t in TYPES},
                  "contrast313": pct_int(CON([o[t]["pt"] for t in TYPES]), CON([o[t]["dr"] for t in TYPES]), CON([o[t]["e42"] for t in TYPES]))[0]}
    if LOCAL:
        pub = {"source": "LOCAL synthetic: published-style intervals recomputed from fixed predictions"}
        pubw = {t: pct_int(pt[t], rc[t], e42[t])[1] for t in TYPES}
        pubw["contrast313"] = pct_int(CON([o[t]["pt"] for t in TYPES]), CON([o[t]["dr"] for t in TYPES]), CON([o[t]["e42"] for t in TYPES]))[1]
        pub.update(recomputed)
    else:
        g("cp", f"{B}/results/final/overlap_draws.npz", str(W / "overlap_draws.npz")); assert sha(W / "overlap_draws.npz") == OVERLAP_SHA
        z = np.load(W / "overlap_draws.npz"); pub = {"source": "results/final/overlap_draws.npz (sha256 00d6c4f6...)", "type_means": {}}; pubw = {}
        for t in TYPES:
            v, w = pct_int(z[f"{SET_C}|{t}|adj_seeds"].mean(), z[f"{SET_C}|{t}|adj_draws"].astype(float).mean(1), z[f"{SET_C}|{t}|adj_42"].mean()); pub["type_means"][t] = v; pubw[t] = w
        v, w = pct_int(CON([z[f"{SET_O}|{t}|adj_seeds"].mean() for t in TYPES]), CON([z[f"{SET_O}|{t}|adj_draws"].astype(float).mean(1) for t in TYPES]),
                       CON([z[f"{SET_O}|{t}|adj_42"].mean() for t in TYPES])); pub["contrast313"] = v; pubw["contrast313"] = w
        chk["published_vs_recomputed_max_abs_diff"] = round(float(max([abs(a_ - b_) for t in TYPES for a_, b_ in zip(pub["type_means"][t], recomputed["type_means"][t])] +
                                                                      [abs(a_ - b_) for a_, b_ in zip(pub["contrast313"], recomputed["contrast313"])])), 5)
    ref = {}; ratio = {}
    for i, t in enumerate(TYPES):
        v, w = pct_int(pt[t], cells[:, i, :].mean(1), e42[t]); ref[t] = v; ratio[t] = round(w / pubw[t], 3)
    v, w = pct_int(CON([o[t]["pt"] for t in TYPES]), CON([m313[:, i] for i in range(5)]), CON([o[t]["e42"] for t in TYPES]))
    ref["contrast313"] = v; ratio["contrast313"] = round(w / pubw["contrast313"], 3)
    res["refit_bootstrap"] = {"draws": a.draws, "intervals_refit": ref, "intervals_published": pub, "width_ratio_refit_over_published": ratio,
                              "refit_draw_mean_minus_seed42": {**{t: round(float(cells[:, i, :].mean(1).mean() - e42[t]), 4) for i, t in enumerate(TYPES)},
                                                               "contrast313": round(float(CON([m313[:, i] for i in range(5)]).mean() - CON([o[t]["e42"] for t in TYPES])), 4)},
                              "seconds": round(time.time() - tb),
                              "scheme": "joint draws over the union (first rows of the published rng-42 draws); folds rebuilt per draw and type on distinct drawn people (KFold 5, shuffle, random_state 42), duplicates kept together; PCA 64 + ridge 100 refitted"}
    res["checks"] = chk; res["seconds"] = round(time.time() - t0)
    out = W / "amendment21.json"; out.write_text(json.dumps(res, indent=1))
    if not LOCAL: g("cp", str(out), f"{B}/results_amend21/amendment21.json")
    print(json.dumps({"perm_counts": {k: v for k, v in res["perm"].items() if k.startswith("count") or k == "rule_tierA_count"},
                      "p_type_means": res["perm"]["p_one_sided_type_means"], "width_ratio": ratio, "refit": ref, "seconds": res["seconds"]}))

if __name__ == "__main__":
    main()

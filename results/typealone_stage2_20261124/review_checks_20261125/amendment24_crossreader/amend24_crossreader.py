"""Amendment 24: cross-reader agreement in the 313."""
import json, time, hashlib, subprocess, sys, os, itertools, re
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A24_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.model_selection import KFold

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A24_W", "/mnt/secure/a24")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A24_LOCAL") == "1"; NPROC = int(os.getenv("A24_NPROC", os.cpu_count() or 1))
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
GRID_P = [None, 64, 128, 256]; GRID_A = [0.01, 0.1, 1, 10, 100, 300, 1000]
READERS = ["llm", "direct", "place"]
STORED = {"a9_primary_same_trait": 0.1399,   # amendment9.json all.primary_same_trait_diff_type[0] (check value only)
          "a19_direct_tuned_per_type": {"search": 0.0928, "comment": 0.0857, "like": 0.0419, "purchase": 0.0751, "watch": 0.0439}}

def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    if LOCAL: assert Path(dst).exists(), f"synthetic input missing: {dst}"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)

# ---------------------------------------------------------------- nested tuning, verbatim from amend19_equal_tuning.py
def fold_preds(Kmat, Y, tr, te):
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
    P = np.zeros_like(Y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Y):
        inner = {}
        for itr, ite in KFold(5, shuffle=True, random_state=seed).split(tr):
            for c, v in fold_preds(Kmat, Y, tr[itr], tr[ite]).items(): inner.setdefault(c, np.zeros((len(tr), Y.shape[1])))[ite] = v
        best = max(inner, key=lambda c: ra.r_cols(Y[tr], inner[c]).mean())
        P[te] = fold_preds(Kmat, Y, tr, te)[best]
    return P

WK = W / "_a24_work"; DATA = {}
def _init(wk):
    global DATA
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    wk = Path(wk); DATA = {t: {k: np.load(wk / f"{t}_{k}.npy", mmap_mode="r") for k in ("KL", "KD", "y")} for t in TYPES}
def job(arg):
    t, rd, sd = arg; d = DATA[t]; y = np.asarray(d["y"])
    if rd == "direct": return arg, oof_nested(np.asarray(d["KD"]), y, sd)
    return arg, ra.oof(np.asarray(d["KL"]), y, sd)

# ---------------------------------------------------------------- agreement statistics
def resid(Z, V):
    Z1 = np.column_stack([np.ones(len(Z)), Z]); return V - Z1 @ np.linalg.lstsq(Z1, V, rcond=None)[0]
def zs(V):
    V = V - V.mean(0); sd = np.sqrt((V * V).mean(0)); return V / np.where(sd > 0, sd, np.nan)
PAIRS_U = list(itertools.combinations(range(5), 2)); PAIRS_O = [(a, b) for a in range(5) for b in range(5) if a != b]
COMBOS = [("llm", "llm"), ("direct", "direct"), ("place", "place"), ("llm", "direct"), ("llm", "place"), ("direct", "place")]
OFF = ~np.eye(5, dtype=bool)

def stats(P, y, Z, idx):
    """P[reader][type] -> n x 5. Returns dict combo -> (same, diff, beyond, expect) averaged over traits and pairs."""
    y, Z = y[idx], Z[idx]; S, SB, acc = {}, {}, {}
    for rd in READERS:
        for t in TYPES:
            V = P[rd][t][idx]; R = resid(Z, V); S[(rd, t)] = zs(R)
            acc[(rd, t)] = ra.partial_r(y, V, Z)
            SB[(rd, t)] = np.column_stack([zs(resid(np.column_stack([Z, y[:, d]]), V[:, [d]]))[:, 0] for d in range(5)])
    n = len(idx); out = {}
    for ra_, rb in COMBOS:
        pairs = PAIRS_U if ra_ == rb else PAIRS_O
        same, diff, bey, exp = [], [], [], []
        for a, b in pairs:
            ta, tb = TYPES[a], TYPES[b]; C = S[(ra_, ta)].T @ S[(rb, tb)] / n
            same.append(np.diag(C).mean()); diff.append(C[OFF].mean())
            bey.append((SB[(ra_, ta)] * SB[(rb, tb)]).mean(0).mean()); exp.append((acc[(ra_, ta)] * acc[(rb, tb)]).mean())
        out[f"{ra_}x{rb}"] = (float(np.mean(same)), float(np.mean(diff)), float(np.mean(bey)), float(np.mean(exp)))
    return out

def ci(pt, d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: return [round(float(pt), 4), None, None]
    return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
def excl0(c): return c[1] is not None and (c[1] > 0 or c[2] < 0)

def main():
    t0 = time.time(); chk = {"local_synthetic": LOCAL, "nproc": NPROC}
    pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
    chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
    if not LOCAL:
        assert chk["freeze_sha16"] == "6adc19808bb2147b"
        g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    s_all = pd.read_parquet(W / "inputs.parquet"); s_all.index = s_all.index.astype(str)
    s = s_all[s_all[DOMC].notna().all(axis=1)]
    chk["bal_listed"] = len(bal); bal = [u for u in bal if u in s.index]; chk["bal_with_complete_survey"] = len(bal)

    # ---- covariate list, fixed from availability counts alone (before any prediction or agreement)
    excl = re.compile(r"(^b5_|ipip|^q\d|age|birth|gender|female|^sex|(^|_)id$|uuid|user)", re.I)
    sb = s_all.loc[[u for u in bal if u in s_all.index]]
    avail = {c: int(sb[c].notna().sum()) for c in s_all.columns if not excl.search(str(c))}
    covs = sorted(c for c, k in avail.items() if k >= 0.8 * len(bal) and sb[c].nunique(dropna=True) > 1)
    cov_block = {"rule": ">= 80% non-missing among the 313; identifiers, Big Five items/scores, age and gender excluded",
                 "n_313": len(bal), "availability": dict(sorted(avail.items(), key=lambda kv: -kv[1])), "selected": covs,
                 "fixed_at_seconds": round(time.time() - t0)}
    print("covariates fixed:", covs, flush=True)

    # ---- R1 features, as Amendment 9 (subset "all")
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
    assert all(all(u in rows[t] for u in bal) for t in TYPES)

    # ---- R2 features (Amendment 7 Part 1) and R3 placements (Amendment 12), as Amendment 19
    dirx, place = {}, {}
    for t in TYPES:
        pull(f"{B}/results_amend7/p1/emb_{t}.npz", W / f"d_{t}.npz"); z = np.load(W / f"d_{t}.npz", allow_pickle=True)
        dirx[t] = dict(zip(np.asarray(z["ids"]).astype(str), z["E"]))
        pull(f"{B}/results_amend12/placement_{t}.parquet", W / f"pl_{t}.parquet"); d = pd.read_parquet(W / f"pl_{t}.parquet"); d.index = d.index.astype(str)
        d = d[d["ok"].astype(bool)]; place[t] = {u: d.loc[u, ["N", "E", "O", "A", "C"]].to_numpy(float) for u in d.index}
        chk[f"{t}_placements_in_313"] = int(sum(u in place[t] for u in bal))

    data = {}
    for t in TYPES:
        users = sorted(u for u in rows[t] if u in s.index)          # Amendment 9 population for R1
        assert all(u in dirx[t] for u in users), f"direct embedding missing in {t}"
        XL = np.stack([rows[t][u] for u in users]).astype(np.float32); XD = np.stack([dirx[t][u] for u in users]).astype(np.float64)
        data[t] = dict(u=users, y=s.loc[users, DOMC].to_numpy(float), KL=ra.gram(XL), KD=XD @ XD.T)
        del XL, XD
        chk[f"{t}_cohort_n"] = len(users)
    del rows, dirx
    import shutil; shutil.rmtree(WK, ignore_errors=True); WK.mkdir()
    for t in TYPES:
        for k in ("KL", "KD", "y"): np.save(WK / f"{t}_{k}.npy", data[t][k])
    jobs = [(t, rd, sd) for t in TYPES for rd in ("direct", "llm") for sd in SEEDS]
    PRED = {t: {"llm": {}, "direct": {}} for t in TYPES}
    with mp.get_context("spawn").Pool(NPROC, initializer=_init, initargs=(str(WK),)) as pool:
        for k, ((t, rd, sd), P) in enumerate(pool.imap_unordered(job, jobs)):
            PRED[t][rd][sd] = P
            if k % 20 == 0: print("pred", k, "/", len(jobs), round(time.time() - t0), flush=True)
    for fp in WK.glob("*.npy"): fp.unlink()
    WK.rmdir()

    # ---- reproduction checks
    rep = {}
    for t in TYPES:
        d = data[t]; Zc = ra.demo_matrix(s.loc[d["u"]])
        rep[f"a19_direct_tuned_{t}"] = [round(float(np.mean([ra.partial_r(d["y"], PRED[t]["direct"][sd], Zc).mean() for sd in SEEDS])), 4),
                                        STORED["a19_direct_tuned_per_type"][t]]
    yb = s.loc[bal, DOMC].to_numpy(float); Zb = ra.demo_matrix(s.loc[bal])
    P = {rd: {} for rd in READERS}
    for t in TYPES:
        pos = {u: i for i, u in enumerate(data[t]["u"])}; ii = np.array([pos[u] for u in bal])
        P["llm"][t] = np.mean([PRED[t]["llm"][sd][ii] for sd in SEEDS], 0)
        P["direct"][t] = np.mean([PRED[t]["direct"][sd][ii] for sd in SEEDS], 0)
        P["place"][t] = np.stack([place[t][u] for u in bal])
    full = np.arange(len(bal)); pt = stats(P, yb, Zb, full)
    rep["a9_primary_same_trait"] = [round(pt["llmxllm"][0], 4), STORED["a9_primary_same_trait"]]
    rep["max_abs_diff"] = round(max(abs(a - b) for a, b in rep.values()), 4); rep["all_within_1e-4"] = bool(rep["max_abs_diff"] <= 1e-4)
    rep["note"] = "pairs are [recomputed, stored]; meaningful only on the real data"
    print("reproduction", json.dumps(rep), flush=True)

    # ---- bootstrap
    bi = ra.boot_idx(len(bal)); BD = [stats(P, yb, Zb, r) for r in bi]
    res = {"amendment": 24, "n": len(bal), "interval_convention": "percentile interval of 2,000 bootstrap draws over people (seed 42), as Amendment 9",
           "agreement": {}, "ratio": {}}
    for k in pt:
        res["agreement"][k] = {"same_trait": ci(pt[k][0], [b[k][0] for b in BD]),
                               "diff_trait": ci(pt[k][1], [b[k][1] for b in BD]),
                               "same_minus_diff": ci(pt[k][0] - pt[k][1], [b[k][0] - b[k][1] for b in BD]),
                               "beyond_selfreport": ci(pt[k][2], [b[k][2] for b in BD]),
                               "expected_if_only_via_selfreport": ci(pt[k][3], [b[k][3] for b in BD])}
    for a, b in (("llm", "direct"), ("llm", "place"), ("direct", "place")):
        wa, wb = res["agreement"][f"{a}x{a}"]["same_trait"], res["agreement"][f"{b}x{b}"]["same_trait"]
        defined = excl0(wa) and excl0(wb) and wa[0] > 0 and wb[0] > 0
        f = lambda x: x[f"{a}x{b}"][0] / np.sqrt(x[f"{a}x{a}"][0] * x[f"{b}x{b}"][0]) if x[f"{a}x{a}"][0] > 0 and x[f"{b}x{b}"][0] > 0 else np.nan
        res["ratio"][f"{a}x{b}"] = ci(f(pt), [f(x) for x in BD]) if defined else "not defined (a within-reader interval includes zero)"
    rd12 = res["agreement"]["llmxdirect"]["same_trait"]
    res["reading_R1xR2"] = ("agreement across types is not specific to the language model as reader" if rd12[1] is not None and rd12[1] > 0
                            else "agreement was not detectable with a second reader; the shared-reader reading cannot be excluded")

    # ---- covariate part (R1)
    cv = {"covariates": cov_block}
    if covs:
        C = s_all.loc[bal, covs]; cc = C.notna().all(axis=1).to_numpy(); cv["n_complete"] = int(cc.sum())
        parts = []
        for c in covs:
            col = C[c]
            if pd.api.types.is_numeric_dtype(col) and col.nunique() > 2: parts.append(col.astype(float).to_frame())
            else:
                col = col.astype(str); ref = col[cc].value_counts().index[0]
                parts.append(pd.get_dummies(col, prefix=str(c)).drop(columns=[f"{c}_{ref}"], errors="ignore").astype(float))
        X = pd.concat(parts, axis=1).to_numpy(float)[cc]; idx = np.where(cc)[0]
        Pl = {"llm": P["llm"], "direct": P["direct"], "place": P["place"]}
        def r1(Zm, ii):
            y, Z = yb[ii], Zm; S = {t: zs(resid(Z, Pl["llm"][t][ii])) for t in TYPES}; n = len(ii)
            same = np.mean([np.diag(S[TYPES[a]].T @ S[TYPES[b]] / n).mean() for a, b in PAIRS_U])
            diff = np.mean([(S[TYPES[a]].T @ S[TYPES[b]] / n)[OFF].mean() for a, b in PAIRS_U])
            return same, diff
        Zcc = Zb[idx]; ZX = np.column_stack([Zcc, X]); cv["n_design_columns"] = int(X.shape[1])
        base_pt, cov_pt = r1(Zcc, idx), r1(ZX, idx)
        draws = np.random.default_rng(ra.BSEED).integers(0, len(idx), size=(ra.NBOOT, len(idx)))
        bb = [r1(Zcc[r], idx[r]) for r in draws]; bc = [r1(ZX[r], idx[r]) for r in draws]
        cv["beyond_age_gender_same_cases"] = {"same_trait": ci(base_pt[0], [x[0] for x in bb]), "same_minus_diff": ci(base_pt[0] - base_pt[1], [x[0] - x[1] for x in bb])}
        cv["beyond_covariates"] = {"same_trait": ci(cov_pt[0], [x[0] for x in bc]), "same_minus_diff": ci(cov_pt[0] - cov_pt[1], [x[0] - x[1] for x in bc])}
        lo = cv["beyond_covariates"]["same_trait"][1]
        cv["reading"] = "agreement holds beyond the added covariates" if lo is not None and lo > 0 else "agreement does not hold beyond the added covariates"
    else:
        cv["reading"] = "no covariate met the availability rule; covariate part not computed"
    res["covariate_part_R1"] = cv
    res["reproduction_check"] = rep; res["checks"] = chk; res["seconds"] = round(time.time() - t0)
    out = W / "amendment24.json"; out.write_text(json.dumps(res, indent=1))
    if not LOCAL: g("cp", str(out), f"{B}/results_amend24/amendment24.json")
    print(json.dumps({"reproduction": rep, "same_trait": {k: v["same_trait"] for k, v in res["agreement"].items()},
                      "ratio": res["ratio"], "reading_R1xR2": res["reading_R1xR2"], "covariates": cv.get("beyond_covariates"), "seconds": res["seconds"]}))

if __name__ == "__main__":
    main()

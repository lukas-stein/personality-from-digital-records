"""Amendment 19: the same tuning for every reader."""
import json, time, hashlib, subprocess, sys, os
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A19_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A19_W", "/mnt/secure/a19")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A19_LOCAL") == "1"; NPROC = int(os.getenv("A19_NPROC", os.cpu_count() or 1))
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
GRID_P = [None, 64, 128, 256]; GRID_A = [0.01, 0.1, 1, 10, 100, 300, 1000]
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    if LOCAL: assert Path(dst).exists(), f"synthetic input missing: {dst}"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)

# ---------------------------------------------------------------- recipes (identical to a7_p1_analysis.py)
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

# ---------------------------------------------------------------- workers (spawn; inputs memory-mapped from tmpfs files,
# no ids in them: Gram matrices, targets, covariates, membership flags, seed-42 predictions, draw indices)
WK = W / "_a19_work"; DATA = {}; DRAWS = None
def _init(wk):
    global DATA, DRAWS
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    wk = Path(wk); DATA = {t: {k: np.load(wk / f"{t}_{k}.npy", mmap_mode="r") for k in ("KL", "KD", "y", "Z", "mem")} for t in TYPES}
    if (wk / "draws.npy").exists(): DRAWS = np.load(wk / "draws.npy")
def job_pred(arg):
    t, rd, sd = arg; d = DATA[t]; Km = np.asarray(d["KL"] if rd.startswith("llm") else d["KD"]); y = np.asarray(d["y"])
    if rd.endswith("_tuned"): P, pk = oof_nested(Km, y, sd); return arg, P, [[p[0], p[1]] for p in pk]
    return arg, ra.oof(Km, y, sd), None
def job_boot(arg):
    t, rd = arg; d = DATA[t]; mem = np.asarray(d["mem"]); loc = np.cumsum(mem) - 1; P = np.load(WK / f"{t}_{rd}_p42.npy")
    y, Z = np.asarray(d["y"]), np.asarray(d["Z"]); dr = np.empty((len(DRAWS), 5))
    for b, row in enumerate(DRAWS):
        sel = loc[row[mem[row]]]; dr[b] = ra.partial_r(y[sel], P[sel], Z[sel])
    return arg, dr

def ci(pt, dist, e42=None):
    """point and 95% interval; with e42 the draws are shifted to the point (decisive convention):
    interval = point + percentiles(draw - seed-42 estimate); 4th value = seed-42 estimate."""
    if e42 is None: return [round(float(pt), 4), round(float(np.percentile(dist, 2.5)), 4), round(float(np.percentile(dist, 97.5)), 4)]
    d = np.asarray(dist) - e42
    return [round(float(pt), 4), round(float(pt + np.percentile(d, 2.5)), 4), round(float(pt + np.percentile(d, 97.5)), 4), round(float(e42), 4)]

STORED = {  # copied from the stored result JSONs (review_checks_20261125); used only for the reproduction check
    "tenrec_avg_over_types": {"llm": 0.1121, "direct": -0.0020, "direct_tuned": 0.0679, "place": 0.1036},
    "tenrec_per_type": {"search": {"llm": 0.1642, "direct": 0.0119, "direct_tuned": 0.0928, "place": 0.1377},
                        "comment": {"llm": 0.1590, "direct": 0.0072, "direct_tuned": 0.0857, "place": 0.1263},
                        "like": {"llm": 0.0513, "direct": -0.0249, "direct_tuned": 0.0419, "place": 0.0687},
                        "purchase": {"llm": 0.1154, "direct": 0.0208, "direct_tuned": 0.0751, "place": 0.0989},
                        "watch": {"llm": 0.0705, "direct": -0.0251, "direct_tuned": 0.0439, "place": 0.0866}},
    "tenrec_contrast313": {"llm": 0.1262, "direct": 0.0429, "direct_tuned": 0.0617, "place": 0.0654},
    "tenrec_tierA_count": {"llm": 12, "direct_tuned": 8, "place": 9},
    "chatgpt_mean_adj": {"llm": 0.2245, "direct": 0.1043, "direct_tuned": 0.1268, "place": 0.1715},
    "chatgpt_direct_tuned_choice": [128, 10],
    "sources": "a7_p1_shifted.json (llm, direct, direct_tuned; shifted points), amendment12.json (place), amendment11.json, amendment15.json"}

def main():
    t0 = time.time(); chk = {"local_synthetic": LOCAL, "nproc": NPROC}
    pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
    chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
    if not LOCAL:
        assert chk["freeze_sha16"] == "6adc19808bb2147b"
        g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str); s = s[s[DOMC].notna().all(axis=1)]

    # LLM-mediated features, as the decisive chain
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

    # direct features (Amendment 7 Part 1) and placements (Amendment 12)
    dirx, place = {}, {}
    for t in TYPES:
        pull(f"{B}/results_amend7/p1/emb_{t}.npz", W / f"d_{t}.npz"); z = np.load(W / f"d_{t}.npz", allow_pickle=True)
        dirx[t] = dict(zip(np.asarray(z["ids"]).astype(str), z["E"]))
        pull(f"{B}/results_amend12/placement_{t}.parquet", W / f"pl_{t}.parquet"); d = pd.read_parquet(W / f"pl_{t}.parquet"); d.index = d.index.astype(str)
        chk[f"{t}_parse_failures"] = int((~d["ok"].astype(bool)).sum()); d = d[d["ok"].astype(bool)]
        place[t] = {u: d.loc[u, ["N", "E", "O", "A", "C"]].to_numpy(float) for u in d.index}   # DOMC order N, E, O, A, C

    # ================================================================ Set 2 first (needs the full rows dict)
    pull(f"{B}/results_amend7/chatgpt/chatgpt_emb.npz", W / "chatgpt_emb.npz")
    pull(f"{B}/results_amend7/chatgpt/direct_emb.npz", W / "dc.npz")
    pull(f"{B}/results_amend15/placement_chatgpt.parquet", W / "pl15.parquet")
    C = np.load(W / "chatgpt_emb.npz", allow_pickle=True)
    cq = [str(q) for q in C["qids"]]; Xc = C["E"][[cq.index(q) for q in QIDS]]
    cids = np.asarray(C["ids"]).astype(str); keep = np.array([u in s.index for u in cids]); cids = cids[keep]
    Xc = np.transpose(Xc[:, keep, :], (1, 0, 2)).reshape(len(cids), -1).astype(np.float32); cohort = set(cids)
    tr_keys = [(t, u) for t in TYPES for u in sorted(rows[t]) if u in s.index and u not in cohort]
    assert not any(u in cohort for _, u in tr_keys)
    chk["chatgpt"] = {"n_cohort": len(cids), "n_train_rows": len(tr_keys), "n_train_people": len({u for _, u in tr_keys}), "cohort_in_training_rows": 0}
    Xtr = np.stack([rows[t][u] for t, u in tr_keys]).astype(np.float32); ytr = s.loc[[u for _, u in tr_keys], DOMC].to_numpy(float)
    Kc = ra.gram(np.concatenate([Xtr, Xc])); del Xtr, Xc
    ntr, nc = len(tr_keys), len(cids); idx_tr = np.arange(ntr); idx_c = np.arange(ntr, ntr + nc)
    zc = np.load(W / "dc.npz", allow_pickle=True); dc = dict(zip(np.asarray(zc["ids"]).astype(str), zc["E"]))
    assert all(u in dc for u in cids) and all(u in dirx[t] for t, u in tr_keys)
    XD = np.concatenate([np.stack([dirx[t][u] for t, u in tr_keys]), np.stack([dc[u] for u in cids])]).astype(np.float64); KcD = XD @ XD.T; del XD
    people = np.array([u for _, u in tr_keys]); up = np.unique(people)
    fold = dict(zip(up, np.random.default_rng(0).permutation(len(up)) % 5)); f = np.array([fold[u] for u in people])
    def tuned_transfer(Km):   # Amendment 11 secondary, verbatim logic
        inner = {}
        for kf in range(5):
            tr, te = np.where(f != kf)[0], np.where(f == kf)[0]
            for c, v in fold_preds(Km, ytr, idx_tr[tr], idx_tr[te]).items(): inner.setdefault(c, np.zeros_like(ytr))[te] = v
        best = max(inner, key=lambda c: ra.r_cols(ytr, inner[c]).mean())
        return fold_preds(Km, ytr, idx_tr, idx_c)[best], [best[0], best[1]]
    def fixed_transfer(Km):
        Ztr, Zc = ra.pca_scores(Km, idx_tr, idx_c); return Ridge(alpha=ra.ALPHA).fit(Ztr, ytr).predict(Zc)
    PC = {"llm": fixed_transfer(Kc), "direct": fixed_transfer(KcD)}
    PC["llm_tuned"], ch_l = tuned_transfer(Kc); PC["direct_tuned"], ch_d = tuned_transfer(KcD)
    chk["chatgpt"]["llm_tuned_choice"] = ch_l; chk["chatgpt"]["direct_tuned_choice"] = ch_d
    del Kc, KcD
    pl = pd.read_parquet(W / "pl15.parquet"); pl.index = pl.index.astype(str); okp = pl[pl["ok"].astype(bool)]
    sel = np.array([u in okp.index for u in cids]); chk["chatgpt"]["n_scored"] = int(sel.sum()); chk["chatgpt"]["dropped_no_valid_placement"] = int((~sel).sum())
    c2 = list(cids[sel]); PC = {k: v[sel] for k, v in PC.items()}; PC["place"] = okp.loc[c2, ["N", "E", "O", "A", "C"]].to_numpy(float)
    yc = s.loc[c2, DOMC].to_numpy(float); Zc_ = ra.demo_matrix(s.loc[c2]); bic = ra.boot_idx(len(c2))
    CR = ["llm", "llm_tuned", "direct", "direct_tuned", "place"]
    S = {k: (ra.r_cols(yc, PC[k]), ra.partial_r(yc, PC[k], Zc_), ra.boot_r(yc, PC[k], bic), ra.boot_partial(yc, PC[k], Zc_, bic)) for k in CR}
    res_c = {"n": len(c2), "interval_convention": "single fitted model: percentile interval of the 2,000 draws (as Amendments 11/15)", "readers": {}}
    for k, (raw, adj, braw, badj) in S.items():
        res_c["readers"][k] = {"mean_adj": ci(adj.mean(), badj.mean(1)), "mean_raw": ci(raw.mean(), braw.mean(1)),
                               "per_trait_adj": {d: ci(adj[i], badj[:, i]) for i, d in enumerate("NEOAC")}}
    for a, b in (("llm_tuned", "direct_tuned"), ("llm_tuned", "place")):
        res_c[f"{a}_minus_{b}_adj"] = ci(S[a][1].mean() - S[b][1].mean(), S[a][3].mean(1) - S[b][3].mean(1))
    print("chatgpt set done", round(time.time() - t0), flush=True)

    # ================================================================ Set 1, the ten-record set
    data = {}
    for t in TYPES:
        users = sorted(u for u in rows[t] if u in s.index and u in place[t])
        chk[f"{t}_n"] = len(users); chk[f"{t}_dropped_no_valid_placement"] = sum(1 for u in rows[t] if u in s.index and u not in place[t])
        miss = [u for u in users if u not in dirx[t]]; assert not miss, f"direct embedding missing for {len(miss)} in {t}"
        XL = np.stack([rows[t][u] for u in users]).astype(np.float32); XDt = np.stack([dirx[t][u] for u in users]).astype(np.float64)
        data[t] = dict(u=np.array(users), y=s.loc[users, DOMC].to_numpy(float), Z=ra.demo_matrix(s.loc[users]),
                       KL=ra.gram(XL), KD=XDt @ XDt.T, XP=np.stack([place[t][u] for u in users]))
        del XL
    del rows, dirx, place
    chk["n_per_type"] = {t: len(data[t]["u"]) for t in TYPES}
    if not LOCAL: chk["n_matches_decisive"] = chk["n_per_type"] == {"search": 913, "comment": 796, "like": 819, "purchase": 813, "watch": 813}
    union = sorted(set().union(*[set(data[t]["u"]) for t in TYPES]))
    for t in TYPES: data[t]["mem"] = np.isin(union, data[t]["u"])
    import shutil; shutil.rmtree(WK, ignore_errors=True); WK.mkdir()
    for t in TYPES:
        for k in ("KL", "KD", "y", "Z", "mem"): np.save(WK / f"{t}_{k}.npy", data[t][k])
    READERS = ["llm", "llm_tuned", "direct", "direct_tuned", "place"]
    jobs = [(t, rd, sd) for t in TYPES for rd in ("llm_tuned", "direct_tuned", "llm", "direct") for sd in SEEDS + [ra.BSEED]]
    PRED = {t: {rd: {} for rd in READERS} for t in TYPES}; picks = {t: {"llm_tuned": {}, "direct_tuned": {}} for t in TYPES}
    ctx = mp.get_context("spawn")
    with ctx.Pool(NPROC, initializer=_init, initargs=(str(WK),)) as pool:
        for k, ((t, rd, sd), P, pk) in enumerate(pool.imap_unordered(job_pred, jobs)):
            PRED[t][rd][sd] = P
            if pk is not None: picks[t][rd][sd] = pk
            if k % 50 == 0: print("pred", k, "/", len(jobs), round(time.time() - t0), flush=True)
    for t in TYPES: PRED[t]["place"] = {sd: data[t]["XP"] for sd in SEEDS + [ra.BSEED]}
    np.save(WK / "draws.npy", np.random.default_rng(ra.BSEED).integers(0, len(union), size=(ra.NBOOT, len(union))))
    for t in TYPES:
        for rd in READERS: np.save(WK / f"{t}_{rd}_p42.npy", PRED[t][rd][ra.BSEED])
    cell_pt, cell_42, cell_dr = {}, {}, {}
    with ctx.Pool(NPROC, initializer=_init, initargs=(str(WK),)) as pool:
        for (t, rd), dr in pool.imap_unordered(job_boot, [(t, rd) for t in TYPES for rd in READERS]): cell_dr[(t, rd)] = dr
    for t in TYPES:
        d = data[t]
        for rd in READERS:
            cell_pt[(t, rd)] = np.array([ra.partial_r(d["y"], PRED[t][rd][sd], d["Z"]) for sd in SEEDS]).mean(0)
            cell_42[(t, rd)] = ra.partial_r(d["y"], PRED[t][rd][ra.BSEED], d["Z"])
    print("bootstrap done", round(time.time() - t0), flush=True)
    for fp in WK.glob("*.npy"): fp.unlink()
    WK.rmdir()

    res = {"amendment": 19, "primary_note": "the fixed recipe (reader 'llm') remains the primary analysis; tuned results are reported beside it",
           "interval_convention": "point = mean over split seeds 0-19 (place: the placement itself); interval = point + percentiles(draw - seed-42 estimate); 4th value = seed-42 estimate",
           "readers": READERS, "types": TYPES, "n_per_type": chk["n_per_type"], "tenrec": {"per_type": {}}, "chatgpt": res_c}
    R = res["tenrec"]
    m = lambda t, rd, D: D[(t, rd)].mean(-1)
    for t in TYPES:
        R["per_type"][t] = {rd: {"mean_adj_r": ci(cell_pt[(t, rd)].mean(), cell_dr[(t, rd)].mean(1), cell_42[(t, rd)].mean()),
                                 "per_trait_adj": [round(float(x), 4) for x in cell_pt[(t, rd)]]} for rd in READERS}
    for rd in READERS:
        R[f"avg_over_types_{rd}"] = ci(np.mean([cell_pt[(t, rd)].mean() for t in TYPES]), np.mean([cell_dr[(t, rd)].mean(1) for t in TYPES], 0),
                                      np.mean([cell_42[(t, rd)].mean() for t in TYPES]))
    for a, b in (("llm_tuned", "direct_tuned"), ("llm_tuned", "place")):
        for t in TYPES:
            R["per_type"][t][f"{a}_minus_{b}"] = ci(cell_pt[(t, a)].mean() - cell_pt[(t, b)].mean(), cell_dr[(t, a)].mean(1) - cell_dr[(t, b)].mean(1),
                                                     cell_42[(t, a)].mean() - cell_42[(t, b)].mean())
        R[f"avg_over_types_{a}_minus_{b}"] = ci(np.mean([cell_pt[(t, a)].mean() - cell_pt[(t, b)].mean() for t in TYPES]),
                                                np.mean([cell_dr[(t, a)].mean(1) - cell_dr[(t, b)].mean(1) for t in TYPES], 0),
                                                np.mean([cell_42[(t, a)].mean() - cell_42[(t, b)].mean() for t in TYPES]))
    # Tier A (max-|t| simultaneous band over the 25 cells, as the decisive tier_a), descriptive
    for rd in READERS:
        pt = np.stack([cell_pt[(t, rd)] for t in TYPES]); e42 = np.stack([cell_42[(t, rd)] for t in TYPES]); dr = np.stack([cell_dr[(t, rd)] for t in TYPES], 1)
        dev = dr - e42; sdv = dev.std(0, ddof=1); q = float(np.percentile(np.abs(dev / sdv).max((1, 2)), 95)); lo, hi = pt - q * sdv, pt + q * sdv
        R[f"tierA_{rd}"] = {"r": pt.round(4).tolist(), "sim_lo": lo.round(4).tolist(), "sim_hi": hi.round(4).tolist(), "q": round(q, 3),
                            "count": int(((lo > 0) | (hi < 0)).sum()), "per_type": {t: int(((lo[i] > 0) | (hi[i] < 0)).sum()) for i, t in enumerate(TYPES)}}
    # 313 contrast, descriptive (a7_p1 convention)
    b313 = [u for u in bal if all(u in set(data[t]["u"]) for t in TYPES)]; chk["n_313"] = len(b313)
    rb = np.random.default_rng(ra.BSEED).integers(0, len(b313), size=(ra.NBOOT, len(b313)))
    c = lambda D: (D["comment"] + D["search"]) / 2 - (D["like"] + D["watch"]) / 2
    for rd in READERS:
        pts, drs, e42s = {}, {}, {}
        for t in TYPES:
            d = data[t]; pos = {u: i for i, u in enumerate(d["u"])}; ii = np.array([pos[u] for u in b313]); y, Z = d["y"][ii], d["Z"][ii]
            pts[t] = np.mean([ra.partial_r(y, PRED[t][rd][sd][ii], Z).mean() for sd in SEEDS])
            P42 = PRED[t][rd][ra.BSEED][ii]; drs[t] = np.array([ra.partial_r(y[r], P42[r], Z[r]).mean() for r in rb]); e42s[t] = ra.partial_r(y, P42, Z).mean()
        R[f"contrast313_{rd}"] = ci(c(pts), c(drs), c(e42s)); R[f"per_type313_{rd}"] = {t: round(float(pts[t]), 4) for t in TYPES}
    # tuning choices (aggregate frequencies over all outer folds of the 20 split seeds)
    R["tuned_choice_freq"] = {t: {rd: {k: int(v) for k, v in pd.Series([f"{p[0]}|{p[1]}" for sd in SEEDS for p in picks[t][rd][sd]]).value_counts().items()} for rd in picks[t]} for t in TYPES}
    # reproduction check against stored results (no stored number is used as an input)
    rep = {"tenrec_avg_over_types": {rd: [R[f"avg_over_types_{rd}"][0], STORED["tenrec_avg_over_types"][rd]] for rd in STORED["tenrec_avg_over_types"]},
           "tenrec_per_type": {t: {rd: [R["per_type"][t][rd]["mean_adj_r"][0], v] for rd, v in STORED["tenrec_per_type"][t].items()} for t in TYPES},
           "tenrec_contrast313": {rd: [R[f"contrast313_{rd}"][0], v] for rd, v in STORED["tenrec_contrast313"].items()},
           "tenrec_tierA_count": {rd: [R[f"tierA_{rd}"]["count"], v] for rd, v in STORED["tenrec_tierA_count"].items()},
           "chatgpt_mean_adj": {rd: [res_c["readers"][rd]["mean_adj"][0], v] for rd, v in STORED["chatgpt_mean_adj"].items()},
           "chatgpt_direct_tuned_choice": [ch_d, STORED["chatgpt_direct_tuned_choice"]]}
    flat = [abs(a - b) for blk in (rep["tenrec_avg_over_types"], rep["tenrec_contrast313"], rep["chatgpt_mean_adj"]) for a, b in blk.values()] + \
           [abs(a - b) for t in TYPES for a, b in rep["tenrec_per_type"][t].values()]
    rep["max_abs_diff_points"] = round(float(max(flat)), 4); rep["all_within_0.0002"] = bool(max(flat) <= 2e-4)
    rep["note"] = "pairs are [recomputed, stored]; meaningful only on the real data (synthetic run: ignore)"
    res["reproduction_check"] = rep; res["stored_values_for_check"] = STORED
    res["checks"] = chk; res["seconds"] = round(time.time() - t0)
    out = W / "amendment19.json"; out.write_text(json.dumps(res, indent=1))
    if not LOCAL: g("cp", str(out), f"{B}/results_amend19/amendment19.json")
    print(json.dumps({"tenrec_avg": {rd: R[f"avg_over_types_{rd}"] for rd in READERS},
                      "tenrec_diff": {k: v for k, v in R.items() if k.startswith("avg_over_types_llm_tuned_minus")},
                      "tierA": {rd: R[f"tierA_{rd}"]["count"] for rd in READERS}, "contrast313": {rd: R[f"contrast313_{rd}"] for rd in READERS},
                      "chatgpt": {k: v["mean_adj"] for k, v in res_c["readers"].items()},
                      "chatgpt_diff": {k: v for k, v in res_c.items() if k.endswith("_adj")},
                      "reproduction_max_abs_diff": rep["max_abs_diff_points"], "seconds": res["seconds"]}))

if __name__ == "__main__":
    main()

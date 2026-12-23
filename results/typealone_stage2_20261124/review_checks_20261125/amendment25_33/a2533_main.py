"""Amendments 25 to 29 and 31 to 33."""
import json, time, hashlib, subprocess, sys, os, itertools, traceback
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A2533_CODE", "/mnt/secure/code"))
import reanalysis as ra
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A2533_W", "/mnt/secure/a2533")); OUT = W / "out"; OUT.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A2533_LOCAL") == "1"; NPROC = int(os.getenv("A2533_NPROC", os.cpu_count() or 1))
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
FAC = ra.FACETS; GRID_P = [None, 64, 128, 256]; GRID_A = [0.01, 0.1, 1, 10, 100, 300, 1000]
READERS = ["llm", "direct", "place"]; PAIRS_U = list(itertools.combinations(range(5), 2)); PAIRS_O = [(a, b) for a in range(5) for b in range(5) if a != b]
OFF = ~np.eye(5, dtype=bool); TODAY = "2026-12-21"
STORED = {"a9": {"same": 0.1399, "same_minus_diff": 0.1456, "beyond": 0.1287, "expected": 0.0139},
          "a24_same_trait": {"llmxllm": 0.1399, "directxdirect": 0.067, "placexplace": 0.1258, "llmxdirect": 0.0982, "llmxplace": 0.0935, "directxplace": 0.0608},
          "a19_direct_tuned": {"search": 0.0928, "comment": 0.0857, "like": 0.0419, "purchase": 0.0751, "watch": 0.0439},
          "type_means": {"search": 0.1642, "comment": 0.159, "like": 0.0513, "purchase": 0.1154, "watch": 0.0705}, "contrast313": 0.1262,
          "median_chars": {"search": 363, "comment": 474, "like": 900, "purchase": 1009, "watch": 876},
          "chatgpt_primary": 0.2245, "chatgpt_bench": {"search": (82, 0.3074, 0.266), "comment": (70, 0.242, 0.232)},
          "fullmodel_beyond_age_gender": 0.2999, "a17_n": 460}
DOSE = {"search": 1000, "watch": 1000, "purchase": 200, "like": 100, "comment": 100}
OVERLAP_SHA = "00d6c4f6a9af553df6a36b6faabb3b419cc68a16eb667ac58821fee662fd4456"
# IPIP-NEO-120 keying in inventory order (survey_utils.handle_big5_survey B5_QUESTIONS); True = minus-keyed
MINUS = [k == "m" for k in "ppppppppmpppppppppmppppmpppppmppppppppmmpppppppmmpmpmmpppppmpmppppmmmmppmmmppmmmmpmmmppmmmpmpmpmmmmmmmmmmmmmmmmpmmmmpmmm"]
assert len(MINUS) == 120

def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst, want_sha=None):
    if LOCAL or Path(dst).exists() and want_sha is None and Path(str(dst) + ".ok").exists():
        assert Path(dst).exists(), f"input missing: {dst}"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and (want_sha or g("cat", obj + ".sha256")[1].strip()) == sha(dst):
            Path(str(dst) + ".ok").write_text("1"); return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
def r4(x): return None if x is None or not np.isfinite(x) else round(float(x), 4)
def ci(pt, d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0 or not np.isfinite(pt): return [r4(pt), None, None]
    return [r4(pt), r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]
def shifted(pt, d, e):          # decisive convention: point + percentiles(draw - seed-42 estimate)
    d = np.asarray(d, float) - e; return [r4(pt), r4(pt + np.percentile(d, 2.5)), r4(pt + np.percentile(d, 97.5))]
def excl0(c): return c[1] is not None and (c[1] > 0 or c[2] < 0)
def simband(pt, D):
    """pt: (k,), D: (nb, k) draws. Simultaneous 95% band (max-|t| over the k components)."""
    pt = np.asarray(pt, float); D = np.asarray(D, float); sd = (D - pt).std(0, ddof=1)
    q = float(np.percentile(np.abs((D - pt) / sd).max(1), 95)); lo, hi = pt - q * sd, pt + q * sd
    return {"q": round(q, 3), "bands": [[r4(p), r4(l), r4(h)] for p, l, h in zip(pt, lo, hi)],
            "excludes_zero": [bool(l > 0 or h < 0) for l, h in zip(lo, hi)], "half_width": [r4(q * s) for s in sd]}
def boot_partial(Y, P, Z, idx):
    """ra.boot_partial, with a least-squares fallback for a draw whose design is singular (identical otherwise)."""
    try: return ra.boot_partial(Y, P, Z, idx)
    except np.linalg.LinAlgError:
        out = np.empty((len(idx), Y.shape[1]))
        for b, ii in enumerate(idx):
            try: out[b] = ra.boot_partial(Y, P, Z, ii[None, :])[0]
            except np.linalg.LinAlgError: out[b] = ra.partial_r(Y[ii], P[ii], Z[ii])
        return out
def resid(Z, V):
    Z1 = np.column_stack([np.ones(len(Z)), Z]); return V - Z1 @ np.linalg.lstsq(Z1, V, rcond=None)[0]
def zs(V):
    V = V - V.mean(0); sd = np.sqrt((V * V).mean(0)); return V / np.where(sd > 0, sd, np.nan)
def corr_cols(A, Bm):
    A = A - A.mean(0); Bm = Bm - Bm.mean(0); return (A * Bm).sum(0) / np.sqrt((A * A).sum(0) * (Bm * Bm).sum(0))
def write(k, res):
    p = OUT / f"amendment{k}.json"; p.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if not LOCAL: g("cp", str(p), f"{B}/results_amend25_33/amendment{k}.json")
    return p

# ---------------------------------------------------------------- nested tuning, verbatim from amend24_crossreader.py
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

WK = W / "_work"; DATA = {}
def _init(wk):
    global DATA
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    wk = Path(wk); DATA = {}
    for f in wk.glob("*.npy"):
        t, k = f.stem.split("_", 1); DATA.setdefault(t, {})[k] = np.load(f, mmap_mode="r")
def job(arg):
    t, rd, sd = arg; d = DATA[t]
    if rd == "direct": return arg, oof_nested(np.asarray(d["KD"]), np.asarray(d["y"]), sd)
    if rd == "fac": return arg, ra.oof(np.asarray(d["KL"]), np.asarray(d["yf"]), sd)
    return arg, ra.oof(np.asarray(d["KL"]), np.asarray(d["y"]), sd)

# ================================================================ assembly
def assemble(chk, need_direct):
    pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
    chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
    if not LOCAL:
        assert chk["freeze_sha16"] == "6adc19808bb2147b"
        if not (W / "units.txt").exists(): g("cp", f"{B}/freeze/units.txt", str(W / "units.txt"))
        if not (W / "base313" / "ids_comment.txt").exists(): g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    s_all = pd.read_parquet(W / "inputs.parquet"); s_all.index = s_all.index.astype(str)
    s = s_all[s_all[DOMC].notna().all(axis=1)]
    bal = [u for u in bal if u in s.index]; chk["n_313"] = len(bal)
    QIDS = None; rows = {t: {} for t in TYPES}
    for un in (W / "units.txt").read_text().split():
        _, t, src = un.split("__"); p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
        z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
        if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
        E = z["E"][[zq.index(q) for q in QIDS]]
        for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
            if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1)
        if not LOCAL: p.unlink(); Path(str(p) + ".ok").unlink(missing_ok=True)
    for t in TYPES:
        ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
        E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
        for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1)
    assert all(all(u in rows[t] for u in bal) for t in TYPES)
    w1 = survey(W / "big5_survey.parquet")
    data = {}
    for t in TYPES:
        users = sorted(u for u in rows[t] if u in s.index)
        X = np.stack([rows[t][u] for u in users]).astype(np.float32)
        data[t] = dict(u=users, y=s.loc[users, DOMC].to_numpy(float), KL=ra.gram(X), Z=ra.demo_matrix(s.loc[users]))
        del X
        if t in ("search", "comment"):
            data[t]["yf"] = w1.reindex(users)[FAC].to_numpy(float); chk[f"{t}_facet_targets_missing"] = int(np.isnan(data[t]["yf"]).any(1).sum())
        if need_direct:
            pull(f"{B}/results_amend7/p1/emb_{t}.npz", W / f"d_{t}.npz"); z = np.load(W / f"d_{t}.npz", allow_pickle=True)
            dm = dict(zip(np.asarray(z["ids"]).astype(str), z["E"])); XD = np.stack([dm[u] for u in users]).astype(np.float64)
            data[t]["KD"] = XD @ XD.T; del XD, dm
        chk[f"{t}_cohort_n"] = len(users)
    if not LOCAL: chk["n_matches_decisive"] = {t: data[t]["y"].shape[0] for t in TYPES} == {"search": 913, "comment": 796, "like": 819, "purchase": 813, "watch": 813}
    return s_all, s, bal, data, rows

def survey(p):
    d = pd.read_parquet(p)
    if "user_id" in d.columns: d = d.set_index("user_id")
    d.index = d.index.astype(str); return d[~d.index.duplicated()]

def predictions(data, need_direct, chk, t0):
    import shutil; shutil.rmtree(WK, ignore_errors=True); WK.mkdir()
    for t in TYPES:
        for k in ("KL", "KD", "y", "yf"):
            if k in data[t]: np.save(WK / f"{t}_{k}.npy", data[t][k])
    jobs = [(t, "llm", sd) for t in TYPES for sd in SEEDS + [ra.BSEED]] + [(t, "fac", sd) for t in ("search", "comment") for sd in SEEDS]
    if need_direct: jobs = [(t, "direct", sd) for t in TYPES for sd in SEEDS] + jobs
    PRED = {t: {"llm": {}, "direct": {}, "fac": {}} for t in TYPES}
    with mp.get_context("spawn").Pool(NPROC, initializer=_init, initargs=(str(WK),)) as pool:
        for k, ((t, rd, sd), P) in enumerate(pool.imap_unordered(job, jobs)):
            PRED[t][rd][sd] = P
            if k % 25 == 0: print("pred", k, "/", len(jobs), round(time.time() - t0), flush=True)
    shutil.rmtree(WK, ignore_errors=True)
    for t in TYPES:
        d = data[t]; d["Pm"] = np.mean([PRED[t]["llm"][sd] for sd in SEEDS], 0); d["P42"] = PRED[t]["llm"][ra.BSEED]
        d["pt_typemean"] = float(np.mean([ra.partial_r(d["y"], PRED[t]["llm"][sd], d["Z"]).mean() for sd in SEEDS]))
        d["pt_cells"] = np.mean([ra.partial_r(d["y"], PRED[t]["llm"][sd], d["Z"]) for sd in SEEDS], 0)
        d["seed_preds"] = [PRED[t]["llm"][sd] for sd in SEEDS]
        if need_direct: d["Pdir"] = np.mean([PRED[t]["direct"][sd] for sd in SEEDS], 0); d["a19"] = float(np.mean([ra.partial_r(d["y"], PRED[t]["direct"][sd], d["Z"]).mean() for sd in SEEDS]))
        if PRED[t]["fac"]:
            d["Pfac"] = np.mean([PRED[t]["fac"][sd] for sd in SEEDS], 0)
            ok = ~np.isnan(d["yf"]).any(1)
            d["fac_pt_cells"] = np.mean([ra.partial_r(d["yf"][ok], PRED[t]["fac"][sd][ok], d["Z"][ok]) for sd in SEEDS], 0)
    chk["typemeans_recomputed_vs_stored"] = {t: [r4(data[t]["pt_typemean"]), STORED["type_means"][t]] for t in TYPES}

def idx_of(d, ids):
    pos = {u: i for i, u in enumerate(d["u"])}; return np.array([pos[u] for u in ids])

# ================================================================ Amendment 25
def part25(ctx):
    s_all, s, bal, data = ctx["s_all"], ctx["s"], ctx["bal"], ctx["data"]; t0 = time.time(); n = len(bal)
    res = {"amendment": 25, "status": "exploratory", "real_data": not LOCAL, "n": n, "deviations": []}
    P = {t: data[t]["Pm"][idx_of(data[t], bal)] for t in TYPES}; yb = s.loc[bal, DOMC].to_numpy(float); Zb = ra.demo_matrix(s.loc[bal])
    # reproduction of the Amendment 9 primary
    R = {t: resid(Zb, P[t]) for t in TYPES}
    rep = float(np.mean([corr_cols(R[TYPES[a]], R[TYPES[b]]).mean() for a, b in PAIRS_U]))
    res["reproduction_amendment9_primary"] = {"recomputed": r4(rep), "stored": STORED["a9"]["same"], "within_1e-4": bool(abs(round(rep, 4) - STORED["a9"]["same"]) <= 1e-4)}
    if not LOCAL and not res["reproduction_amendment9_primary"]["within_1e-4"]:
        res["stopped"] = "reproduction check failed; nothing else computed"; return res
    # ---- (a) household fields: list fixed from availability counts alone, written before any agreement
    hh = pd.read_pickle(W / "hh.pkl"); hh.index = hh.index.astype(str); H = hh.reindex(bal)
    def missing(v):
        if v is None: return True
        if isinstance(v, float) and np.isnan(v): return True
        if isinstance(v, (list, tuple, np.ndarray, dict, set)): return len(v) == 0
        if isinstance(v, str): return v.strip() == ""
        try: return bool(pd.isna(v))
        except Exception: return False
    def norm(v):
        if isinstance(v, (list, tuple, np.ndarray, set)): return "|".join(sorted(str(x) for x in v))
        if isinstance(v, dict): return json.dumps(v, sort_keys=True, default=str)
        return str(v)
    NAMES = {"11942d09-1468-4297-9d18-28cc36d235b3": "employment", "4516f974-cc58-4e5c-a168-9bc2352e9f94": "professional_field",
             "681532b5-2cac-47d4-a1e3-fbfcfde609d6": "housing", "72b430f8-1a7b-456d-89eb-763591f59cfc": "online_shopping_spending",
             "45b5962e-5072-4c8d-8f5f-12b68c384f25": "education (survey item)", "4fb61db3-ddf8-455d-bd91-5284a60f415a": "household net income (survey item)"}
    miss = {c: np.array([missing(v) for v in H[c]]) for c in H.columns}
    avail = {str(c): int((~miss[c]).sum()) for c in H.columns}
    sel = [c for c in H.columns if avail[str(c)] >= 0.5 * n]
    edu_inc = {"education_fields": [str(c) for c in H.columns if "educ" in str(c).lower() or "degree" in str(c).lower() or NAMES.get(str(c), "").startswith("education")],
               "income_fields": [str(c) for c in H.columns if "income" in str(c).lower() or "income" in NAMES.get(str(c), "")]}
    res["a_household_fields"] = {"source": "build_household_df(profile source household column), as hh_adjusted.py", "n_313": n,
                                 "availability_in_313": {k: {"n": v, "name": NAMES.get(k, k)} for k, v in sorted(avail.items(), key=lambda kv: -kv[1])},
                                 "rule": "answer for at least 50% of the 313", "selected": [str(c) for c in sel], **edu_inc,
                                 "education_selected": [c for c in edu_inc["education_fields"] if c in map(str, sel)],
                                 "income_selected": [c for c in edu_inc["income_fields"] if c in map(str, sel)],
                                 "fixed_at_seconds": round(time.time() - t0)}
    write(25, res)                                                  # list on disk before any agreement is computed
    cols, desc = [], []
    for c in sel:
        m = miss[c]; vals = [None if mm else v for v, mm in zip(H[c], m)]
        num = pd.to_numeric(pd.Series([v if not isinstance(v, (list, tuple, dict, set, np.ndarray)) else np.nan for v in vals]), errors="coerce")
        is_num = bool(num[~m].notna().all()) and (~m).sum() > 0
        if is_num:
            cols.append(np.where(m, 0.0, num.fillna(0).to_numpy(float))); desc.append((str(c), "numeric", "value", True))
            if m.any(): cols.append(m.astype(float)); desc.append((str(c), "numeric", "missing", False))
        else:
            lev = pd.Series([("__missing__" if mm else norm(v)) for v, mm in zip(H[c], m)])
            for L, cnt in lev.value_counts().items():
                if cnt >= 20: cols.append((lev == L).to_numpy(float)); desc.append((str(c), "categorical", "level", False))
    keep = [k for k, (_, _, _, always) in enumerate(desc) if always or 20 <= cols[k].sum() <= n - 20]
    base = np.column_stack([np.ones(n), Zb]); kept = []
    for k in keep:
        cand = np.column_stack([base] + [cols[j] for j in kept + [k]])
        if np.linalg.matrix_rank(cand) == cand.shape[1]: kept.append(k)
    XH = np.column_stack([cols[k] for k in kept]) if kept else np.zeros((n, 0))
    any_hh = ~np.all(np.column_stack([miss[c] for c in H.columns]), axis=1) if len(H.columns) else np.zeros(n, bool)
    res["a_household_fields"]["design_columns"] = int(XH.shape[1]); res["a_household_fields"]["n_with_any_household_answer"] = int(any_hh.sum())
    res["a_household_fields"]["columns_per_field"] = {f: sum(1 for k in kept if desc[k][0] == f) for f in map(str, sel)}
    # ---- (b) text proxies per type (313), on the record text the reader saw
    T = pd.read_parquet(W / "text.parquet"); T = T[T.user_id.isin(bal)]
    XT, tinfo = {}, {}
    for t in TYPES:
        d = T[T.type == t].set_index("user_id").reindex(bal)
        nohit = d["eng_nohit"].to_numpy(float) > 0; es = d["eng_share"].to_numpy(float); mu = np.nanmean(es[~nohit]) if (~nohit).any() else 0.0
        es = np.where(nohit, mu, es)
        cols_t = [d["logchars"].to_numpy(float), es, d["punct100"].to_numpy(float)] + ([nohit.astype(float)] if nohit.any() and not nohit.all() else [])
        XT[t] = np.column_stack(cols_t)
        tinfo[t] = {"n_no_function_word_hit": int(nohit.sum()), "median_chars_v1": r4(float(np.median(np.exp(d["logchars"])))),
                    "mean_english_share": r4(float(np.mean(es))), "median_punct_per_100": r4(float(np.median(d["punct100"])))}
    res["b_text_proxies"] = {"per_type_in_313": tinfo, "proxies": ["log characters", "English share among listed function words (no hit: type mean + indicator)", "punctuation marks (Unicode P) per 100 characters"]}
    def covmat(kind, a, b, ii):
        parts = [Zb[ii]]
        if kind in ("a", "c"): parts.append(XH[ii])
        if kind in ("b", "c"): parts += [XT[TYPES[a]][ii], XT[TYPES[b]][ii]]
        return np.column_stack(parts)
    def stats(kind, ii):
        y = yb[ii]; same, diff, bey, exp = [], [], [], []
        for a, b in PAIRS_U:
            Zp = covmat(kind, a, b, ii); Pa, Pb = P[TYPES[a]][ii], P[TYPES[b]][ii]
            Ra, Rb = resid(Zp, Pa), resid(Zp, Pb); C = zs(Ra).T @ zs(Rb) / len(ii)
            same.append(np.diag(C).mean()); diff.append(C[OFF].mean())
            bey.append(np.mean([corr_cols(resid(np.column_stack([Zp, y[:, d]]), Pa[:, [d]]), resid(np.column_stack([Zp, y[:, d]]), Pb[:, [d]]))[0] for d in range(5)]))
            exp.append(np.mean(ra.partial_r(y, Pa, Zp) * ra.partial_r(y, Pb, Zp)))
        return np.array([np.mean(same), np.mean(diff), np.mean(bey), np.mean(exp)])
    def run(kind, ii_full, label):
        bi = ra.boot_idx(len(ii_full)); pt = stats(kind, ii_full); D = np.array([stats(kind, ii_full[r]) for r in bi])
        base_pt = stats("0", ii_full); BD = np.array([stats("0", ii_full[r]) for r in bi])
        out = {"n": int(len(ii_full)), "same_trait": ci(pt[0], D[:, 0]), "diff_trait": ci(pt[1], D[:, 1]),
               "same_minus_diff": ci(pt[0] - pt[1], D[:, 0] - D[:, 1]), "beyond_selfreport": ci(pt[2], D[:, 2]),
               "expected_if_only_via_selfreport": ci(pt[3], D[:, 3]),
               "beside_age_gender_only_same_people": {"same_trait": ci(base_pt[0], BD[:, 0]), "same_minus_diff": ci(base_pt[0] - base_pt[1], BD[:, 0] - BD[:, 1]),
                                                      "beyond_selfreport": ci(base_pt[2], BD[:, 2]), "expected_if_only_via_selfreport": ci(base_pt[3], BD[:, 3])},
               "share_of_age_gender_same_trait_remaining": ci(pt[0] / base_pt[0], D[:, 0] / BD[:, 0])}
        print("A25", label, out["same_trait"], round(time.time() - t0), flush=True); return out
    full = np.arange(n); res["amendment9_stored"] = STORED["a9"]
    res["results"] = {"a_household": run("a", full, "a"), "b_text_proxies": run("b", full, "b"), "c_both": run("c", full, "c")}
    sub = np.where(any_hh)[0]
    res["sensitivity_with_household_answer"] = {"n": int(len(sub)), "a_household": run("a", sub, "a-sub"), "c_both": run("c", sub, "c-sub")} if len(sub) >= 30 else {"n": int(len(sub)), "note": "fewer than 30"}
    c = res["results"]["c_both"]["same_trait"]
    if c[1] is not None and c[1] > 0: res["reading"] = "the agreement holds beyond household items and these text proxies"
    elif c[1] is not None and c[1] <= 0 <= c[2]: res["reading"] = ("the agreement does not hold beyond household items and these text proxies; the claim of a consistent "
                                                                  "picture is narrowed to what one common reader of the same text sees")
    else: res["reading"] = "interval of (c) lies below zero: not covered by the rule's two sentences; reported as is"
    res["implementation"] = {"household_coding": "numeric fields linear (zero fill) with missing indicator; categorical fields as dummies with 'missing' as level (multi-choice answers as the sorted set); levels and indicators kept if 20 <= count <= n-20; columns kept only if they raise the rank of [1, age, age^2, female, female x age, kept]; coding fixed on the full 313",
                             "text_proxies": "a pair's six proxies (plus no-hit indicators where they vary) partialled out of both predictions",
                             "bootstrap": "ra.boot_idx (2,000 draws, seed 42) over the analysed people; residualisation repeated within each draw; same draws for the age-and-gender-only values beside"}
    res["checks"] = {"real_data": not LOCAL}; res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 26
def part26(ctx):
    s, bal, data = ctx["s"], ctx["bal"], ctx["data"]; t0 = time.time(); n = len(bal)
    res = {"amendment": 26, "status": "descriptive", "real_data": not LOCAL, "n": n, "types": TYPES, "traits": list("NEOAC")}
    place = {}
    for t in TYPES:
        pull(f"{B}/results_amend12/placement_{t}.parquet", W / f"pl_{t}.parquet"); d = pd.read_parquet(W / f"pl_{t}.parquet"); d.index = d.index.astype(str)
        d = d[d["ok"].astype(bool)]; place[t] = d
    P = {rd: {} for rd in READERS}
    for t in TYPES:
        ii = idx_of(data[t], bal); P["llm"][t] = data[t]["Pm"][ii]; P["direct"][t] = data[t]["Pdir"][ii]
        P["place"][t] = place[t].loc[bal, ["N", "E", "O", "A", "C"]].to_numpy(float)
    yb = s.loc[bal, DOMC].to_numpy(float); Zb = ra.demo_matrix(s.loc[bal])
    rep = {f"a19_direct_tuned_{t}": [r4(data[t]["a19"]), STORED["a19_direct_tuned"][t]] for t in TYPES}
    def mats(ii):
        Z = Zb[ii]; S = {(rd, t): zs(resid(Z, P[rd][t][ii])) for rd in READERS for t in TYPES}; m = len(ii); out = {}
        for a_, b_ in [("llm", "llm"), ("direct", "direct"), ("place", "place"), ("llm", "direct"), ("llm", "place"), ("direct", "place")]:
            pairs = PAIRS_U if a_ == b_ else PAIRS_O
            M = np.mean([S[(a_, TYPES[a])].T @ S[(b_, TYPES[b])] / m for a, b in pairs], 0)
            out[f"{a_}x{b_}"] = (M + M.T) / 2 if a_ == b_ else M
        out["llm_pairs_same"] = np.array([np.diag(S[("llm", TYPES[a])].T @ S[("llm", TYPES[b])] / m) for a, b in PAIRS_U])
        return out
    full = np.arange(n); pt = mats(full)
    for k, v in STORED["a24_same_trait"].items(): rep[f"mean_diagonal_{k}"] = [r4(np.diag(pt[k]).mean()), v]
    rep["max_abs_diff"] = r4(max(abs(a - b) for a, b in rep.values())); rep["all_within_1e-4"] = bool(rep["max_abs_diff"] <= 1e-4)
    res["reproduction_check"] = rep
    if not LOCAL and not rep["all_within_1e-4"]: res["stopped"] = "reproduction check failed"; return res
    BD = [mats(r) for r in ra.boot_idx(n)]
    res["matrices"] = {}
    for k in pt:
        if k == "llm_pairs_same": continue
        M = pt[k]; D = np.stack([b[k] for b in BD])
        res["matrices"][k] = {"rows": "traits of the first reader" if k.split("x")[0] != k.split("x")[1] else "traits (symmetrised)",
                              "entries": [[ci(M[i, j], D[:, i, j]) for j in range(5)] for i in range(5)],
                              "diagonal_interval_includes_zero": ["NEOAC"[i] for i in range(5) if not excl0(ci(M[i, i], D[:, i, i]))],
                              "mean_diagonal": ci(np.diag(M).mean(), np.trace(D, axis1=1, axis2=2) / 5)}
    D = np.stack([b["llm_pairs_same"] for b in BD])
    res["R1_same_trait_per_type_pair_and_trait"] = {f"{TYPES[a]}-{TYPES[b]}": {d: ci(pt["llm_pairs_same"][k, j], D[:, k, j]) for j, d in enumerate("NEOAC")}
                                                    for k, (a, b) in enumerate(PAIRS_U)}
    res["reading"] = "descriptive; matrices printed in full; no claim about differences between traits from pointwise intervals"
    res["implementation"] = {"within_reader": "average over the ten unordered type pairs, then (M + M')/2", "across_readers": "average over the 20 ordered type pairs (A != B), rows = traits of the first reader",
                             "residuals": "on age, age^2, female, female x age within the 313; residualised within each bootstrap draw"}
    res["checks"] = {"real_data": not LOCAL}; res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 27
def part27(ctx):
    s, bal, data = ctx["s"], ctx["bal"], ctx["data"]; t0 = time.time()
    res = {"amendment": 27, "status": "exploratory, with a gate", "real_data": not LOCAL}
    w1, w2 = survey(W / "big5_survey.parquet"), survey(W / "big5_survey_w2.parquet")
    pairs = sorted(set(w1.index[w1[DOMC].notna().all(axis=1)]) & set(w2.index[w2[DOMC].notna().all(axis=1)]))
    S = {}
    for t in TYPES:
        d = data[t]; Rz = zs(resid(d["Z"], d["Pm"])); S[t] = dict(zip(d["u"], Rz))
    ntypes = {u: sum(u in S[t] for t in TYPES) for u in pairs}
    people = [u for u in pairs if ntypes[u] >= 2 and u in s.index]
    res["counts"] = {"n_pairs_complete_both_waves": len(pairs), "n": len(people), "n_in_313": int(len(set(people) & set(bal))),
                     "types_per_person": {k: sum(1 for u in people if ntypes[u] == k) for k in range(2, 6)},
                     "n_with_at_least_three_types": sum(1 for u in people if ntypes[u] >= 3),
                     "pairs_with_0_or_1_types": sum(1 for u in pairs if ntypes[u] < 2)}
    write(27, res)                                                # counts on disk before any estimate
    res["gate"] = {"rule": "test only if n >= 150", "passed": len(people) >= 150}
    if not res["gate"]["passed"]:
        res["reading"] = "the test was not possible in this sample (n below 150); counts only"; res["seconds"] = round(time.time() - t0); return res
    def est(ppl):
        Sh = np.stack([np.mean([S[t][u] for t in TYPES if u in S[t]], 0) for u in ppl])
        Y1 = w1.loc[ppl, DOMC].to_numpy(float); Y2 = w2.loc[ppl, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[ppl]); n = len(ppl)
        pt = np.array([ra.partial_r(Y2[:, [j]], Sh[:, [j]], np.column_stack([Z, Y1[:, j]]))[0] for j in range(5)])
        bi = ra.boot_idx(n); dr = np.column_stack([boot_partial(Y2[:, [j]], Sh[:, [j]], np.column_stack([Z, Y1[:, j]]), bi)[:, 0] for j in range(5)])
        m = ci(pt.mean(), dr.mean(1))
        return {"n": n, "mean_over_traits": m, "half_width": r4((m[2] - m[1]) / 2), "per_trait": {d: ci(pt[j], dr[:, j]) for j, d in enumerate("NEOAC")}}
    res["primary"] = est(people)
    p3 = [u for u in people if ntypes[u] >= 3]
    res["at_least_three_types"] = est(p3) if len(p3) >= 30 else {"n": len(p3), "note": "fewer than 30"}
    m = res["primary"]["mean_over_traits"]
    res["reading"] = ("the component shared across types carries trait variance that a single sitting of the questionnaire misses" if m[1] > 0
                      else f"no evidence for this, which is not evidence against it at this n; interval half-width {res['primary']['half_width']}")
    res["implementation"] = {"shared_component": "per type: per-person mean prediction (20 splits) residualised on age, age^2, female, female x age and standardised within the type's full decisive cohort; mean over the person's available types",
                             "statistic": "partial r of the shared component with the wave-2 score beyond the same trait's wave-1 score (wave-1 file) and age, age^2, female, female x age (analysis_inputs); bootstrap over the analysed people, shared component held fixed"}
    res["context_amendment17_n_full_model"] = STORED["a17_n"]; res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 28
def chars_of(t, ids):
    T = ctxT(); d = T[T.type == t].set_index("user_id"); return d.loc[ids, "chars"].to_numpy(float)
_T = None
def ctxT():
    global _T
    if _T is None: _T = pd.read_parquet(W / "text.parquet")
    return _T
def part28(ctx):
    s, bal, data = ctx["s"], ctx["bal"], ctx["data"]; t0 = time.time()
    res = {"amendment": 28, "status": "descriptive", "real_data": not LOCAL, "deviations": []}
    tc = json.loads((W / "a2533_text_checks.json").read_text())
    res["chars_definition"] = {"variant_used": tc.get("chars_variant_used"), "reproduces_stored_medians": tc.get("chars_variant_reproduces_stored_medians"),
                               "cohort_medians_by_variant": tc.get("cohort_median_chars_by_variant"), "stored": STORED["median_chars"]}
    if not tc.get("chars_variant_reproduces_stored_medians"):
        res["deviations"].append(f"{TODAY}: no character-count variant reproduced the stored cohort medians; the recomputed medians (variant v1) are used for points and draws")
    union = sorted(set().union(*[set(data[t]["u"]) for t in TYPES])); nu = len(union); upos = {u: i for i, u in enumerate(union)}
    draws = np.random.default_rng(ra.BSEED).integers(0, nu, size=(ra.NBOOT, nu))
    pull(f"{B}/results/final/overlap_draws.npz", W / "overlap_draws.npz", None if LOCAL else OVERLAP_SHA)
    ov = None if LOCAL else np.load(W / "overlap_draws.npz")
    per, repchk = {}, {}
    for t in TYPES:
        d = data[t]; ch = chars_of(t, d["u"]); med_rec = float(np.median(ch))
        med = float(STORED["median_chars"][t]) if tc.get("chars_variant_reproduces_stored_medians") else med_rec
        mem = np.zeros(nu, bool); mem[[upos[u] for u in d["u"]]] = True; loc = np.cumsum(mem) - 1
        rb, mb = np.empty(ra.NBOOT), np.empty(ra.NBOOT)
        for b, row in enumerate(draws):
            sel = loc[row[mem[row]]]; rb[b] = ra.partial_r(d["y"][sel], d["P42"][sel], d["Z"][sel]).mean(); mb[b] = np.median(ch[sel])
        e42 = ra.partial_r(d["y"], d["P42"], d["Z"]).mean(); pt = d["pt_typemean"]
        if ov is not None:
            sd_ = ov[f"cohorts|search+comment+like+purchase+watch|{t}|adj_draws"].astype(float).mean(1)
            repchk[t] = {"max_abs_diff_draws_vs_stored": float(np.abs(sd_ - rb).max()), "e42_vs_stored": [r4(e42), r4(ov[f"cohorts|search+comment+like+purchase+watch|{t}|adj_42"].mean())]}
        ratio = lambda r, m: r / (m / 100.0)
        per[t] = {"n": len(d["u"]), "mean_partial_r": [r4(pt), STORED["type_means"][t]], "median_chars": [med, med_rec],
                  "ratio_per_100_chars": shifted(ratio(pt, med), ratio(rb, mb), ratio(e42, med))}
    res["i_per_type"] = per; res["i_reproduction_decisive_draws"] = repchk
    res["i_note"] = "mean_partial_r: [recomputed, stored]; median_chars: [used for the point, recomputed]; interval = point + percentiles(draw - seed-42 estimate), draws = the decisive joint draws over the union (default_rng(42)), median recomputed in each draw"
    # 313 contrast of the ratios (same people)
    n3 = len(bal); bi = ra.boot_idx(n3); o = {}
    for t in TYPES:
        d = data[t]; ii = idx_of(d, bal); y, Z = d["y"][ii], d["Z"][ii]; ch = chars_of(t, bal)
        pt = np.mean([ra.partial_r(y, P[ii], Z).mean() for P in d["seed_preds"]]); e42 = ra.partial_r(y, d["P42"][ii], Z).mean()
        dr = boot_partial(y, d["P42"][ii], Z, bi).mean(1); md = np.array([np.median(ch[r]) for r in bi]); m0 = float(np.median(ch))
        o[t] = dict(pt=pt, e42=e42, dr=dr, md=md, m0=m0)
    CON = lambda f: (f("comment") + f("search")) / 2 - (f("like") + f("watch")) / 2
    res["i_contrast313_unratioed_check"] = {"recomputed": r4(CON(lambda t: o[t]["pt"])), "stored": STORED["contrast313"]}
    res["i_contrast313_ratios"] = shifted(CON(lambda t: o[t]["pt"] / (o[t]["m0"] / 100)), CON(lambda t: o[t]["dr"] / (o[t]["md"] / 100)), CON(lambda t: o[t]["e42"] / (o[t]["m0"] / 100)))
    res["i_313_per_type"] = {t: {"mean_partial_r": r4(o[t]["pt"]), "median_chars": o[t]["m0"], "ratio": shifted(o[t]["pt"] / (o[t]["m0"] / 100), o[t]["dr"] / (o[t]["md"] / 100), o[t]["e42"] / (o[t]["m0"] / 100))} for t in TYPES}
    # (ii) median split within each cohort
    def halves(y, P, Z, ch):
        m = np.median(ch); sh, lo = ch <= m, ch > m
        a = ra.partial_r(y[sh], P[sh], Z[sh]).mean() if sh.sum() > 10 else np.nan; b = ra.partial_r(y[lo], P[lo], Z[lo]).mean() if lo.sum() > 10 else np.nan
        return a, b, sh.sum(), lo.sum(), np.median(ch[sh]), np.median(ch[lo])
    res["ii_median_split"] = {}
    for t in TYPES:
        d = data[t]; ch = chars_of(t, d["u"]); a, b, na, nb, ma, mb = halves(d["y"], d["Pm"], d["Z"], ch)
        D = np.array([halves(d["y"][r], d["Pm"][r], d["Z"][r], ch[r])[:2] for r in ra.boot_idx(len(ch))])
        res["ii_median_split"][t] = {"n": len(ch), "n_shorter": int(na), "n_longer": int(nb), "median_chars_shorter": float(ma), "median_chars_longer": float(mb),
                                     "shorter": ci(a, D[:, 0]), "longer": ci(b, D[:, 1]), "longer_minus_shorter": ci(b - a, D[:, 1] - D[:, 0])}
    res["ii_note"] = "per-person mean predictions over the 20 splits; split at the cohort median (shorter: <= median); residualised within the half; halves re-formed in each draw (ra.boot_idx over the cohort); percentile intervals"
    res["reading"] = "descriptive; characters are not information; no claim beyond the printed values"
    res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 29
def part29(ctx):
    s, data = ctx["s"], ctx["data"]; t0 = time.time()
    res = {"amendment": 29, "status": "descriptive", "real_data": not LOCAL}
    ta = json.loads((W / "tier_a.json").read_text()); dr = pd.read_csv(W / "correlation_by_item_count.csv")
    ten = dr[dr["count"] == 10].set_index("variant")
    res["i_stored"] = {t: {"typealone_unadjusted_mean_r": r4(np.mean(ta["raw"]["r"][i])), "typealone_adjusted_mean_r": r4(np.mean(ta["adj"]["r"][i])),
                           "dose_response_ten_record_point_r": r4(float(ten.loc[t, "r"])) if t in ten.index else None,
                           "dose_response_n": int(ten.loc[t, "n"]) if t in ten.index else None} for i, t in enumerate(ta["raw"]["types"])}
    res["i_note"] = "no new computation: tier_a.json raw/adj cells (mean of five) and correlation_by_item_count.csv (count = 10; mean of five raw r)"
    tc = json.loads((W / "a2533_text_checks.json").read_text()); T = ctxT()
    res["ii_counts_source"] = {"window": f"365 days before {tc.get('dose_counts_window_end')} (dose-response cohorts' build time)", "concordance_with_cohort_files": tc.get("dose_counts_concordance")}
    res["ii"] = {}
    for t in TYPES:
        d = data[t]; c = T[T.type == t].set_index("user_id").reindex(d["u"])["count365"].to_numpy(float)
        m = c >= DOSE[t]; nn = int(m.sum()); entry = {"threshold": DOSE[t], "n_cohort": len(d["u"]), "n_meeting": nn, "n_count_missing": int(np.isnan(c).sum())}
        if nn < 100: entry["note"] = "fewer than 100: n only"
        else:
            y, P, Z = d["y"][m], d["Pm"][m], d["Z"][m]; bi = ra.boot_idx(nn)
            entry["unadjusted_mean_r"] = ci(ra.r_cols(y, P).mean(), ra.boot_r(y, P, bi).mean(1))
            entry["adjusted_mean_r"] = ci(ra.partial_r(y, P, Z).mean(), boot_partial(y, P, Z, bi).mean(1))
        entry["beside_full_cohort_same_predictions"] = {"unadjusted": r4(ra.r_cols(d["y"], d["Pm"]).mean()), "adjusted": r4(ra.partial_r(d["y"], d["Pm"], d["Z"]).mean())}
        res["ii"][t] = entry
    res["reading"] = "descriptive; the two analyses still differ in statement set (15 against 120), generation run and people; (ii) removes only the difference in who is included"
    res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 31 (i)
def part31(ctx):
    s, bal, data = ctx["s"], ctx["bal"], ctx["data"]; t0 = time.time()
    res = {"amendment": 31, "status": "exploratory", "real_data": not LOCAL}
    fs = json.loads((W / "facets_facets.json").read_text())["cohorts"] if (W / "facets_facets.json").exists() else None
    rep = {}
    for t in ("search", "comment"):
        d = data[t]; rep[f"domains_{t}_max_abs_diff_vs_tier_a"] = r4(float(np.abs(np.round(d["pt_cells"], 4) - np.array(ctx["tier_a"]["adj"]["r"][TYPES.index(t)])).max())) if ctx.get("tier_a") else None
        if fs: rep[f"facets_{t}_max_abs_diff_vs_amendment5"] = r4(float(np.abs(np.round(d["fac_pt_cells"], 4) - np.array(fs["A"]["r"][fs["A"]["types"].index(t)])).max()))
    vals = [v for v in rep.values() if v is not None]; rep["all_within_1e-4"] = bool(vals) and max(vals) <= 1e-4
    res["reproduction_check"] = rep
    if not LOCAL and not rep["all_within_1e-4"]: res["stopped"] = "reproduction check failed"; return res
    both = sorted(set(data["search"]["u"]) & set(data["comment"]["u"]))
    def compare(ppl, key, cols):
        iS, iC = idx_of(data["search"], ppl), idx_of(data["comment"], ppl)
        y = (s.loc[ppl, DOMC].to_numpy(float) if key == "Pm" else data["search"]["yf"][iS]); Z = ra.demo_matrix(s.loc[ppl])
        ok = ~np.isnan(y).any(1); y, Z, iS, iC = y[ok], Z[ok], iS[ok], iC[ok]
        PS, PC = data["search"][key][iS], data["comment"][key][iC]; n = len(y); bi = ra.boot_idx(n)
        a, b = ra.partial_r(y, PS, Z), ra.partial_r(y, PC, Z); DA, DB = boot_partial(y, PS, Z, bi), boot_partial(y, PC, Z, bi)
        sb = simband(b - a, DB - DA)
        return {"n": n, "columns": cols, "search": {c: ci(a[j], DA[:, j]) for j, c in enumerate(cols)}, "comment": {c: ci(b[j], DB[:, j]) for j, c in enumerate(cols)},
                "comment_minus_search": {c: ci(b[j] - a[j], DB[:, j] - DA[:, j]) for j, c in enumerate(cols)},
                "comment_minus_search_simultaneous_band": dict(zip(["q", "bands", "excludes_zero", "half_width"], [sb["q"], dict(zip(cols, sb["bands"])), dict(zip(cols, sb["excludes_zero"])), dict(zip(cols, sb["half_width"]))])),
                "mean_over_columns": {"search": ci(a.mean(), DA.mean(1)), "comment": ci(b.mean(), DB.mean(1)), "comment_minus_search": ci(b.mean() - a.mean(), DB.mean(1) - DA.mean(1))}}
    res["i_comments_vs_search"] = {"n_in_both_cohorts": len(both), "expected": 429,
                                   "domains_both_cohorts": compare(both, "Pm", list("NEOAC")),
                                   "domains_313": compare(bal, "Pm", list("NEOAC")),
                                   "facets_both_cohorts": compare(both, "Pfac", [c.replace("b5_", "").replace("_f", "") for c in FAC]),
                                   "facets_313": compare(bal, "Pfac", [c.replace("b5_", "").replace("_f", "") for c in FAC])}
    # (ii) ChatGPT, pooled Amendment 6 model (chatgpt_transfer.py verbatim up to the predictions)
    cg = ctx["chatgpt"]; res["ii_chatgpt"] = {"reproduction_check": cg["rep"]}
    if not LOCAL and not cg["rep"]["all_within_1e-4"]: res["ii_chatgpt"]["stopped"] = "reproduction check failed"
    else:
        for t in ("search", "comment"):
            common = [u for u in cg["bench"][t] if u in cg["posc"]]
            ii = np.array([cg["posc"][u] for u in common]); jj = np.array([cg["bench"][t].index(u) for u in common])
            y = s.loc[common, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[common]); n = len(common); bi = ra.boot_idx(n)
            Pc_, Pb_ = cg["Pc"][ii], cg["Pb"][t][jj]; a, b = ra.partial_r(y, Pc_, Z), ra.partial_r(y, Pb_, Z)
            DA, DB = boot_partial(y, Pc_, Z, bi), boot_partial(y, Pb_, Z, bi); sb = simband(a - b, DA - DB)
            res["ii_chatgpt"][f"chatgpt_vs_{t}"] = {"n": n, "chatgpt": {d: ci(a[j], DA[:, j]) for j, d in enumerate("NEOAC")}, t: {d: ci(b[j], DB[:, j]) for j, d in enumerate("NEOAC")},
                                                     f"chatgpt_minus_{t}": {d: ci(a[j] - b[j], DA[:, j] - DB[:, j]) for j, d in enumerate("NEOAC")},
                                                     f"chatgpt_minus_{t}_simultaneous_band": {"q": sb["q"], "bands": dict(zip("NEOAC", sb["bands"])), "excludes_zero": dict(zip("NEOAC", sb["excludes_zero"])), "half_width": dict(zip("NEOAC", sb["half_width"]))},
                                                     "means_over_domains": {"chatgpt": r4(a.mean()), t: r4(b.mean())}}
    res["reading_rule"] = "a trait is read differently from two kinds of records only if the simultaneous band of the difference excludes zero; otherwise no evidence for a difference, with the band's half-width as what could have been detected"
    flags = {}
    for k in ("domains_both_cohorts", "domains_313", "facets_both_cohorts", "facets_313"):
        ez = res["i_comments_vs_search"][k]["comment_minus_search_simultaneous_band"]["excludes_zero"]; flags[k] = [c for c, v in ez.items() if v]
    for t in ("search", "comment"):
        k = f"chatgpt_vs_{t}"
        if k in res["ii_chatgpt"]: flags[k] = [c for c, v in res["ii_chatgpt"][k][f"chatgpt_minus_{t}_simultaneous_band"]["excludes_zero"].items() if v]
    res["traits_with_band_excluding_zero"] = flags
    res["implementation"] = {"predictions": "per-person mean over the 20 splits of each type's full-cohort out-of-fold prediction (domains); facets: the same pipeline with the 30 facet targets (Amendment 5 F-A), per-person mean over the 20 splits",
                             "paired_bootstrap": "ra.boot_idx over the people analysed; the same draws for both types", "simultaneous_band": "max-|t| over the components of draw - point"}
    res["seconds"] = round(time.time() - t0); return res

def chatgpt_model(ctx):
    """chatgpt_transfer.py, verbatim from the assembly to the predictions (Pc, Pb), on the same freeze set."""
    s, bal = ctx["s"], set(ctx["bal"]); W2 = W
    pull(f"{B}/results_amend7/chatgpt/chatgpt_emb.npz", W2 / "chatgpt_emb.npz")
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W2 / "freeze.tsv").read_text().splitlines() if l.strip())}
    C = np.load(W2 / "chatgpt_emb.npz", allow_pickle=True)
    cq = [str(q) for q in C["qids"]]; QIDS = sorted(cq, key=lambda q: int(q.split("q")[-1]))
    Xc = C["E"][[cq.index(q) for q in QIDS]]
    cids = np.asarray(C["ids"]).astype(str); keep = np.array([u in s.index for u in cids]); cids = cids[keep]
    Xc = np.transpose(Xc[:, keep, :], (1, 0, 2)).reshape(len(cids), -1).astype(np.float32); cohort = set(cids)
    rows = ctx["rows"]                                  # the frozen-set rows assembled above (verbatim assembly)
    QIDS_A = None
    tr_keys = [(t, u) for t in TYPES for u in sorted(rows[t]) if u in s.index and u not in cohort]
    bench = {t: [u for u in sorted(rows[t]) if u in cohort and u in s.index] for t in ("search", "comment")}
    assert not any(u in cohort for _, u in tr_keys)
    Xtr = np.stack([rows[t][u] for t, u in tr_keys]).astype(np.float32); ytr = s.loc[[u for _, u in tr_keys], DOMC].to_numpy(float)
    Xb = {t: np.stack([rows[t][u] for u in v]).astype(np.float32) for t, v in bench.items()}
    Xall = np.concatenate([Xtr, Xc] + [Xb[t] for t in bench]); K = ra.gram(Xall); del Xall
    ntr, nc = len(Xtr), len(Xc); del Xtr
    idx_tr = np.arange(ntr); idx_c = np.arange(ntr, ntr + nc); off = ntr + nc; idx_b = {}
    for t in bench: idx_b[t] = np.arange(off, off + len(bench[t])); off += len(bench[t])
    Ztr, Zall = ra.pca_scores(K, idx_tr, np.concatenate([idx_c] + [idx_b[t] for t in bench]))
    P = Ridge(alpha=ra.ALPHA).fit(Ztr, ytr).predict(Zall); Pc = P[:nc]; Pb = {}; o = nc
    for t in bench: Pb[t] = P[o:o + len(bench[t])]; o += len(bench[t])
    posc = {u: i for i, u in enumerate(cids)}
    y = s.loc[list(cids), DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[list(cids)])
    rep = {"primary_mean_r_adj": [r4(ra.partial_r(y, Pc, Z).mean()), STORED["chatgpt_primary"]], "n": [len(cids), 192]}
    for t in bench:
        common = [u for u in bench[t] if u in posc]; yy = s.loc[common, DOMC].to_numpy(float); ZZ = ra.demo_matrix(s.loc[common])
        n0, cs, bs = STORED["chatgpt_bench"][t]
        rep[f"bench_{t}"] = {"n": [len(common), n0], "chatgpt": [r4(ra.partial_r(yy, Pc[[posc[u] for u in common]], ZZ).mean()), cs],
                             t: [r4(ra.partial_r(yy, Pb[t][[bench[t].index(u) for u in common]], ZZ).mean()), bs]}
    diffs = [abs(rep["primary_mean_r_adj"][0] - rep["primary_mean_r_adj"][1])] + [abs(rep[f"bench_{t}"][k][0] - rep[f"bench_{t}"][k][1]) for t in bench for k in ("chatgpt", t)]
    rep["max_abs_diff"] = r4(max(diffs)); rep["all_within_1e-4"] = bool(max(diffs) <= 1e-4)
    return {"Pc": Pc, "Pb": Pb, "posc": posc, "bench": bench, "cids": list(cids), "rep": rep}

# ================================================================ Amendment 32
def part32(ctx):
    s = ctx["s"]; cg = ctx["chatgpt"]; t0 = time.time()
    res = {"amendment": 32, "status": "descriptive", "real_data": not LOCAL, "reproduction_check": cg["rep"], "deviations": [
        f"{TODAY}: the characters of the ten rendered ChatGPT prompts are not stored (the prompt text existed only in tmpfs and was deleted after embedding, by design). "
        "The split uses the stored length of the same rendered profile in tokens: in_tok of the Amendment 15 request (results_amend15/placement_chatgpt.parquet), "
        "i.e. the system message (fixed framing plus the ten prompts) plus a user question that is identical for everyone. Medians per half are given in tokens. Fixed before any result of this part was computed."]}
    if not LOCAL and not cg["rep"]["all_within_1e-4"]: res["stopped"] = "reproduction check failed"; return res
    pull(f"{B}/results_amend15/placement_chatgpt.parquet", W / "placement_chatgpt.parquet")
    pl = pd.read_parquet(W / "placement_chatgpt.parquet"); pl.index = pl.index.astype(str)
    ids = cg["cids"]; L = pd.to_numeric(pl["in_tok"], errors="coerce").reindex(ids).to_numpy(float)
    ok = np.isfinite(L); res["n"] = len(ids); res["n_with_length"] = int(ok.sum())
    ids2 = [u for u, k in zip(ids, ok) if k]; L = L[ok]; P = cg["Pc"][[cg["posc"][u] for u in ids2]]
    y = s.loc[ids2, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[ids2])
    def halves(y, P, Z, L):
        m = np.median(L); sh, lo = L <= m, L > m
        return ra.partial_r(y[sh], P[sh], Z[sh]).mean(), ra.partial_r(y[lo], P[lo], Z[lo]).mean(), sh.sum(), lo.sum(), np.median(L[sh]), np.median(L[lo])
    a, b, na, nb, ma, mb = halves(y, P, Z, L); D = np.array([halves(y[r], P[r], Z[r], L[r])[:2] for r in ra.boot_idx(len(L))])
    res["split"] = {"measure": "prompt tokens of the rendered profile request (in_tok)", "n_shorter": int(na), "n_longer": int(nb),
                    "median_tokens_shorter": float(ma), "median_tokens_longer": float(mb),
                    "shorter": ci(a, D[:, 0]), "longer": ci(b, D[:, 1]), "longer_minus_shorter": ci(b - a, D[:, 1] - D[:, 0])}
    res["reading"] = ("the result does not rest on the long prompts alone" if excl0(res["split"]["shorter"]) and res["split"]["shorter"][1] > 0
                      else "the result is not shown for short prompts")
    res["seconds"] = round(time.time() - t0); return res

# ================================================================ Amendment 33
def part33(ctx):
    s = ctx["s"]; t0 = time.time()
    res = {"amendment": 33, "status": "descriptive", "real_data": not LOCAL}
    w1 = survey(W / "big5_survey.parquet"); items = [f"b5_q{j}" for j in range(1, 121)]
    res["stored_survey_file"] = {"rows": len(w1), "fields_present": {k: k in w1.columns for k in ("started_at", "completed_at", "status", "b5_attention_check")}}
    res["exclusion_counts"] = {"available": False, "reason": "the stored survey file (big5_survey.parquet) holds only the responses kept by cleaning (handle_big5_survey, clean=True); the removed responses are not stored, so the counts per exclusion rule cannot be derived",
                               "check_in_stored_file": {"incomplete": int(w1[items].isna().any(axis=1).sum()),
                                                        "instructed_item_not_passed": int((w1["b5_attention_check"] != "Unzutreffend").sum()) if "b5_attention_check" in w1 else None,
                                                        "same_answer_to_all_120": int((w1[items].nunique(axis=1) == 1).sum())}}
    pr = pd.read_csv(W / "pred_seed42.csv", dtype={"user_id": str}).set_index("user_id")
    users = [u for u in pr.index if u in s.index and u in w1.index]; res["n_2959"] = len(users)
    y = pr.loc[users, [f"y_{d}" for d in "NEOAC"]].to_numpy(float); P = pr.loc[users, [f"pred_{d}" for d in "NEOAC"]].to_numpy(float); Z = ra.demo_matrix(s.loc[users])
    def acc(m):
        bi = ra.boot_idx(int(m.sum())); return {"n": int(m.sum()), "mean_partial_r": ci(ra.partial_r(y[m], P[m], Z[m]).mean(), boot_partial(y[m], P[m], Z[m], bi).mean(1))}
    allm = np.ones(len(users), bool); res["full_model_all"] = acc(allm)
    res["reproduction_full_model_all"] = {"recomputed": res["full_model_all"]["mean_partial_r"][0], "stored": STORED["fullmodel_beyond_age_gender"],
                                          "within_1e-4": bool(abs(res["full_model_all"]["mean_partial_r"][0] - STORED["fullmodel_beyond_age_gender"]) <= 1e-4)}
    if {"started_at", "completed_at"} <= set(w1.columns):
        st = pd.to_datetime(w1.loc[users, "started_at"], errors="coerce", utc=True); en = pd.to_datetime(w1.loc[users, "completed_at"], errors="coerce", utc=True)
        dur = (en - st).dt.total_seconds().to_numpy(float); okd = np.isfinite(dur)
        res["completion_time_seconds"] = {"n_with_times": int(okd.sum()), "n_nonpositive": int((dur[okd] <= 0).sum()),
                                          "q25_median_q75": [r4(x) for x in np.percentile(dur[okd], [25, 50, 75])], "q10": r4(np.percentile(dur[okd], 10))}
        p10 = np.percentile(dur[okd], 10)
        res["without_fastest_10pct"] = acc(okd & (dur >= p10)) | {"rule": "kept: completion time >= 10th percentile of the 2,959 (people without times dropped)"}
        res["without_below_2s_per_item"] = acc(okd & (dur >= 240)) | {"rule": "kept: completion time >= 240 s"}
    else: res["completion_time_seconds"] = "not available (no start and end times in the stored survey file)"
    raw = w1.loc[users, items].to_numpy(float); raw = np.where(np.array(MINUS)[None, :], 6 - raw, raw)
    def longest(r):
        best = cur = 1
        for j in range(1, len(r)):
            cur = cur + 1 if r[j] == r[j - 1] else 1; best = max(best, cur)
        return best
    ls = np.array([longest(r) for r in raw])
    res["long_string"] = {"share_ge_20_consecutive_same_answer": r4((ls >= 20).mean()), "n_ge_20": int((ls >= 20).sum()), "n": len(ls), "median_longest_run": r4(np.median(ls)),
                          "item_order": "b5_q1..b5_q120 un-reversed to the answer given (minus-keyed: 6 - x); b5_q order = order of the questionnaire's item groups in the survey definition (handle_big5_survey); whether the app randomised the display order is not recorded in the stored files"}
    res["reading"] = "descriptive"; res["seconds"] = round(time.time() - t0); return res

# ================================================================ main
def main():
    t0 = time.time(); parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["25", "26", "27", "28", "29", "31", "32", "33"]
    chk = {"local_synthetic": LOCAL, "nproc": NPROC}; need_direct = "26" in parts
    s_all, s, bal, data, rows = assemble(chk, need_direct); predictions(data, need_direct, chk, t0); chk["assembly_prediction_seconds"] = round(time.time() - t0)
    ctx = {"s_all": s_all, "s": s, "bal": bal, "data": data, "rows": rows}
    if (W / "tier_a.json").exists(): ctx["tier_a"] = json.loads((W / "tier_a.json").read_text())
    if "31" in parts or "32" in parts: ctx["chatgpt"] = chatgpt_model(ctx)
    summary = {}
    for k in parts:
        try: res = globals()[f"part{k}"](ctx)
        except Exception as e:
            res = {"amendment": int(k), "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
        res.setdefault("checks", {}).update({"common": chk, "real_data": not LOCAL})
        write(k, res); summary[k] = res.get("seconds", res.get("error")); print("part", k, "done", summary[k], flush=True)
    print(json.dumps({"summary": summary, "checks": chk, "seconds": round(time.time() - t0)}, default=str))

if __name__ == "__main__":
    main()

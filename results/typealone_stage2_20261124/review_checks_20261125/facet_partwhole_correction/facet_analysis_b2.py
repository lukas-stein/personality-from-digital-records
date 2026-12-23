"""Facet part-whole correction: the control is the mean of the other five facets of the domain."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import reanalysis as ra

FEAT, TGT, OUT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
OUT.mkdir(parents=True, exist_ok=True)
TYPES = ["search", "comment", "like", "purchase", "watch"]; SEEDS = list(range(20))
s = pd.read_parquet(TGT); s.index = s.index.astype(str)
COLS = ra.TARGETS if MODE == "domains" else ra.FACETS
OTH = {c: [f for f in ra.FACETS if f.split("_")[1] == c.split("_")[1] and f != c] for c in ra.FACETS}
DOM = {c: f"b5_{c.split('_')[1]}_avg" for c in ra.FACETS}
st = pd.read_csv(sys.argv[5], sep="\t", names=["type", "user_id", "stack"], dtype=str)
STACK = {(r.type, r.user_id): r.stack for r in st.itertuples()}

preds, info = {}, {}
for t in TYPES:
    z = np.load(FEAT / f"typealone10__ablation_only_{t}__ipip120.npz", allow_pickle=True)
    u = np.asarray(z["user_ids"]).astype(str); keep = np.array([x in s.index for x in u])
    u = u[keep]; X = z["X"][keep]
    y = s.loc[u, COLS].to_numpy(float)
    y_dom = np.asarray(z["y"], float)[keep]
    info[t] = {"n": int(len(u)), "n_feature_rows": int(len(keep)), "nan_targets": int(np.isnan(y).sum()),
               "domain_vs_npz_max_diff": float(np.abs(s.loc[u, ra.TARGETS].to_numpy(float) - y_dom).max())}
    K = ra.gram(X); del X
    P = {sd: ra.oof(K, y, sd) for sd in SEEDS + [ra.BSEED]}
    preds[t] = (u, y, P); print(t, info[t], flush=True)

def zmats(uu):
    Z = ra.demo_matrix(s.loc[uu])
    if MODE == "domains":
        return {"A": [Z] * len(COLS)}
    if MODE == "facetsB2":
        return {"B": [np.column_stack([Z, s.loc[uu, DOM[c]].to_numpy(float)]) for c in COLS],
                "B2": [np.column_stack([Z, s.loc[uu, OTH[c]].to_numpy(float).mean(1)]) for c in COLS]}
    return {"A": [Z] * len(COLS), "B": [np.column_stack([Z, s.loc[uu, DOM[c]].to_numpy(float)]) for c in COLS]}

def pr_cols(Y, P, Zs):                     # partial r per column, each column with its own Z
    out = np.empty(Y.shape[1])
    for j, Z in enumerate(Zs): out[j] = ra.partial_r(Y[:, [j]], P[:, [j]], Z)[0]
    return out

def pr_cols_fast(Y, P, Zs):                # columns sharing the same Z object are done together
    out = np.empty(Y.shape[1]); groups = {}
    for j, Z in enumerate(Zs): groups.setdefault(id(Z), (Z, []))[1].append(j)
    for Z, js in groups.values(): out[js] = ra.partial_r(Y[:, js], P[:, js], Z)
    return out

def run_set(name, members):
    if any(len(m) < 30 for m in members.values()): print("skip", name, flush=True); return None
    union = sorted(set().union(*members.values())); rng = np.random.default_rng(ra.BSEED)
    draws_u = rng.integers(0, len(union), size=(ra.NBOOT, len(union)))
    res = {}
    for t in TYPES:
        u, y, P = preds[t]; pos = {x: i for i, x in enumerate(u)}
        ii = np.array([pos[x] for x in union if x in members[t]])
        yt, Pt = y[ii], {sd: P[sd][ii] for sd in P}; uu = u[ii]; ZZ = zmats(uu)
        # per-domain shared Z objects for speed in F-B
        if "B" in ZZ:
            Zd = {}
            ZZ["B"] = [Zd.setdefault(DOM[c], ZZ["B"][j]) for j, c in enumerate(COLS)]
        mem = np.array([x in members[t] for x in union]); loc = np.cumsum(mem) - 1
        for kind, Zs in ZZ.items():
            pt = np.array([pr_cols_fast(yt, Pt[sd], Zs) for sd in SEEDS]).mean(0)
            e42 = pr_cols_fast(yt, Pt[ra.BSEED], Zs)
            dr = np.empty((ra.NBOOT, len(COLS)))
            for b, row in enumerate(draws_u):
                sel = loc[row[mem[row]]]
                sub = {}; Zb = [sub.setdefault(id(Z), Z[sel]) for Z in Zs]     # keep shared Z shared
                dr[b] = pr_cols_fast(yt[sel], Pt[ra.BSEED][sel], Zb)
            res.setdefault(kind, {})[t] = (pt, e42, dr)
            if kind == "A" and MODE == "domains":   # raw r too, for the validity check
                ptr = np.array([ra.r_cols(yt, Pt[sd]) for sd in SEEDS]).mean(0); e42r = ra.r_cols(yt, Pt[ra.BSEED])
                drr = np.array([ra.r_cols(yt[loc[row[mem[row]]]], Pt[ra.BSEED][loc[row[mem[row]]]]) for row in draws_u])
                res.setdefault("raw", {})[t] = (ptr, e42r, drr)
        print(name, t, "done", flush=True)
    out = {"n_per_type": {t: len(m) for t, m in members.items()}, "targets": COLS}
    for kind, d in res.items():
        pt = np.stack([d[t][0] for t in TYPES]); e42 = np.stack([d[t][1] for t in TYPES])
        dr = np.stack([d[t][2] for t in TYPES], 1)
        dev = dr - e42; sd = dev.std(0, ddof=1); q = float(np.percentile(np.abs(dev / sd).max((1, 2)), 95))
        lo, hi = pt - q * sd, pt + q * sd
        out[kind] = {"types": TYPES, "r": pt.round(4).tolist(), "sim_lo": lo.round(4).tolist(), "sim_hi": hi.round(4).tolist(),
                     "q_sim": round(q, 3), "cell_counts": ((lo > 0) | (hi < 0)).tolist(),
                     "counting_per_type": {t: int(((lo[i] > 0) | (hi[i] < 0)).sum()) for i, t in enumerate(TYPES)}}
    return out

results = {"mode": MODE, "per_type": info}
allm = {t: set(preds[t][0]) for t in TYPES}
results["cohorts"] = run_set("cohorts", allm)
if MODE in ("facets", "facetsB2"):
    gem = {t: {x for x in preds[t][0] if STACK.get((t, x), "gem") == "gem"} for t in TYPES}
    results["gemonly"] = run_set("gemonly", gem)
(OUT / f"facets_{MODE}.json").write_text(json.dumps(results, indent=1))
print("all done", flush=True)

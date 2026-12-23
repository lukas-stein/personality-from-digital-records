"""Type-alone analysis per block."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
import reanalysis as ra

FEAT, SURVEY, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
MAXN = (int(sys.argv[4]) or None) if len(sys.argv) > 4 else None
TYPES = ["search", "comment", "like", "purchase", "watch"]; SEEDS = list(range(20)); MIN_OVERLAP = 150
s = pd.read_parquet(SURVEY); s.index = s.index.astype(str)

preds, info = {}, {}
for t in TYPES:
    p = FEAT / f"typealone10__ablation_only_{t}__ipip120.npz"
    if not p.exists():
        continue
    z = np.load(p, allow_pickle=True)
    u = np.asarray(z["user_ids"]).astype(str); keep = np.array([x in s.index for x in u])
    if MAXN:
        keep &= np.cumsum(keep) <= MAXN
    u = u[keep]; X = z["X"][keep]; y = np.asarray(z["y"], float)[keep]
    ys = s.loc[u, [c for c in ra.TARGETS]].to_numpy(float)
    info[t] = {"n": int(len(u)), "y_vs_survey_max_diff": float(np.abs(ys - y).max())}
    K = ra.gram(X); del X
    P = {sd: ra.oof(K, y, sd) for sd in SEEDS + [ra.BSEED]}
    preds[t] = (u, y, P)
    print(t, info[t], flush=True)

arrays, sets = {}, {}
def add(name, t, y, P, Z, idx):
    arrays[f"{name}|{t}|raw_seeds"] = np.array([ra.r_cols(y, P[sd]) for sd in SEEDS])
    arrays[f"{name}|{t}|adj_seeds"] = np.array([ra.partial_r(y, P[sd], Z) for sd in SEEDS])
    arrays[f"{name}|{t}|raw_42"] = ra.r_cols(y, P[ra.BSEED]); arrays[f"{name}|{t}|adj_42"] = ra.partial_r(y, P[ra.BSEED], Z)
    arrays[f"{name}|{t}|raw_draws"] = ra.boot_r(y, P[ra.BSEED], idx).astype(np.float32)
    arrays[f"{name}|{t}|adj_draws"] = ra.boot_partial(y, P[ra.BSEED], Z, idx).astype(np.float32)

have = [t for t in TYPES if t in preds]
BAL = set(Path(sys.argv[5]).read_text().split()) if len(sys.argv) > 5 else set()

STACK = {}
if len(sys.argv) > 6:
    st = pd.read_csv(sys.argv[6], sep="\t", names=["type", "user_id", "stack"], dtype=str)
    STACK = {(r.type, r.user_id): r.stack for r in st.itertuples()}

def add_joint(name, members, stack_cov=False):
    """Each type on its own people (members[t]); ONE bootstrap drawn over the union of
    people, so draws are joint across types (people overlap)."""
    if any(len(m) < 30 for m in members.values()):
        print(f"skip {name}: a type has < 30 people", {t: len(m) for t, m in members.items()}, flush=True); return
    union = sorted(set().union(*members.values())); rng = np.random.default_rng(ra.BSEED)
    draws_u = rng.integers(0, len(union), size=(ra.NBOOT, len(union)))
    for t in have:
        u, y, P = preds[t]; pos = {x: i for i, x in enumerate(u)}
        ii = np.array([pos[x] for x in union if x in members[t]])
        yt, Pt = y[ii], {sd: P[sd][ii] for sd in P}; Z = ra.demo_matrix(s.loc[u[ii]])
        if stack_cov:
            ind = np.array([1.0 if STACK.get((t, x)) == "vll" else 0.0 for x in u[ii]])
            if ind.std() > 0: Z = np.column_stack([Z, ind])
        mem = np.array([x in members[t] for x in union]); loc = np.cumsum(mem) - 1
        raw_d = np.empty((ra.NBOOT, 5)); adj_d = np.empty((ra.NBOOT, 5))
        for b, row in enumerate(draws_u):
            sel = loc[row[mem[row]]]
            raw_d[b] = ra.r_cols(yt[sel], Pt[ra.BSEED][sel])
            adj_d[b] = ra.partial_r(yt[sel], Pt[ra.BSEED][sel], Z[sel])
        arrays[f"{name}|{t}|raw_seeds"] = np.array([ra.r_cols(yt, Pt[sd]) for sd in SEEDS])
        arrays[f"{name}|{t}|adj_seeds"] = np.array([ra.partial_r(yt, Pt[sd], Z) for sd in SEEDS])
        arrays[f"{name}|{t}|raw_42"] = ra.r_cols(yt, Pt[ra.BSEED]); arrays[f"{name}|{t}|adj_42"] = ra.partial_r(yt, Pt[ra.BSEED], Z)
        arrays[f"{name}|{t}|raw_draws"] = raw_d.astype(np.float32); arrays[f"{name}|{t}|adj_draws"] = adj_d.astype(np.float32)
    sets[name] = {"n": int(min(len(m) for m in members.values())), "n_per_type": {t: len(m) for t, m in members.items()},
                  "n_union": len(union), "types": have, "note": "different people per type; joint bootstrap over the union"}

# 1) all people, each type on its own cohort; 2) people outside the 313 only
add_joint("cohorts|" + "+".join(have), {t: set(preds[t][0]) for t in have})
if BAL:
    add_joint("non313|" + "+".join(have), {t: set(preds[t][0]) - BAL for t in have})

if STACK:   # Amendment 3, reporting only
    gem = {t: {x for x in preds[t][0] if STACK.get((t, x), "gem") == "gem"} for t in have}
    add_joint("gemonly|" + "+".join(have), gem)
    if BAL: add_joint("gemonly_non313|" + "+".join(have), {t: gem[t] - BAL for t in have})
    add_joint("stackcov|" + "+".join(have), {t: set(preds[t][0]) for t in have}, stack_cov=True)

def tier(nm):
    out = {}
    for kind in ("adj", "raw"):
        pt = np.stack([arrays[f"{nm}|{t}|{kind}_seeds"].mean(0) for t in have])
        e42 = np.stack([arrays[f"{nm}|{t}|{kind}_42"] for t in have])
        dr = np.stack([arrays[f"{nm}|{t}|{kind}_draws"] for t in have], 1).astype(float)
        dev = dr - e42; sd = dev.std(0, ddof=1); q = float(np.percentile(np.abs(dev / sd).max((1, 2)), 95))
        out[kind] = {"types": have, "r": pt.round(4).tolist(), "sim_lo": (pt - q * sd).round(4).tolist(),
                     "sim_hi": (pt + q * sd).round(4).tolist(), "q_sim": round(q, 3),
                     "cell_counts": (((pt - q * sd) > 0) | ((pt + q * sd) < 0)).tolist()}
    return out
if STACK:
    (OUT / "tier_a_gemonly.json").write_text(json.dumps(tier("gemonly|" + "+".join(have)), indent=1))
    (OUT / "tier_a_stackcov.json").write_text(json.dumps(tier("stackcov|" + "+".join(have)), indent=1))

# Tier A: per-type r (adjusted primary, raw secondary) with a simultaneous 95% band over the 25 cells
tier_a = {}
for kind in ("adj", "raw"):
    nm = "cohorts|" + "+".join(have)
    pt = np.stack([arrays[f"{nm}|{t}|{kind}_seeds"].mean(0) for t in have])
    e42 = np.stack([arrays[f"{nm}|{t}|{kind}_42"] for t in have])
    dr = np.stack([arrays[f"{nm}|{t}|{kind}_draws"] for t in have], 1).astype(float)
    dev = dr - e42; sd = dev.std(0, ddof=1); q = float(np.percentile(np.abs(dev / sd).max((1, 2)), 95))
    tier_a[kind] = {"types": have, "r": pt.round(4).tolist(), "sim_lo": (pt - q * sd).round(4).tolist(),
                    "sim_hi": (pt + q * sd).round(4).tolist(), "q_sim": round(q, 3),
                    "cell_counts": (((pt - q * sd) > 0) | ((pt + q * sd) < 0)).tolist()}
(OUT / "tier_a.json").write_text(json.dumps(tier_a, indent=1))
# 2) overlap sets: people with all listed types, paired bootstrap
combos = [tuple(have)] + [c for c in itertools.combinations(have, 2)]
for c in combos:
    common = sorted(set.intersection(*(set(preds[t][0]) for t in c)))
    if len(common) < MIN_OVERLAP and len(c) == 2:
        continue
    if len(common) < 30:
        continue
    name = "overlap|" + "+".join(c); idx = ra.boot_idx(len(common)); Z = ra.demo_matrix(s.loc[common])
    for t in c:
        u, y, P = preds[t]; pos = {x: i for i, x in enumerate(u)}; ii = np.array([pos[x] for x in common])
        add(name, t, y[ii], {sd: P[sd][ii] for sd in P}, Z, idx)
    sets[name] = {"n": len(common), "types": list(c)}
np.savez_compressed(OUT / "overlap_draws.npz", **arrays)
(OUT / "overlap_draws_meta.json").write_text(json.dumps({"seeds": SEEDS, "nboot": ra.NBOOT, "bseed": ra.BSEED,
                                                         "sets": sets, "per_type": info, "max_n": MAXN}, indent=1))
print("all done", {k: v["n"] for k, v in sets.items()})

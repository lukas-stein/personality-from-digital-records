"""Amendment 16: cross-type agreement by content overlap, in the 313."""
import json, time, hashlib, subprocess, sys, os, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A16_CODE", "/mnt/secure/code"))
import reanalysis as ra

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A16_W", "/mnt/secure/a16")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A16_LOCAL") == "1"
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
OVERLAP_SHA = "00d6c4f6a9af553df6a36b6faabb3b419cc68a16eb667ac58821fee662fd4456"   # results/final/overlap_draws.npz (= repo copy)
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst, want_sha=None):
    if LOCAL: assert Path(dst).exists(), f"local test: {dst} missing"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and (want_sha or g("cat", obj + ".sha256")[1].strip()) == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
t0 = time.time(); chk = {"local_synthetic_test": LOCAL}
pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
if not LOCAL:
    assert chk["freeze_sha16"] == "6adc19808bb2147b"
    g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
pull(f"{B}/results/final/overlap_draws.npz", W / "overlap_draws.npz", OVERLAP_SHA)
for t in TYPES: pull(f"{B}/results_amend7/p1/emb_{t}.npz", W / f"p1_{t}.npz")

# ---- Amendment 9 assembly, verbatim ----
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
assert all(all(u in rows[t] for u in bal) for t in TYPES)
yb = s.loc[bal, DOMC].to_numpy(float); Zb = ra.demo_matrix(s.loc[bal]); n = len(bal)
if not LOCAL: assert n == 313, n
ov = np.load(W / "overlap_draws.npz", allow_pickle=True)
Pr, rep = {}, {}
for t in TYPES:
    users = sorted(u for u in rows[t] if u in s.index)
    X = np.stack([rows[t][u] for u in users]).astype(np.float32); K = ra.gram(X); del X
    y = s.loc[users, DOMC].to_numpy(float); pos = {u: i for i, u in enumerate(users)}; ii = np.array([pos[u] for u in bal])
    Ps = [ra.oof(K, y, sd)[ii] for sd in SEEDS]
    Pr[t] = np.mean(Ps, 0); rep[t] = np.array([ra.partial_r(yb, P, Zb) for P in Ps]); chk[f"{t}_cohort_n"] = len(users)
    print("predicted", t, len(users), round(time.time() - t0), flush=True)
del rows
chk["reproduction_max_abs_diff_per_seed_vs_stored_overlap"] = {
    t: float(np.abs(rep[t] - ov[f"overlap|search+comment+like+purchase+watch|{t}|adj_seeds"]).max()) for t in TYPES}
chk["reproduction_ok_lt_001"] = bool(max(chk["reproduction_max_abs_diff_per_seed_vs_stored_overlap"].values()) < .001)

# ---- overlap: cosine of the two Part 1 embeddings, standardised within pair across the 313 ----
emb = {}
for t in TYPES:
    z = np.load(W / f"p1_{t}.npz", allow_pickle=True); m = dict(zip(np.asarray(z["ids"]).astype(str), z["E"]))
    miss = [u for u in bal if u not in m]; chk[f"{t}_p1_missing_313"] = len(miss); assert not miss
    Eb = np.stack([m[u] for u in bal]).astype(np.float64); emb[t] = Eb / np.linalg.norm(Eb, axis=1, keepdims=True)
PAIRS = list(itertools.combinations(range(5), 2)); PN = [f"{TYPES[a]}-{TYPES[b]}" for a, b in PAIRS]
COS = np.stack([(emb[TYPES[a]] * emb[TYPES[b]]).sum(1) for a, b in PAIRS])        # 10 x n
def zs(v): return (v - v.mean()) / v.std()
OVZ = np.stack([zs(c) for c in COS])
chk["cosine_mean_per_pair"] = {p: round(float(c.mean()), 4) for p, c in zip(PN, COS)}
chk["cosine_sd_per_pair"] = {p: round(float(c.std()), 4) for p, c in zip(PN, COS)}

def resid(Z, V):
    Z1 = np.column_stack([np.ones(len(Z)), Z]); return V - Z1 @ np.linalg.lstsq(Z1, V, rcond=None)[0]
def corr_cols(A, Bm):
    A = A - A.mean(0); Bm = Bm - Bm.mean(0); return (A * Bm).sum(0) / np.sqrt((A * A).sum(0) * (Bm * Bm).sum(0))
def thirds(o):
    q1, q2 = np.quantile(o, [1 / 3, 2 / 3]); return [o <= q1, (o > q1) & (o <= q2), o > q2]
def stats(idx):
    """same-trait agreement per pair x third x trait (10 x 3 x 5), beyond-self-report in lowest third (10 x 5),
    third sizes (10 x 3), pooled slope of agreement term on standardised overlap."""
    y, Z = yb[idx], Zb[idx]; P = {t: Pr[t][idx] for t in TYPES}
    same = np.empty((10, 3, 5)); beyond = np.empty((10, 5)); sizes = np.empty((10, 3), int)
    for k, (a, b) in enumerate(PAIRS):
        ms = thirds(COS[k][idx])
        for h, m in enumerate(ms):
            sizes[k, h] = m.sum()
            same[k, h] = corr_cols(resid(Z[m], P[TYPES[a]][m]), resid(Z[m], P[TYPES[b]][m]))
        m = ms[0]
        beyond[k] = [corr_cols(resid(np.column_stack([Z[m], y[m, d]]), P[TYPES[a]][m][:, [d]]),
                               resid(np.column_stack([Z[m], y[m, d]]), P[TYPES[b]][m][:, [d]]))[0] for d in range(5)]
    R = {t: resid(Z, P[t]) for t in TYPES}; R = {t: (v - v.mean(0)) / v.std(0) for t, v in R.items()}
    xs, ys = [], []
    for k, (a, b) in enumerate(PAIRS):
        o = zs(COS[k][idx]); prod = R[TYPES[a]] * R[TYPES[b]]                    # n x 5
        xs.append(np.repeat(o[:, None], 5, 1).ravel()); ys.append(prod.ravel())
    x, yy = np.concatenate(xs), np.concatenate(ys); xc = x - x.mean()
    slope = float((xc * (yy - yy.mean())).sum() / (xc * xc).sum())
    return same, beyond, sizes, slope

full = np.arange(n); same, beyond, sizes, slope = stats(full)
bi = ra.boot_idx(n); BS = []
for j, r in enumerate(bi):
    BS.append(stats(r))
    if j % 500 == 0: print("boot", j, round(time.time() - t0), flush=True)
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
res = {"amendment": 16, "n": n, "pairs": PN, "traits": list("NEOAC"),
       "interval_convention": "percentiles of 2,000 person-level bootstrap draws (seed 42), thirds re-formed within each draw"}
TH = ["lowest", "middle", "highest"]
res["primary_lowest_third_same_trait_agreement"] = ci(same[:, 0].mean(), [b[0][:, 0].mean() for b in BS])
res["middle_third"] = ci(same[:, 1].mean(), [b[0][:, 1].mean() for b in BS])
res["highest_third"] = ci(same[:, 2].mean(), [b[0][:, 2].mean() for b in BS])
res["lowest_third_beyond_selfreport"] = ci(beyond.mean(), [b[1].mean() for b in BS])
res["secondary_slope_agreement_term_on_std_overlap"] = ci(slope, [b[3] for b in BS])
res["per_pair_by_third"] = {p: {TH[h]: ci(same[k, h].mean(), [b[0][k, h].mean() for b in BS]) for h in range(3)} for k, p in enumerate(PN)}
res["per_trait_lowest_third"] = {d: ci(same[:, 0, j].mean(), [b[0][:, 0, j].mean() for b in BS]) for j, d in enumerate("NEOAC")}
res["third_sizes_per_pair"] = {p: sizes[k].tolist() for k, p in enumerate(PN)}
# context: the Amendment 9 primary on all 313 with these predictions (stored value .1399)
R_all = {t: resid(Zb, Pr[t]) for t in TYPES}
res["context_amendment9_primary_all_313"] = round(float(np.mean([corr_cols(R_all[TYPES[a]], R_all[TYPES[b]]).mean() for a, b in PAIRS])), 4)
lo, hi = res["primary_lowest_third_same_trait_agreement"][1:3]
excl = lo > 0 or hi < 0
res["lowest_third_interval_excludes_zero"] = bool(excl)
res["reading"] = ("agreement held among people whose records of the two types overlapped least in content" if excl
                  else "no evidence of agreement where content overlapped least")
if excl and hi < 0: res["reading_note"] = "interval excludes zero below zero (negative agreement); rule sentence selected on 'excludes zero' as written"
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
json.dump(res, open(sys.argv[1], "w"), indent=1)
if not LOCAL: g("cp", sys.argv[1], f"{B}/results/amendment16_20261126/amendment16.json")
print(json.dumps({k: res[k] for k in ("primary_lowest_third_same_trait_agreement", "middle_third", "highest_third",
                                       "lowest_third_beyond_selfreport", "secondary_slope_agreement_term_on_std_overlap", "reading")}))
print(json.dumps(chk))

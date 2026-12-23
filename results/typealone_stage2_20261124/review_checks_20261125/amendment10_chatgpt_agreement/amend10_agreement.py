"""Amendment 10: convergent agreement, built on the unchanged Amendment 6 model."""
import sys, json, time, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra

OUT_NAME = sys.argv[1]; FULLPRED = sys.argv[2]; B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/ct"); W.mkdir(parents=True, exist_ok=True)
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=1800); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
t0 = time.time(); chk = {}
pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
chk["freeze_sha256_prefix"] = sha(W / "freeze.tsv")[:16]; assert chk["freeze_sha256_prefix"] == "6adc19808bb2147b"
g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
bal = set((W / "base313" / "ids_comment.txt").read_text().split())
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str); s = s[s[DOMC].notna().all(axis=1)]

C = np.load(W / "chatgpt_emb.npz", allow_pickle=True)
cq = [str(q) for q in C["qids"]]; QIDS = sorted(cq, key=lambda q: int(q.split("q")[-1]))
Xc = C["E"][[cq.index(q) for q in QIDS]]                                   # [120, n, 768]
cids = np.asarray(C["ids"]).astype(str); keep = np.array([u in s.index for u in cids]); cids = cids[keep]
Xc = np.transpose(Xc[:, keep, :], (1, 0, 2)).reshape(len(cids), -1).astype(np.float32)
cohort = set(cids); chk["chatgpt_n"] = len(cids)

rows = {t: {} for t in TYPES}
for un in (W / "units.txt").read_text().split():
    _, t, src = un.split("__"); p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
    z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]; E = z["E"][[zq.index(q) for q in QIDS]]
    for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
        if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1)
    p.unlink()
for t in TYPES:
    ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
    E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS])
    for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1)
for (t, u) in want: assert u in rows[t]

# training rows: all types, everyone except the ChatGPT cohort; held-out benchmark rows: the cohort's search/comment
tr_keys = [(t, u) for t in TYPES for u in sorted(rows[t]) if u in s.index and u not in cohort]
bench = {t: [u for u in sorted(rows[t]) if u in cohort and u in s.index] for t in TYPES}
assert not any(u in cohort for _, u in tr_keys); chk["cohort_in_training_rows"] = 0
chk["n_train_rows"] = len(tr_keys); chk["n_train_rows_per_type"] = {t: sum(1 for k in tr_keys if k[0] == t) for t in TYPES}
chk["n_train_people"] = len({u for _, u in tr_keys}); chk["bench_n"] = {t: len(v) for t, v in bench.items()}
Xtr = np.stack([rows[t][u] for t, u in tr_keys]).astype(np.float32); ytr = s.loc[[u for _, u in tr_keys], DOMC].to_numpy(float)
Xb = {t: np.stack([rows[t][u] for u in v]).astype(np.float32) for t, v in bench.items()}
del rows
Xall = np.concatenate([Xtr, Xc] + [Xb[t] for t in bench]); K = ra.gram(Xall); del Xall
ntr, nc = len(Xtr), len(Xc); del Xtr
idx_tr = np.arange(ntr); idx_c = np.arange(ntr, ntr + nc)
off = ntr + nc; idx_b = {}
for t in bench: idx_b[t] = np.arange(off, off + len(bench[t])); off += len(bench[t])

from sklearn.linear_model import Ridge
Ztr, Zall = ra.pca_scores(K, idx_tr, np.concatenate([idx_c] + [idx_b[t] for t in bench]))
model = Ridge(alpha=ra.ALPHA).fit(Ztr, ytr); P = model.predict(Zall)
Pc = P[:nc]; Pb = {}; o = nc
for t in bench: Pb[t] = P[o:o + len(bench[t])]; o += len(bench[t])


import itertools
def resid(Z, V):
    Z1 = np.column_stack([np.ones(len(Z)), Z]); return V - Z1 @ np.linalg.lstsq(Z1, V, rcond=None)[0]
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
posc = {u: i for i, u in enumerate(cids)}
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
def agree(users, A, Bm):
    """A, Bm: [n,5] predictions for users. returns dict of statistics with bootstrap + permutation."""
    y = s.loc[users, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[users]); n = len(users)
    def st(idx):
        yy, ZZ, a, b = y[idx], Z[idx], A[idx], Bm[idx]
        Ra, Rb = resid(ZZ, a), resid(ZZ, b)
        same = np.array([corr(Ra[:, d], Rb[:, d]) for d in range(5)])
        het = [corr(Ra[:, d1], Rb[:, d2]) for d1 in range(5) for d2 in range(5) if d1 != d2]
        accA = ra.partial_r(yy, a, ZZ); accB = ra.partial_r(yy, b, ZZ)
        beyond = np.array([corr(resid(np.column_stack([ZZ, yy[:, d]]), a[:, [d]])[:, 0], resid(np.column_stack([ZZ, yy[:, d]]), b[:, [d]])[:, 0]) for d in range(5)])
        return same, float(np.mean(het)), float(np.mean(np.abs(het))), accA, accB, beyond, accA * accB
    full = st(np.arange(n)); bs = [st(r) for r in ra.boot_idx(n)]
    out = {"n": n, "primary_agreement": ci(full[0].mean(), [b[0].mean() for b in bs]),
           "per_trait": {d: ci(full[0][j], [b[0][j] for b in bs]) for j, d in enumerate("NEOAC")},
           "acc_chatgpt": ci(full[3].mean(), [b[3].mean() for b in bs]), "acc_other": ci(full[4].mean(), [b[4].mean() for b in bs]),
           "acc_chatgpt_minus_other": ci(full[3].mean() - full[4].mean(), [b[3].mean() - b[4].mean() for b in bs]),
           "beyond_selfreport": ci(full[5].mean(), [b[5].mean() for b in bs]),
           "expected_if_only_via_selfreport": ci(full[6].mean(), [b[6].mean() for b in bs]),
           "heterotrait_signed": ci(full[1], [b[1] for b in bs]),
           "same_minus_heterotrait": ci(full[0].mean() - full[1], [b[0].mean() - b[1] for b in bs]),
           "heterotrait_abs_descriptive": round(full[2], 4)}
    rng = np.random.default_rng(42); perm = []
    y_ = s.loc[users, DOMC].to_numpy(float); Z_ = ra.demo_matrix(s.loc[users]); Ra = resid(Z_, A)
    for _ in range(1000):
        Rb = resid(Z_, Bm[rng.permutation(n)]); perm.append(np.mean([corr(Ra[:, d], Rb[:, d]) for d in range(5)]))
    out["permutation"] = {"mean": round(float(np.mean(perm)), 4), "p2.5": round(float(np.percentile(perm, 2.5)), 4),
                          "p97.5": round(float(np.percentile(perm, 97.5)), 4), "share_ge_observed": float(np.mean(np.array(perm) >= full[0].mean()))}
    return out
# (ii): mean over the person's available types
other = {}
for t in TYPES:
    for j, u in enumerate(bench[t]): other.setdefault(u, []).append(Pb[t][j])
users = sorted(u for u in other if u in posc)
A = np.stack([Pc[posc[u]] for u in users]); Bm = np.stack([np.mean(other[u], 0) for u in users])
res = {"primary_B_same_model": agree(users, A, Bm)}
u2 = [u for u in users if len(other[u]) >= 2]
res["B_at_least_two_types"] = agree(u2, np.stack([Pc[posc[u]] for u in u2]), np.stack([np.mean(other[u], 0) for u in u2]))
fp = pd.read_csv(FULLPRED, dtype={"user_id": str}).set_index("user_id")
ua = sorted(u for u in cids if u in fp.index)
res["A_full_model_different_model"] = agree(ua, np.stack([Pc[posc[u]] for u in ua]), fp.loc[ua, [f"pred_{d}" for d in "NEOAC"]].to_numpy(float))
res["checks"] = {**chk, "n_types_per_person": {k: sum(1 for u in users if len(other[u]) == k) for k in range(1, 6)}}
res["seconds"] = round(time.time() - t0)
(W / "amendment10.json").write_text(json.dumps(res, indent=1)); g("cp", str(W / "amendment10.json"), f"{B}/results/{OUT_NAME}/amendment10.json")
print(json.dumps({k: (v["primary_agreement"], v["n"]) for k, v in res.items() if isinstance(v, dict) and "primary_agreement" in v}))

"""Amendment 6: transfer to an unseen data type (ChatGPT prompts)."""
import sys, json, time, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra

OUT_NAME = sys.argv[1]; B = "gs://BUCKET_NAME"; W = Path("/mnt/secure/ct"); W.mkdir(parents=True, exist_ok=True)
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
bench = {t: [u for u in sorted(rows[t]) if u in cohort and u in s.index] for t in ("search", "comment")}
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

def stats(uids, Pm, idx):
    y = s.loc[uids, DOMC].to_numpy(float); Z = ra.demo_matrix(s.loc[uids])
    raw = ra.r_cols(y, Pm); adj = ra.partial_r(y, Pm, Z)
    braw = ra.boot_r(y, Pm, idx); badj = ra.boot_partial(y, Pm, Z, idx)
    return raw, adj, braw, badj
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
idx = ra.boot_idx(nc)                                                       # seed 42, 2000 draws over the ChatGPT people
raw, adj, braw, badj = stats(list(cids), Pc, idx)
res = {"n": int(nc), "primary_mean_r_adj": ci(adj.mean(), badj.mean(1)), "mean_r_raw": ci(raw.mean(), braw.mean(1)),
       "per_trait_adj": {d: ci(adj[i], badj[:, i]) for i, d in enumerate("NEOAC")},
       "per_trait_raw": {d: ci(raw[i], braw[:, i]) for i, d in enumerate("NEOAC")}}
res["transfer_shown"] = bool(res["primary_mean_r_adj"][1] > 0 or res["primary_mean_r_adj"][2] < 0)

# benchmarks on the same people (paired draws over the people present in both)
pos = {u: i for i, u in enumerate(cids)}
res["benchmarks"] = {}
for t in bench:
    common = [u for u in bench[t] if u in pos]
    if len(common) < 30: res["benchmarks"][t] = {"n": len(common), "note": "fewer than 30 people"}; continue
    ii = np.array([pos[u] for u in common]); jj = np.array([bench[t].index(u) for u in common])
    bi = ra.boot_idx(len(common)); y_pc = Pc[ii]; y_pb = Pb[t][jj]
    _, a_c, _, b_c = stats(common, y_pc, bi); _, a_b, _, b_b = stats(common, y_pb, bi)
    res["benchmarks"][t] = {"n": len(common), "chatgpt_mean_adj": ci(a_c.mean(), b_c.mean(1)), f"{t}_mean_adj": ci(a_b.mean(), b_b.mean(1)),
                            "diff_chatgpt_minus_" + t: ci(a_c.mean() - a_b.mean(), b_c.mean(1) - b_b.mean(1)), "note": "post hoc, descriptive"}

# pooled model's cross-validated accuracy per training type (5 folds by person, 20 seeds; point = mean over seeds)
people = np.array([u for _, u in tr_keys]); types = np.array([t for t, _ in tr_keys]); up = np.unique(people)
cv = {t: [] for t in TYPES}
for sd in range(20):
    fold = dict(zip(up, np.random.default_rng(sd).permutation(len(up)) % 5)); f = np.array([fold[u] for u in people])
    Pcv = np.zeros_like(ytr)
    for k in range(5):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        Zt, Ze = ra.pca_scores(K, tr, te); Pcv[te] = Ridge(alpha=ra.ALPHA).fit(Zt, ytr[tr]).predict(Ze)
    for t in TYPES:
        m = types == t; uu = people[m]
        cv[t].append(float(ra.partial_r(ytr[m], Pcv[m], ra.demo_matrix(s.loc[uu])).mean()))
res["pooled_cv_mean_r_adj_per_type"] = {t: round(float(np.mean(v)), 4) for t, v in cv.items()}
res["decisive_per_type_mean_r_adj_for_comparison"] = {"search": .164, "comment": .159, "like": .051, "purchase": .115, "watch": .070}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
(W / "chatgpt_transfer.json").write_text(json.dumps(res, indent=1))
g("cp", str(W / "chatgpt_transfer.json"), f"{B}/results/{OUT_NAME}/chatgpt_transfer.json")
print(json.dumps({"n": res["n"], "checks": chk, "pooled_cv": res["pooled_cv_mean_r_adj_per_type"]}))

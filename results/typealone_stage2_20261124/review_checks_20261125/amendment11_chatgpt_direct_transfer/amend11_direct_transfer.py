"""Amendment 11: direct-embedding transfer vs the Amendment 6 LLM reader."""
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
Ztr, Zall = ra.pca_scores(K, idx_tr, idx_c)
P_llm = Ridge(alpha=ra.ALPHA).fit(Ztr, ytr).predict(Zall)
# direct reader
D = {}
for t in TYPES:
    pull(f"{B}/results_amend7/p1/emb_{t}.npz", W / f"d_{t}.npz"); z = np.load(W / f"d_{t}.npz", allow_pickle=True)
    D[t] = dict(zip(np.asarray(z["ids"]).astype(str), z["E"]))
pull(f"{B}/results_amend7/chatgpt/direct_emb.npz", W / "dc.npz"); zc = np.load(W / "dc.npz", allow_pickle=True)
dc = dict(zip(np.asarray(zc["ids"]).astype(str), zc["E"]))
miss = [k for k in tr_keys if k[1] not in D[k[0]]]; chk["direct_missing_train_rows"] = len(miss); assert not miss
assert all(u in dc for u in cids); chk["direct_chatgpt_n"] = len(cids)
XtrD = np.stack([D[t][u] for t, u in tr_keys]).astype(np.float64); XcD = np.stack([dc[u] for u in cids]).astype(np.float64)
XD = np.concatenate([XtrD, XcD]); KD = XD @ XD.T
ZtrD, ZcD = ra.pca_scores(KD, idx_tr, idx_c)
P_dir = Ridge(alpha=ra.ALPHA).fit(ZtrD, ytr).predict(ZcD)
# secondary: grid chosen by 5-fold CV by person inside the training people only
KS = [None, 64, 128, 256]; AS = [0.01, 0.1, 1, 10, 100, 300, 1000]
def fold_preds(Kmat, Y, tr, te):
    Ktt = Kmat[np.ix_(tr, tr)]; rm = Ktt.mean(0); tm = Ktt.mean(); Kc = Ktt - rm[None, :] - rm[:, None] + tm
    Kte = Kmat[np.ix_(te, tr)]; Kte_c = Kte - Kte.mean(1)[:, None] - rm[None, :] + tm
    lam, V = np.linalg.eigh(Kc); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    keep = lam > 1e-8 * lam[0]; lam, V = lam[keep], V[:, keep]
    ym = Y[tr].mean(0); A = Kte_c @ V; Bm = V.T @ (Y[tr] - ym); out = {}
    for k in KS:
        kk = len(lam) if k is None else min(k, len(lam))
        for a in AS: out[(k, a)] = ym + (A[:, :kk] / (lam[:kk] + a)) @ Bm[:kk]
    return out
people = np.array([u for _, u in tr_keys]); up = np.unique(people)
fold = dict(zip(up, np.random.default_rng(0).permutation(len(up)) % 5)); f = np.array([fold[u] for u in people])
inner = {}
for kf in range(5):
    tr, te = np.where(f != kf)[0], np.where(f == kf)[0]
    for c, v in fold_preds(KD, ytr, idx_tr[tr], idx_tr[te]).items(): inner.setdefault(c, np.zeros_like(ytr))[te] = v
best = max(inner, key=lambda c: ra.r_cols(ytr, inner[c]).mean()); chk["secondary_choice"] = [best[0], best[1]]
P_dirT = fold_preds(KD, ytr, idx_tr, idx_c)[best]
# statistics, shared draws
idx = ra.boot_idx(nc); y = s.loc[list(cids), DOMC].to_numpy(float); Zd = ra.demo_matrix(s.loc[list(cids)])
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
def st(P): return ra.r_cols(y, P), ra.partial_r(y, P, Zd), ra.boot_r(y, P, idx), ra.boot_partial(y, P, Zd, idx)
S = {"llm": st(P_llm), "direct": st(P_dir), "direct_tuned": st(P_dirT)}
res = {"n": int(nc), "readers": {}}
for k, (raw, adj, braw, badj) in S.items():
    res["readers"][k] = {"mean_adj": ci(adj.mean(), badj.mean(1)), "mean_raw": ci(raw.mean(), braw.mean(1)),
                         "per_trait_adj": {d: ci(adj[i], badj[:, i]) for i, d in enumerate("NEOAC")},
                         "per_trait_raw": {d: ci(raw[i], braw[:, i]) for i, d in enumerate("NEOAC")}}
for k in ("direct", "direct_tuned"):
    res[f"primary_llm_minus_{k}_adj"] = ci(S["llm"][1].mean() - S[k][1].mean(), S["llm"][3].mean(1) - S[k][3].mean(1))
    res[f"llm_minus_{k}_raw"] = ci(S["llm"][0].mean() - S[k][0].mean(), S["llm"][2].mean(1) - S[k][2].mean(1))
res["check_llm_reproduces_amendment6"] = round(float(S["llm"][1].mean()), 4)
# context: pooled within-type CV per reader (Amendment 6 recipe)
types_arr = np.array([t for t, _ in tr_keys])
def pooled_cv(Kmat):
    cv = {t: [] for t in TYPES}
    for sd in range(20):
        fo = dict(zip(up, np.random.default_rng(sd).permutation(len(up)) % 5)); ff = np.array([fo[u] for u in people]); Pcv = np.zeros_like(ytr)
        for kf in range(5):
            tr, te = np.where(ff != kf)[0], np.where(ff == kf)[0]
            Zt, Ze = ra.pca_scores(Kmat, idx_tr[tr], idx_tr[te]); Pcv[te] = Ridge(alpha=ra.ALPHA).fit(Zt, ytr[tr]).predict(Ze)
        for t in TYPES:
            m = types_arr == t; cv[t].append(float(ra.partial_r(ytr[m], Pcv[m], ra.demo_matrix(s.loc[people[m]])).mean()))
    return {t: round(float(np.mean(v)), 4) for t, v in cv.items()}
res["context_pooled_cv_adj"] = {"llm": pooled_cv(K), "direct": pooled_cv(KD)}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
(W / "amendment11.json").write_text(json.dumps(res, indent=1)); g("cp", str(W / "amendment11.json"), f"{B}/results/{OUT_NAME}/amendment11.json")
print(json.dumps({k: res[k] for k in res if k.startswith("primary") or k.startswith("check_")}), json.dumps({k: v["mean_adj"] for k, v in res["readers"].items()}))

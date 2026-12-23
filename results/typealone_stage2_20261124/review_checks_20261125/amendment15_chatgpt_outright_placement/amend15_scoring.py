"""Amendment 15 scoring: outright placement on the ChatGPT-prompt profiles vs the transferred LLM reader."""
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
# --- Amendment 15: placement reader (nothing fitted) ---
pull(f"{B}/results_amend15/placement_chatgpt.parquet", W / "pl15.parquet"); pl = pd.read_parquet(W / "pl15.parquet"); pl.index = pl.index.astype(str)
chk["placements"] = int(len(pl)); chk["parse_failures"] = int((~pl["ok"].astype(bool)).sum()); chk["retries_used"] = int((pl["tries"] > 1).sum())
okp = pl[pl["ok"].astype(bool)]
sel = np.array([u in okp.index for u in cids]); chk["n_scored"] = int(sel.sum()); chk["dropped_no_valid_placement"] = int((~sel).sum())
c2 = cids[sel]; P_pl = okp.loc[list(c2), ["N", "E", "O", "A", "C"]].to_numpy(float); P_l = P_llm[sel]
idx = ra.boot_idx(len(c2)); y = s.loc[list(c2), DOMC].to_numpy(float); Zd = ra.demo_matrix(s.loc[list(c2)])
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
def st(P): return ra.r_cols(y, P), ra.partial_r(y, P, Zd), ra.boot_r(y, P, idx), ra.boot_partial(y, P, Zd, idx)
S = {"llm": st(P_l), "place": st(P_pl)}
res = {"n": int(len(c2)), "readers": {}}
for k, (raw, adj, braw, badj) in S.items():
    res["readers"][k] = {"mean_adj": ci(adj.mean(), badj.mean(1)), "mean_raw": ci(raw.mean(), braw.mean(1)),
                         "per_trait_adj": {d: ci(adj[i], badj[:, i]) for i, d in enumerate("NEOAC")},
                         "per_trait_raw": {d: ci(raw[i], braw[:, i]) for i, d in enumerate("NEOAC")}}
res["primary_place_adj"] = res["readers"]["place"]["mean_adj"]
res["llm_minus_place_adj"] = ci(S["llm"][1].mean() - S["place"][1].mean(), S["llm"][3].mean(1) - S["place"][3].mean(1))
res["llm_minus_place_raw"] = ci(S["llm"][0].mean() - S["place"][0].mean(), S["llm"][2].mean(1) - S["place"][2].mean(1))
res["agreement_place_vs_llm_per_trait"] = {d: round(float(np.corrcoef(P_pl[:, i], P_l[:, i])[0, 1]), 4) for i, d in enumerate("NEOAC")}
res["distinct_values_per_trait"] = {d: int(len(np.unique(P_pl[:, i]))) for i, d in enumerate("NEOAC")}
res["placement_mean_sd"] = {d: [round(float(P_pl[:, i].mean()), 1), round(float(P_pl[:, i].std()), 1)] for i, d in enumerate("NEOAC")}
res["check_llm_full_192_reproduces_amendment6"] = round(float(ra.partial_r(s.loc[list(cids), DOMC].to_numpy(float), P_llm, ra.demo_matrix(s.loc[list(cids)])).mean()), 4)
res["descriptive_direct_transfer_amendment11"] = {"fixed": 0.1043, "tuned": 0.1268, "source": "amendment11.json readers.direct / direct_tuned mean_adj"}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
(W / "amendment15.json").write_text(json.dumps(res, indent=1)); g("cp", str(W / "amendment15.json"), f"{B}/results_amend15/scoring/amendment15.json")
print(json.dumps({k: v for k, v in res.items() if k != "readers"})); print(json.dumps({k: v["mean_adj"] for k, v in res["readers"].items()}))

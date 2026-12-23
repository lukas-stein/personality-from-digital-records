"""Amendment 17: six-month retest."""
import json, time, hashlib, subprocess, sys, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A17_CODE", "/mnt/secure/code"))
import reanalysis as ra

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A17_W", "/mnt/secure/a17")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A17_LOCAL") == "1"; DOMC = ra.TARGETS; DL = ra.BIG5_DIMS      # N, E, O, A, C
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst):
    if LOCAL: assert Path(dst).exists(), f"local test: {dst} missing"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and g("cat", obj + ".sha256")[1].strip() == sha(dst): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
t0 = time.time(); chk = {"local_synthetic_test": LOCAL}
pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet")
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str)
def survey(p):
    d = pd.read_parquet(p)
    if "user_id" in d.columns: d = d.set_index("user_id")
    d.index = d.index.astype(str); return d
w1, w2 = survey(sys.argv[1]), survey(sys.argv[2])
chk["n_wave1_rows"], chk["n_wave2_rows"] = len(w1), len(w2)
chk["wave1_duplicate_ids"], chk["wave2_duplicate_ids"] = int(w1.index.duplicated().sum()), int(w2.index.duplicated().sum())
w1 = w1[~w1.index.duplicated()]; w2 = w2[~w2.index.duplicated()]
pairs = sorted(set(w1.index[w1[DOMC].notna().all(axis=1)]) & set(w2.index[w2[DOMC].notna().all(axis=1)]))
chk["n_pairs_complete_both_waves"] = len(pairs); chk["n_pairs_matches_SI_S5_472"] = len(pairs) == 472
chk["wave2_rows_without_wave1_record"] = int((~w2.index.isin(w1.index)).sum())
pred = pd.read_csv(sys.argv[3], dtype={"user_id": str}).set_index("user_id")
chk["n_prediction_rows"] = len(pred)
users = [u for u in pairs if u in pred.index and u in s.index]
chk["n_pairs_with_full_model_prediction"] = len(users)
chk["n_pairs_without_prediction"] = len(pairs) - len(users)
Y1 = w1.loc[users, DOMC].to_numpy(float); Y2 = w2.loc[users, DOMC].to_numpy(float)
P = pred.loc[users, [f"pred_{d}" for d in DL]].to_numpy(float)
chk["pred_y_vs_wave1_max_abs_diff"] = float(np.abs(pred.loc[users, [f"y_{d}" for d in DL]].to_numpy(float) - Y1).max())
Zd = ra.demo_matrix(s.loc[users]); assert not np.isnan(Zd).any()
n = len(users); bi = ra.boot_idx(n)
pt = np.array([ra.partial_r(Y2[:, [j]], P[:, [j]], np.column_stack([Zd, Y1[:, j]]))[0] for j in range(5)])
dr = np.column_stack([ra.boot_partial(Y2[:, [j]], P[:, [j]], np.column_stack([Zd, Y1[:, j]]), bi)[:, 0] for j in range(5)])
def ci(p, d): return [round(float(p), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
res = {"amendment": 17, "n": n, "traits": DL,
       "interval_convention": "percentiles of 2,000 person-level bootstrap draws (seed 42) on the seed-42 predictions (no 20-split point stored)",
       "primary_mean_partial_r_pred_w2_beyond_w1_age_gender": ci(pt.mean(), dr.mean(1)),
       "per_trait_partial_r_pred_w2_beyond_w1_age_gender": {d: ci(pt[j], dr[:, j]) for j, d in enumerate(DL)},
       "context_retest_r_w1_w2_in_analysed": {d: round(float(x), 4) for d, x in zip(DL, ra.r_cols(Y1, Y2))}}
lo = res["primary_mean_partial_r_pred_w2_beyond_w1_age_gender"][1]
res["mean_interval_excludes_zero_positive"] = bool(lo > 0)
res["reading"] = ("predictions carried trait variance that a single questionnaire sitting missed" if lo > 0
                  else "no evidence that predictions carried trait variance beyond the first questionnaire sitting")
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
json.dump(res, open(sys.argv[4], "w"), indent=1)
if not LOCAL: g("cp", sys.argv[4], f"{B}/results/amendment17_20261126/amendment17.json")
print(json.dumps(res))

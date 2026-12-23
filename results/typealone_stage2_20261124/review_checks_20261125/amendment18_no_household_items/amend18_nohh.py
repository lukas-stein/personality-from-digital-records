"""Amendment 18: full model in people without household items."""
import sys, json, subprocess, os, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A18_CODE", "/mnt/secure/code"))
import reanalysis as ra
REPO = Path(sys.argv[2]); sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
W = Path(os.getenv("A18_W", "/mnt/secure/a18")); W.mkdir(parents=True, exist_ok=True)
B = "gs://BUCKET_NAME"; LOCAL = os.getenv("A18_LOCAL") == "1"; t0 = time.time()
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
if not LOCAL:
    if not (W / "profiles.parquet").exists():
        subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/inputs/profiles.parquet", str(W / "profiles.parquet")], check=True)
    subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/inputs/analysis_inputs.parquet", str(W / "inputs.parquet")], check=True)
    assert g("cat", f"{B}/inputs/analysis_inputs.parquet.sha256")[1].strip() == hashlib.sha256((W / "inputs.parquet").read_bytes()).hexdigest()
raw = pd.read_parquet(W / "profiles.parquet", columns=["household"]); raw.index = raw.index.astype(str)
spec = __import__("importlib.util").util.spec_from_file_location("b02", REPO / "src" / "prepare" / "02_build_profiles.py")
b02 = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(b02)
hh = b02.build_household_df(raw); hh.index = hh.index.astype(str); del raw
FIELDS = {"employment": "11942d09-1468-4297-9d18-28cc36d235b3", "professional_field": "4516f974-cc58-4e5c-a168-9bc2352e9f94",
          "housing": "681532b5-2cac-47d4-a1e3-fbfcfde609d6", "online_shopping_spending": "72b430f8-1a7b-456d-89eb-763591f59cfc"}
pred = pd.read_csv(sys.argv[1], dtype={"user_id": str}).set_index("user_id")
DOMC = ra.TARGETS
s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str)
users = [u for u in pred.index if u in s.index]
y = pred.loc[users, [f"y_{d}" for d in ra.BIG5_DIMS]].to_numpy(float); P = pred.loc[users, [f"pred_{d}" for d in ra.BIG5_DIMS]].to_numpy(float)
assert np.allclose(y, s.loc[users, DOMC].to_numpy(float), atol=1e-6)
Zd = ra.demo_matrix(s.loc[users])
H = hh.reindex(users)
has = H[list(FIELDS.values())].notna().any(axis=1).to_numpy()
chk = {"local_synthetic_test": LOCAL, "n": len(users), "n_with_household_section": int(has.sum()), "n_without": int((~has).sum()),
       "nonmissing_per_item": {k: int(H[q].notna().sum()) for k, q in FIELDS.items()}}
if not LOCAL:
    assert len(users) == 2959 and int(has.sum()) == 2109, chk
def grp(m):
    yy, PP, ZZ = y[m], P[m], Zd[m]; bi = ra.boot_idx(int(m.sum()))
    return (ra.r_cols(yy, PP), ra.partial_r(yy, PP, ZZ), ra.boot_r(yy, PP, bi), ra.boot_partial(yy, PP, ZZ, bi))
def ci(p, d): return [round(float(p), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
G = {"without_household": grp(~has), "with_household": grp(has)}
res = {"amendment": 18, "descriptive": True, "reading": "descriptive",
       "interval_convention": "percentiles of 2,000 bootstrap draws (seed 42) within each group on the seed-42 predictions; difference draw by draw",
       "n_without_household": int((~has).sum()), "n_with_household": int(has.sum())}
for k, (r, pr, br, bp) in G.items():
    res[k] = {"mean_r_raw": ci(r.mean(), br.mean(1)), "mean_r_beyond_age_gender": ci(pr.mean(), bp.mean(1)),
              "per_trait_raw": dict(zip(ra.BIG5_DIMS, [round(float(x), 4) for x in r])),
              "per_trait_beyond_age_gender": dict(zip(ra.BIG5_DIMS, [round(float(x), 4) for x in pr]))}
a, b = G["without_household"], G["with_household"]
res["difference_without_minus_with"] = {"mean_r_raw": ci(a[0].mean() - b[0].mean(), a[2].mean(1) - b[2].mean(1)),
                                        "mean_r_beyond_age_gender": ci(a[1].mean() - b[1].mean(), a[3].mean(1) - b[3].mean(1))}
res["context_all"] = {"mean_r_raw": round(float(ra.r_cols(y, P).mean()), 4), "mean_r_beyond_age_gender": round(float(ra.partial_r(y, P, Zd).mean()), 4)}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
json.dump(res, open(sys.argv[3], "w"), indent=1)
if not LOCAL: g("cp", sys.argv[3], f"{B}/results/amendment18_20261126/amendment18.json")
print(json.dumps(res))

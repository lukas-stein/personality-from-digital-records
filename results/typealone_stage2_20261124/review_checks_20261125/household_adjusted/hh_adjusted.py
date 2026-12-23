"""Household-adjusted accuracy of the full model."""
import sys, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/secure/code")
import reanalysis as ra
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
REPO = Path(sys.argv[2]); sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
W = Path("/mnt/secure/hh"); W.mkdir(parents=True, exist_ok=True)
B = "gs://BUCKET_NAME"
if not (W / "profiles.parquet").exists():
    subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/inputs/profiles.parquet", str(W / "profiles.parquet")], check=True)
raw = pd.read_parquet(W / "profiles.parquet", columns=["household"]); raw.index = raw.index.astype(str)
spec = __import__("importlib.util").util.spec_from_file_location("b02", REPO / "src" / "prepare" / "02_build_profiles.py")
b02 = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(b02)
hh = b02.build_household_df(raw); hh.index = hh.index.astype(str)
FIELDS = {"employment": "11942d09-1468-4297-9d18-28cc36d235b3", "professional_field": "4516f974-cc58-4e5c-a168-9bc2352e9f94",
          "housing": "681532b5-2cac-47d4-a1e3-fbfcfde609d6", "online_shopping_spending": "72b430f8-1a7b-456d-89eb-763591f59cfc"}
pred = pd.read_csv(sys.argv[1], dtype={"user_id": str}).set_index("user_id")
DOMC = ra.TARGETS
subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/inputs/analysis_inputs.parquet", str(W / "inputs.parquet")], check=True); s = pd.read_parquet(W / "inputs.parquet")
s.index = s.index.astype(str)
users = [u for u in pred.index if u in s.index]
y = pred.loc[users, [f"y_{d}" for d in "NEOAC"]].to_numpy(float); P = pred.loc[users, [f"pred_{d}" for d in "NEOAC"]].to_numpy(float)
assert np.allclose(y, s.loc[users, DOMC].to_numpy(float), atol=1e-6)
Zd = ra.demo_matrix(s.loc[users])
H = hh.reindex(users)
cols, info = [], {"n": len(users)}
for name, q in FIELDS.items():
    v = H[q].astype("object").where(H[q].notna(), "__missing__").astype(str)
    info[f"{name}_nonmissing"] = int((v != "__missing__").sum()); info[f"{name}_levels"] = int(v.nunique())
    for lev, cnt in v.value_counts().items():
        if cnt >= 20: cols.append((v == lev).to_numpy(float))
info["any_household_nonmissing"] = int(H[list(FIELDS.values())].notna().any(axis=1).sum())
Zh = np.column_stack(cols)
# reference coding / identifiability: drop columns with < 20 non-zero or < 20 zero entries, then greedily keep
# only columns that raise the rank of [1, Zd, kept] (dummy levels sum to one with their missing indicator).
keep = [c for c in range(Zh.shape[1]) if 20 <= (Zh[:, c] != 0).sum() <= len(Zh) - 20]
base = np.column_stack([np.ones(len(Zd)), Zd]); sel = []
for c in keep:
    cand = np.column_stack([base] + [Zh[:, k] for k in sel + [c]])
    if np.linalg.matrix_rank(cand) == cand.shape[1]: sel.append(c)
Zh = Zh[:, sel]; Zall = np.column_stack([Zd, Zh]); info["household_columns"] = Zh.shape[1]
bi = ra.boot_idx(len(y))
def ci(pt, d): return [round(float(pt), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
res = {"info": info}
res["full_model_raw"] = ci(ra.r_cols(y, P).mean(), ra.boot_r(y, P, bi).mean(1))
res["full_model_beyond_age_gender"] = ci(ra.partial_r(y, P, Zd).mean(), ra.boot_partial(y, P, Zd, bi).mean(1))
res["full_model_beyond_age_gender_household"] = ci(ra.partial_r(y, P, Zall).mean(), ra.boot_partial(y, P, Zall, bi).mean(1))
res["per_trait_beyond_age_gender_household"] = [round(float(x), 4) for x in ra.partial_r(y, P, Zall)]
X = (Zall - Zall.mean(0)) / np.where(Zall.std(0) > 0, Zall.std(0), 1); AS = [0.01, 0.1, 1, 10, 100, 300, 1000]
def nested(seed):
    Pp = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(y):
        Pi = {a: np.zeros((len(tr), 5)) for a in AS}
        for i, j in KFold(5, shuffle=True, random_state=seed).split(tr):
            for a in AS: Pi[a][j] = Ridge(alpha=a).fit(X[tr][i], y[tr][i]).predict(X[tr][j])
        best = max(AS, key=lambda a: ra.r_cols(y[tr], Pi[a]).mean())
        Pp[te] = Ridge(alpha=best).fit(X[tr], y[tr]).predict(X[te])
    return Pp
PB = {sd: nested(sd) for sd in list(range(20)) + [ra.BSEED]}
res["baseline_demo_household_raw"] = ci(np.mean([ra.r_cols(y, PB[sd]).mean() for sd in range(20)]), ra.boot_r(y, PB[ra.BSEED], bi).mean(1))
res["baseline_demo_household_per_trait_raw"] = [round(float(x), 4) for x in np.mean([ra.r_cols(y, PB[sd]) for sd in range(20)], 0)]
json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res))

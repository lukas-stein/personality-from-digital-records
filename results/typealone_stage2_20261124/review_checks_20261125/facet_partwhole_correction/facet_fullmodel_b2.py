"""Facet part-whole correction, full model."""
import sys, json
import numpy as np, pandas as pd
import reanalysis as ra

pred = pd.read_csv(sys.argv[1], dtype={"user_id": str}).set_index("user_id")
sv = pd.read_parquet(sys.argv[2]); sv.index = sv.index.astype(str)
F = pred[ra.FACETS].to_numpy(float); P = pred[[f"pred_{f}" for f in ra.FACETS]].to_numpy(float)
dom = sv.loc[pred.index, ra.TARGETS].to_numpy(float)
assert np.allclose(F, sv.loc[pred.index, ra.FACETS].to_numpy(float), atol=1e-6), "facet scores differ from survey"
bi = ra.boot_idx(len(F))
out = {"n": int(len(F)), "facets": {}}
for j, f in enumerate(ra.FACETS):
    d = j // 6
    oth = [k for k in range(d * 6, d * 6 + 6) if k != j]
    ctrls = {"old_domain": dom[:, [d]], "new_other5": F[:, oth].mean(1, keepdims=True)}
    row = {}
    for name, Z in ctrls.items():
        pt = float(ra.partial_r(F[:, [j]], P[:, [j]], Z)[0])
        b = ra.boot_partial(F[:, [j]], P[:, [j]], Z, bi)[:, 0]
        lo, hi = np.percentile(b, [2.5, 97.5])
        row[name] = [round(pt, 4), round(float(lo), 4), round(float(hi), 4), bool(lo > 0 or hi < 0)]
    out["facets"][f] = row
for name in ("old_domain", "new_other5"):
    out[f"count_{name}"] = sum(v[name][3] for v in out["facets"].values())
    out[f"not_counting_{name}"] = [f for f, v in out["facets"].items() if not v[name][3]]
    out[f"mean_partial_{name}"] = round(float(np.mean([v[name][0] for v in out["facets"].values()])), 4)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "facets"}))

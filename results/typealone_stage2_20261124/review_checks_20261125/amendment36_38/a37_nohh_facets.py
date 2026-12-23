"""Amendment 37: the full model by domain and facet in people without household items."""
import sys, json, os, time, subprocess, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A37_CODE", "/mnt/secure/code"))
import reanalysis as ra
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
W = Path(os.getenv("A37_W", "/mnt/secure/a37")); B = "gs://BUCKET_NAME/results_amend36_38"; t0 = time.time()
PROF = Path(os.getenv("A37_PROFILES", "/mnt/secure/a38/profiles.parquet")); INP = Path(os.getenv("A37_INPUTS", "/mnt/secure/a38/analysis_inputs.parquet"))
FIELDS = ["11942d09-1468-4297-9d18-28cc36d235b3", "4516f974-cc58-4e5c-a168-9bc2352e9f94", "681532b5-2cac-47d4-a1e3-fbfcfde609d6", "72b430f8-1a7b-456d-89eb-763591f59cfc"]
A18 = {"without_raw": 0.351, "with_raw": 0.3749, "without_partial": 0.2852, "with_partial": 0.301}
PRINTED_FIG = {"N": 0.42, "E": 0.38, "O": 0.41, "A": 0.30, "C": 0.34}   # fig_domains_facets.png / Results (nested-CV run)
FACET_NAMES = {"N": ["Anxiety", "Anger", "Depression", "Self-consciousness", "Immoderation", "Vulnerability"],
               "E": ["Friendliness", "Gregariousness", "Assertiveness", "Activity level", "Excitement-seeking", "Cheerfulness"],
               "O": ["Imagination", "Artistic interests", "Emotionality", "Adventurousness", "Intellect", "Liberalism"],
               "A": ["Trust", "Morality", "Altruism", "Cooperation", "Modesty", "Sympathy"],
               "C": ["Self-efficacy", "Orderliness", "Dutifulness", "Achievement-striving", "Self-discipline", "Cautiousness"]}
def r4(x): return round(float(x), 4)
def ci(p, d): return [r4(p), r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]
def ex0(c): return c[1] > 0 or c[2] < 0

raw = pd.read_parquet(PROF, columns=["household"]); raw.index = raw.index.astype(str)   # as amend18_nohh.py
spec = importlib.util.spec_from_file_location("b02", REPO / "src" / "prepare" / "02_build_profiles.py")
b02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b02)
hh = b02.build_household_df(raw); hh.index = hh.index.astype(str); del raw
pd_ = pd.read_csv(W / "all_consumers__all_data__ipip120_seed42.csv", dtype={"user_id": str}).set_index("user_id")
pf = pd.read_csv(W / "all_consumers__all_data__ipip120_facets_seed42.csv", dtype={"user_id": str}).set_index("user_id")
s = pd.read_parquet(INP); s.index = s.index.astype(str)
users = [u for u in pd_.index if u in s.index]
assert set(users) <= set(pf.index)
yD = pd_.loc[users, [f"y_{d}" for d in ra.BIG5_DIMS]].to_numpy(float); PD = pd_.loc[users, [f"pred_{d}" for d in ra.BIG5_DIMS]].to_numpy(float)
FAC = ra.FACETS; yF = pf.loc[users, FAC].to_numpy(float); PF = pf.loc[users, [f"pred_{f}" for f in FAC]].to_numpy(float)
Y = np.column_stack([yD, yF]); P = np.column_stack([PD, PF]); LAB = list(ra.BIG5_DIMS) + FAC
Zd = ra.demo_matrix(s.loc[users]); has = hh.reindex(users)[FIELDS].notna().any(axis=1).to_numpy()
chk = {"n": len(users), "n_with_household": int(has.sum()), "n_without": int((~has).sum()), "facet_targets_missing": int(np.isnan(yF).any(1).sum())}
assert len(users) == 2959 and int(has.sum()) == 2109, chk
def grp(m):
    yy, PP, ZZ = Y[m], P[m], Zd[m]; bi = ra.boot_idx(int(m.sum()))
    return ra.r_cols(yy, PP), ra.partial_r(yy, PP, ZZ), ra.boot_r(yy, PP, bi), ra.boot_partial(yy, PP, ZZ, bi)
Gw, Gh = grp(~has), grp(has)
rep = {"without_raw": [r4(Gw[0][:5].mean()), A18["without_raw"]], "with_raw": [r4(Gh[0][:5].mean()), A18["with_raw"]],
       "without_partial": [r4(Gw[1][:5].mean()), A18["without_partial"]], "with_partial": [r4(Gh[1][:5].mean()), A18["with_partial"]]}
mx = max(abs(a - b) for a, b in rep.values())
res = {"amendment": 37, "status": "descriptive", "reproduction_amendment18": {"pairs_recomputed_stored": rep, "max_abs_diff": r4(mx), "within_1e-4": bool(mx <= 1e-4)},
       "n_without_household": int((~has).sum()), "n_with_household": int(has.sum()), "checks": chk}
out = W / "amendment37.json"
if mx > 1e-4:
    res["stopped"] = "reproduction failed: nothing else computed"; out.write_text(json.dumps(res, indent=1))
    subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment37.json"]); sys.exit(0)
res["recipe"] = ("fixed recipe: the stored seed-42 pooled out-of-fold predictions of the full model (PCA 64, ridge alpha 100, KFold 5 "
                 "seed 42, fitted on all 2,959; reanalysis_20261110); facets from the stored facet predictions of the same recipe; not nested selection")
res["interval_convention"] = "percentiles of 2,000 bootstrap draws (seed 42) within each group on the seed-42 predictions; difference draw by draw, groups drawn separately"
tab = []; cnt = {"raw": 0, "partial": 0}
for j, l in enumerate(LAB):
    dom = l if len(l) == 1 else l.split("_")[1]; name = l if len(l) == 1 else FACET_NAMES[dom][int(l[-1]) - 1]
    row = {"level": "domain" if len(l) == 1 else "facet", "domain": dom, "key": l, "name": name,
           "without_raw": ci(Gw[0][j], Gw[2][:, j]), "with_raw": ci(Gh[0][j], Gh[2][:, j]),
           "diff_raw": ci(Gw[0][j] - Gh[0][j], Gw[2][:, j] - Gh[2][:, j]),
           "without_partial": ci(Gw[1][j], Gw[3][:, j]), "with_partial": ci(Gh[1][j], Gh[3][:, j]),
           "diff_partial": ci(Gw[1][j] - Gh[1][j], Gw[3][:, j] - Gh[3][:, j])}
    row["diff_raw_excludes_zero"] = bool(ex0(row["diff_raw"])); row["diff_partial_excludes_zero"] = bool(ex0(row["diff_partial"]))
    cnt["raw"] += row["diff_raw_excludes_zero"]; cnt["partial"] += row["diff_partial_excludes_zero"]; tab.append(row)
res["si_table"] = tab
res["si_table_columns"] = "each cell [point, lo, hi]; without = the 850 whose profiles held no household item, with = the 2,109; diff = without minus with"
res["mean_over_domains"] = {"without_raw": ci(Gw[0][:5].mean(), Gw[2][:, :5].mean(1)), "with_raw": ci(Gh[0][:5].mean(), Gh[2][:, :5].mean(1)),
                            "without_partial": ci(Gw[1][:5].mean(), Gw[3][:, :5].mean(1)), "with_partial": ci(Gh[1][:5].mean(), Gh[3][:, :5].mean(1))}
res["mean_over_facets"] = {"without_raw": ci(Gw[0][5:].mean(), Gw[2][:, 5:].mean(1)), "with_raw": ci(Gh[0][5:].mean(), Gh[2][:, 5:].mean(1)),
                           "without_partial": ci(Gw[1][5:].mean(), Gw[3][:, 5:].mean(1)), "with_partial": ci(Gh[1][5:].mean(), Gh[3][:, 5:].mean(1))}
res["differences_excluding_zero_of_35"] = {"raw": cnt["raw"], "partial": cnt["partial"], "expected_by_chance": 1.75}
full = ra.r_cols(Y[:, :5], P[:, :5])
dev = {d: [r4(full[i]), PRINTED_FIG[d], r4(abs(full[i] - PRINTED_FIG[d]))] for i, d in enumerate(ra.BIG5_DIMS)}
match = all(v[2] <= 0.01 for v in dev.values())
res["full_sample_domains_this_recipe_vs_printed_figure"] = {"per_domain_[recipe, printed, abs_diff]": dev, "max_abs_diff": max(v[2] for v in dev.values()),
                                                            "all_within_0.01": bool(match), "printed_source": "fig_domains_facets.png (nested-CV run; values as printed in Results: N .42, E .38, O .41, A .30, C .34)"}
res["reading"] = ("SI table. " + ("This recipe matches the printed full-sample domain values to 0.01 in every domain: the figure may show the 850 as a second set of points."
                  if match else "This recipe does not match the printed values to 0.01 in every domain: the figure is unchanged, the caption names the 850 mean and cites the table.")
                  + f" {cnt['raw']} of 35 raw and {cnt['partial']} of 35 partial group differences have an interval excluding zero (1.75 expected by chance); no claim about a single domain or facet.")
res["seconds"] = round(time.time() - t0)
out.write_text(json.dumps(res, indent=1)); subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment37.json"])
print(json.dumps({"reproduction": res["reproduction_amendment18"], "reading": res["reading"]}))

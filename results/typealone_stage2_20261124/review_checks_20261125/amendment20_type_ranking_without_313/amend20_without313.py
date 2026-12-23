"""Amendment 20: type ranking without the 313."""
import json, time, hashlib, subprocess, sys, os
from pathlib import Path
import numpy as np

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A20_W", "/mnt/secure/a20")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A20_LOCAL") == "1"
TYPES = ["search", "comment", "like", "purchase", "watch"]; ALL = "+".join(TYPES)
OVERLAP_SHA = "00d6c4f6a9af553df6a36b6faabb3b419cc68a16eb667ac58821fee662fd4456"
# eligible counts (type-alone rendering, render_pinned.py produce, date 2026-08-20T14:12:08, seed 20261120)
ELIGIBLE = {"search": 2998, "comment": 796, "like": 1352, "purchase": 1859, "watch": 2630}
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
t0 = time.time(); chk = {"local_synthetic_test": LOCAL}
if not LOCAL:
    for _ in range(5):
        if g("cp", f"{B}/results/final/overlap_draws.npz", str(W / "overlap_draws.npz"))[0] == 0 and sha(W / "overlap_draws.npz") == OVERLAP_SHA: break
        time.sleep(15)
    else: raise RuntimeError("pull failed overlap_draws.npz")
    rc, txt = g("cat", f"{B}/results_amend7/p1/checks.json"); assert rc == 0; (W / "p1_checks.json").write_text(txt)
chk["overlap_draws_sha16"] = sha(W / "overlap_draws.npz")[:16]
prod = json.loads((W / "p1_checks.json").read_text())["produce"]["types"]
for t in TYPES:
    assert prod[t]["profiles"] == ELIGIBLE[t] and prod[t]["balanced"] == 313 and prod[t]["profiles"] == 313 + prod[t]["others_ge10"], (t, prod[t])
chk["render_counts"] = prod
z = np.load(W / "overlap_draws.npz", allow_pickle=True)
def cell(set_, t):
    pt = z[f"{set_}|{ALL}|{t}|adj_seeds"].mean(0).mean(); e42 = z[f"{set_}|{ALL}|{t}|adj_42"].mean()
    dr = z[f"{set_}|{ALL}|{t}|adj_draws"].astype(float).mean(1); return float(pt), float(e42), dr
def ci(pt, dev): return [round(float(pt), 4), round(float(pt + np.percentile(dev, 2.5)), 4), round(float(pt + np.percentile(dev, 97.5)), 4)]
rest = {t: cell("non313", t) for t in TYPES}; b313 = {t: cell("overlap", t) for t in TYPES}; coh = {t: cell("cohorts", t) for t in TYPES}
res = {"amendment": 20, "descriptive": True, "reading": "descriptive",
       "interval_convention": "point = mean over split seeds 0-19; interval = point + percentiles(draw - seed-42 estimate), 2,000 stored draws (seed 42)"}
res["n_rest_per_type"] = {"search": 600, "comment": 483, "like": 506, "purchase": 500, "watch": 500}   # overlap_draws_meta.json, non313 set
res["n_313"] = 313
res["per_type_rest_mean_adj_r"] = {t: ci(rest[t][0], rest[t][2] - rest[t][1]) for t in TYPES}
res["ranking_rest_high_to_low"] = sorted(TYPES, key=lambda t: -rest[t][0])
c = lambda D: (D["comment"] + D["search"]) / 2 - (D["like"] + D["watch"]) / 2
res["contrast_rest_unpaired_(comment+search)/2-(like+watch)/2"] = ci(c({t: rest[t][0] for t in TYPES}),
                                                                      c({t: rest[t][2] - rest[t][1] for t in TYPES}))
share = {t: 313 / ELIGIBLE[t] for t in TYPES}
res["shares_among_eligible"] = {t: {"eligible": ELIGIBLE[t], "share_313": round(share[t], 4), "share_rest": round(1 - share[t], 4)} for t in TYPES}
res["per_type_313_mean_adj_r"] = {t: ci(b313[t][0], b313[t][2] - b313[t][1]) for t in TYPES}
W_ = {}
for t in TYPES:
    if t == "comment":
        W_[t] = {"weighted": None, "note": "no weighting needed: all eligible are in the cohort; decisive cohort value given",
                 "cohort_value": ci(coh[t][0], coh[t][2] - coh[t][1])}
        continue
    w = share[t]; pt = w * b313[t][0] + (1 - w) * rest[t][0]
    dev = w * (b313[t][2] - b313[t][1]) + (1 - w) * (rest[t][2] - rest[t][1])
    W_[t] = {"weighted": ci(pt, dev)}
res["weighted_per_type"] = W_
wpt = {t: (W_[t]["weighted"] or W_[t]["cohort_value"])[0] for t in TYPES}
res["ranking_weighted_high_to_low"] = sorted(TYPES, key=lambda t: -wpt[t])
res["context_decisive_cohort_mean_adj_r"] = {t: round(coh[t][0], 4) for t in TYPES}
res["checks"] = chk; res["seconds"] = round(time.time() - t0)
json.dump(res, open(sys.argv[1], "w"), indent=1)
if not LOCAL: g("cp", sys.argv[1], f"{B}/results/amendment20_20261126/amendment20.json")
print(json.dumps(res))

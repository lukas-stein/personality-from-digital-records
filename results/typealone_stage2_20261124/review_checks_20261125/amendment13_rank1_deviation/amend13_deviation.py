"""Amendment 13: size of the departure from proportionality (rank-one model of Amendment 8)."""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
T = ["search", "comment", "like", "purchase", "watch"]; D = list("NEOAC")
z = np.load(sys.argv[1], allow_pickle=True)

def als(R, Wt, start, it=5000, tol=1e-12):          # identical to amend8_rank1.py
    th = start / np.linalg.norm(start); lam = np.zeros(R.shape[0])
    for _ in range(it):
        lam_new = (Wt * R * th).sum(1) / (Wt * th ** 2).sum(1)
        th_new = (Wt * R * lam_new[:, None]).sum(0) / (Wt * lam_new[:, None] ** 2).sum(0)
        s = np.linalg.norm(th_new); th_new /= s; lam_new *= s
        if np.sign(th_new.sum()) < 0: th_new, lam_new = -th_new, -lam_new
        done = np.abs(th_new - th).max() < tol and np.abs(lam_new - lam).max() < tol
        th, lam = th_new, lam_new
        if done: break
    return lam, th
def fit(R, Wt):
    u, s, vt = np.linalg.svd(R); return als(R, Wt, vt[0])
rms = lambda E: float(np.sqrt((E ** 2).mean()))
r4 = lambda x: round(float(x), 4)
MARGIN = 0.05

def analyse(R, R42, Dr, Wt):
    lam, th = fit(R, Wt); Rh = np.outer(lam, th); E = R - Rh
    Dobs = rms(E); share = 1 - (E ** 2).sum() / (R ** 2).sum()
    Ds, Ss, Es, Dnull = [], [], [], []
    for b in range(len(Dr)):
        Rb = Dr[b] - R42 + R; lb, tb = als(Rb, Wt, th); Eb = Rb - np.outer(lb, tb)
        Ds.append(rms(Eb)); Ss.append(1 - (Eb ** 2).sum() / (Rb ** 2).sum()); Es.append(Eb)
        Rn = Dr[b] - R42 + Rh; ln, tn = als(Rn, Wt, th); Dnull.append(rms(Rn - np.outer(ln, tn)))
    Ds, Ss, Es, Dnull = map(np.array, (Ds, Ss, Es, Dnull))
    Dbc = max(0.0, 2 * Dobs - Ds.mean()); Dub = max(0.0, 2 * Dobs - np.percentile(Ds, 5))
    Sbc = 2 * share - Ss.mean()
    k = int(np.argmax(np.abs(E))); i, j = divmod(k, E.shape[1])
    return {"D_naive": r4(Dobs), "D_bias_corrected": r4(Dbc), "D_upper95_one_sided": r4(Dub), "D_boot_mean": r4(Ds.mean()),
            "below_margin": bool(Dub < MARGIN),
            "share_explained_naive": r4(share), "share_explained_bias_corrected": r4(Sbc),
            "share_ci95_basic": [r4(2 * share - np.percentile(Ss, 97.5)), r4(2 * share - np.percentile(Ss, 2.5))],
            "largest_abs_deviation": {"cell": [i, j], "observed": r4(R[i, j]), "fitted": r4(Rh[i, j]), "deviation": r4(E[i, j]),
                                      "ci95_percentile": [r4(np.percentile(Es[:, i, j], 2.5)), r4(np.percentile(Es[:, i, j], 97.5))]},
            "D_null_reference_if_exactly_proportional": {"median": r4(np.median(Dnull)), "p95": r4(np.percentile(Dnull, 95))}}

out = {"margin": MARGIN}
for st in ("cohorts", "gemonly"):
    key = lambda t, k: f"{st}|search+comment+like+purchase+watch|{t}|adj_{k}"
    R = np.stack([z[key(t, "seeds")].mean(0) for t in T]); R42 = np.stack([z[key(t, "42")] for t in T])
    Dr = np.stack([z[key(t, "draws")] for t in T], 1).astype(float)
    sd = (Dr - R42).reshape(len(Dr), 25).std(0, ddof=1).reshape(5, 5); Wt = 1 / sd ** 2
    res = analyse(R, R42, Dr, Wt)
    c = res["largest_abs_deviation"]["cell"]; res["largest_abs_deviation"]["cell"] = [T[c[0]], D[c[1]]]
    keep = [0, 1, 3, 4]
    res4 = analyse(R[keep], R42[keep], Dr[:, keep], Wt[keep]); c = res4["largest_abs_deviation"]["cell"]
    res4["largest_abs_deviation"]["cell"] = [[T[x] for x in keep][c[0]], D[c[1]]]
    res["post_hoc_without_likes"] = res4
    out[st] = res
    print(st, json.dumps(res))
json.dump(out, open(sys.argv[2], "w"), indent=1)

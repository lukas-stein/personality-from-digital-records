"""Type x trait interaction from overlap_draws.npz."""
import sys, json
from pathlib import Path
import numpy as np
from scipy import stats

R = Path(sys.argv[1])
A = np.load(R / "overlap_draws.npz")
meta = json.loads((R / "overlap_draws_meta.json").read_text())
D = ["N", "E", "O", "A", "C"]

def dc(M):            # M: (..., k types, 5 traits) -> double-centred
    return (M - M.mean(-1, keepdims=True) - M.mean(-2, keepdims=True)
            + M.mean((-1, -2), keepdims=True))
def spec(M):          # trait r minus mean of other four
    return M - (M.sum(-1, keepdims=True) - M) / 4

def analyse(name, kind):
    info = meta["sets"][name]; types = info["types"]
    pt = np.stack([A[f"{name}|{t}|{kind}_seeds"].mean(0) for t in types])          # k,5
    e42 = np.stack([A[f"{name}|{t}|{kind}_42"] for t in types])                     # k,5
    dr = np.stack([A[f"{name}|{t}|{kind}_draws"] for t in types], 1).astype(float)  # B,k,5
    out = {"n": info["n"], "types": types, "underpowered": info["n"] < 150}
    measures = {"dc": (dc(pt), dc(e42), dc(dr))}
    if len(types) == 2:
        a = lambda M: spec(M)[..., 0, :] - spec(M)[..., 1, :]
        measures["specdiff"] = (a(pt), a(e42), a(dr))
    for key, (p, e, d) in measures.items():
        dev = d - e
        lo = p + np.percentile(dev, 2.5, axis=0); hi = p + np.percentile(dev, 97.5, axis=0)
        sd = dev.std(0, ddof=1); sd[sd == 0] = np.nan
        mx = np.nanmax(np.abs(dev) / sd, axis=tuple(range(1, dev.ndim)))
        q = np.percentile(mx, 95)
        slo, shi = p - q * sd, p + q * sd
        out[key] = {"est": p.round(4).tolist(), "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(),
                    "sim_lo": np.round(slo, 4).tolist(), "sim_hi": np.round(shi, 4).tolist(), "q_sim": round(float(q), 3)}
    # omnibus on the double-centred cells
    flat = dc(dr).reshape(dr.shape[0], -1); theta = dc(pt).reshape(-1)
    C = np.cov(flat - dc(e42).reshape(-1), rowvar=False)
    rank = np.linalg.matrix_rank(C, tol=1e-10 * np.trace(C))
    W = float(theta @ np.linalg.pinv(C, rcond=1e-10) @ theta)
    out["omnibus"] = {"wald": round(W, 2), "df": int(rank), "p": float(stats.chi2.sf(W, rank))}
    return out

res = {}
for name in meta["sets"]:
    res[name] = {k: analyse(name, k) for k in ("adj", "raw")}
(R / "interaction_results.json").write_text(json.dumps(res, indent=1))

# pre-specified cells (sign: + expected higher, - lower, 0 no deviation)
PRE = [("purchase", "C", +1), ("purchase", "N", +1), ("purchase", "A", -1),
       ("purchase", "O", -1), ("comment", "A", +1), ("like", "A", +1)]
L = ["# 2026-11-20: type x trait interaction in the same people\n",
     "Double-centred r (type x trait interaction; removes each type's level and the "
     "pipeline's general trait profile). Point: seed mean (0-9); 95% CI: seed-42 paired "
     "bootstrap (2000), shifted to the point; 'sim': simultaneous 95% band over all cells "
     "of the set (max-statistic). Adjusted = age, age², female, female×age residualised.\n"]
def cell(o, key, ti, di):
    m = o[key]; e, l, h = m["est"][ti][di] if key == "dc" else m["est"][di], None, None
    if key == "dc":
        l, h, sl, sh = m["lo"][ti][di], m["hi"][ti][di], m["sim_lo"][ti][di], m["sim_hi"][ti][di]
    else:
        l, h, sl, sh = m["lo"][di], m["hi"][di], m["sim_lo"][di], m["sim_hi"][di]
    pw = "*" if (l > 0 or h < 0) else ""; sm = "†" if (sl > 0 or sh < 0) else ""
    return e, l, h, pw, sm
L.append("\n## Omnibus test of no type × trait interaction\n\n| set | n | adjusted W (df), p | raw W (df), p |\n|---|---|---|---|")
for name, v in res.items():
    a, r = v["adj"]["omnibus"], v["raw"]["omnibus"]
    flag = " (underpowered)" if v["adj"]["underpowered"] else ""
    L.append(f"| {name}{flag} | {v['adj']['n']} | {a['wald']} ({a['df']}), p = {a['p']:.3g} | {r['wald']} ({r['df']}), p = {r['p']:.3g} |")
L.append("\n## Pre-specified cells (double-centred; * pointwise CI excludes 0, † survives simultaneous band)\n")
L.append("| budget | set | n | cell | expected | adjusted | raw |\n|---|---|---|---|---|---|---|")
for name, v in res.items():
    bs, combo = name.split("|"); types = v["adj"]["types"]
    for t, d, sgn in PRE + [("search", dd, 0) for dd in D]:
        if t not in types: continue
        ti, di = types.index(t), D.index(d)
        row = []
        for kind in ("adj", "raw"):
            e, l, h, pw, sm = cell(v[kind], "dc", ti, di)
            row.append(f"{e:+.3f} [{l:+.3f}, {h:+.3f}]{pw}{sm}")
        exp = {1: "higher", -1: "lower", 0: "no deviation"}[sgn]
        L.append(f"| {bs} | {combo}{' (UP)' if v['adj']['underpowered'] else ''} | {v['adj']['n']} | {t} {d} | {exp} | {row[0]} | {row[1]} |")
L.append("\n## Full double-centred tables per set (adjusted)\n")
for name, v in res.items():
    o = v["adj"]; L.append(f"\n**{name}** (n = {o['n']}{', underpowered' if o['underpowered'] else ''}; sim q = {o['dc']['q_sim']})\n")
    L.append("| type | " + " | ".join(D) + " |\n|---|" + "---|" * 5)
    for ti, t in enumerate(o["types"]):
        cells = []
        for di in range(5):
            e, l, h, pw, sm = cell(o, "dc", ti, di); cells.append(f"{e:+.3f} [{l:+.2f}, {h:+.2f}]{pw}{sm}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    if "specdiff" in o:
        a, b = o["types"]; cells = []
        for di in range(5):
            e, l, h, pw, sm = cell(o, "specdiff", None, di); cells.append(f"{e:+.3f} [{l:+.2f}, {h:+.2f}]{pw}{sm}")
        L.append(f"| spec {a} − spec {b} | " + " | ".join(cells) + " |")
(R / "SUMMARY.md").write_text("\n".join(L) + "\n")
print("written", len(res), "sets")

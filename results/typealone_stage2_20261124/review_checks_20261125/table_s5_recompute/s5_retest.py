"""SI Table S5 (retest of the IPIP-NEO-120): recompute every value from the two survey files."""
import json, math, sys
import numpy as np, pandas as pd

DOMS = "NEOAC"
ITEMS = [f"b5_q{j}" for j in range(1, 121)]


def load(p):
    d = pd.read_parquet(p)
    if "user_id" in d.columns:
        d = d.set_index("user_id")
    d.index = d.index.astype(str)
    return d


def alpha(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x).any(axis=1)]
    k = x.shape[1]
    if len(x) < 2:
        return None
    return float(k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1)))


def rci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a); r = float(np.corrcoef(a, b)[0, 1])
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    t = r * math.sqrt((n - 2) / max(1e-300, 1 - r * r))
    from math import erfc
    # two-sided p from the t distribution via a normal approximation is not enough for tiny p; use scipy if present
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), n - 2))
    except Exception:
        p = float(erfc(abs(t) / math.sqrt(2)))
    return {"r": round(r, 6), "ci_lo": round(math.tanh(z - 1.96 * se), 6), "ci_hi": round(math.tanh(z + 1.96 * se), 6), "p": p}


def clean_mask(d):
    q = d[ITEMS]
    return q.notna().all(axis=1) & (d["b5_attention_check"] == "Unzutreffend") & (q.nunique(axis=1) > 1)


def run(p1, p2, out, ids_path=None):
    w1, w2 = load(p1), load(p2)
    res = {"definition": "pairs = complete b5_<D>_avg in both waves; see script docstring", "counts": {}}
    c = res["counts"]
    c["wave1_rows"], c["wave2_rows"] = len(w1), len(w2)
    c["wave1_duplicate_ids"], c["wave2_duplicate_ids"] = int(w1.index.duplicated().sum()), int(w2.index.duplicated().sum())
    w1 = w1[~w1.index.duplicated()]; w2 = w2[~w2.index.duplicated()]
    c["wave2_rows_without_wave1_record"] = int((~w2.index.isin(w1.index)).sum())
    D = [f"b5_{d}_avg" for d in DOMS]
    pairs = sorted(set(w1.index[w1[D].notna().all(axis=1)]) & set(w2.index[w2[D].notna().all(axis=1)]))
    c["pairs_complete_domain_scores_both_waves"] = len(pairs)
    a, b = w1.loc[pairs], w2.loc[pairs]
    c["pairs_failing_main_cleaning_rules_wave1"] = int((~clean_mask(a)).sum())
    c["pairs_failing_main_cleaning_rules_wave2"] = int((~clean_mask(b)).sum())
    t1 = pd.to_datetime(a["completed_at"], utc=True, format="ISO8601")
    t2 = pd.to_datetime(b["completed_at"], utc=True, format="ISO8601")
    days = (t2 - t1).dt.total_seconds() / 86400
    res["interval_days"] = {"mean": round(float(days.mean()), 2), "sd": round(float(days.std(ddof=1)), 2),
                            "min": round(float(days.min()), 2), "max": round(float(days.max()), 2),
                            "wave2_completed_min": str(t2.min()), "wave2_completed_max": str(t2.max())}
    dom = {}
    for k, d in enumerate(DOMS):
        col = f"b5_{d}_avg"
        items = [f"b5_q{j}" for j in range(1, 121) if DOMS[(j - 1) % 5] == d]
        x1, x2 = a[col].to_numpy(float), b[col].to_numpy(float)
        dom[d] = {"n": len(pairs), "mean_w1": round(float(x1.mean()), 6), "sd_w1": round(float(x1.std(ddof=1)), 6),
                  "mean_w2": round(float(x2.mean()), 6), "sd_w2": round(float(x2.std(ddof=1)), 6),
                  "mean_shift": round(float((x2 - x1).mean()), 6), "mae": round(float(np.abs(x2 - x1).mean()), 6),
                  "alpha_w1": None if alpha(a[items]) is None else round(alpha(a[items]), 6),
                  "alpha_w2": None if alpha(b[items]) is None else round(alpha(b[items]), 6),
                  **rci(x1, x2)}
    res["domains"] = dom
    res["mean_retest_r"] = round(float(np.mean([dom[d]["r"] for d in DOMS])), 6)
    fac = {}
    for d in DOMS:
        for f in range(1, 7):
            col = f"b5_{d}_f{f}"
            if col in a.columns and col in b.columns:
                m = a[col].notna().to_numpy() & b[col].notna().to_numpy()
                x1, x2 = a[col].to_numpy(float)[m], b[col].to_numpy(float)[m]
                fac[f"{d}{f}"] = {"n": int(m.sum()), "mean_w1": round(float(x1.mean()), 6),
                                  "mean_w2": round(float(x2.mean()), 6), "mean_shift": round(float((x2 - x1).mean()), 6),
                                  **rci(x1, x2)}
    res["facets"] = fac
    if ids_path:
        ids = set(open(ids_path).read().split())
        s = w1[w1.index.isin(ids)]
        res["analysis_sample_wave1_means"] = {"n": int(len(s)), **{d: round(float(s[f"b5_{d}_avg"].mean()), 6) for d in DOMS}}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"pairs": len(pairs), "r": {d: dom[d]["r"] for d in DOMS}, "interval_days": res["interval_days"]}))


def selftest():
    import tempfile, os
    rng = np.random.default_rng(1)
    def make(n_people, ids, shift=0.0, wave2=False):
        rows = {}
        trait = rng.normal(0, 1, (len(ids), 5))
        for j in range(1, 121):
            d = (j - 1) % 5
            rows[f"b5_q{j}"] = np.clip(np.round(3 + 0.8 * trait[:, d] + rng.normal(0, 0.9, len(ids)) + shift), 1, 5)
        df = pd.DataFrame(rows, index=pd.Index(ids, name="user_id"))
        for d in DOMS:
            cols = [f"b5_q{j}" for j in range(1, 121) if DOMS[(j - 1) % 5] == d]
            df[f"b5_{d}"] = df[cols].sum(axis=1); df[f"b5_{d}_avg"] = df[cols].mean(axis=1)
            for f in range(1, 7):
                fc = [f"b5_q{j}" for j in range(1, 121) if DOMS[(j - 1) % 5] == d and ((j - 1) // 5) % 6 + 1 == f]
                df[f"b5_{d}_f{f}"] = df[fc].sum(axis=1)
        df["b5_attention_check"] = "Unzutreffend"
        base = pd.Timestamp("2026-08-09T12:00:00+00:00") if wave2 else pd.Timestamp("2026-03-01T12:00:00+00:00")
        df["completed_at"] = [(base + pd.Timedelta(days=int(x))).isoformat() for x in rng.integers(0, 40, len(ids))]
        df["started_at"] = df["completed_at"]; df["status"] = "completed"
        return df.reset_index(), trait
    ids1 = [f"u{i}" for i in range(300)]
    w1, tr = make(300, ids1)
    ids2 = ids1[:120] + [f"x{i}" for i in range(5)]
    w2, _ = make(125, ids2, wave2=True)
    w2.loc[3, "b5_N_avg"] = np.nan   # one incomplete pair
    with tempfile.TemporaryDirectory() as t:
        p1, p2, o = (os.path.join(t, n) for n in ("w1.parquet", "w2.parquet", "o.json"))
        w1.to_parquet(p1); w2.to_parquet(p2); run(p1, p2, o)
        r = json.load(open(o))
        assert r["counts"]["pairs_complete_domain_scores_both_waves"] == 119, r["counts"]
        assert r["counts"]["wave2_rows_without_wave1_record"] == 5
        assert all(0.6 < r["domains"][d]["alpha_w1"] < 1 for d in DOMS)
        print("selftest ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) in (4, 5):
        run(*sys.argv[1:])
    else:
        sys.exit(__doc__)

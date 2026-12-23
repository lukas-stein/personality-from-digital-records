"""Amendments 25, 28, 29: per-person text measures, record counts and household fields."""
import json, os, re, sys, time, math, subprocess, unicodedata, hashlib
from pathlib import Path
import numpy as np, pandas as pd

LOCAL = os.getenv("A2533_LOCAL") == "1"
W = Path(os.getenv("A2533_W", "/mnt/secure/a2533")); W.mkdir(parents=True, exist_ok=True)
REPO = Path(os.getenv("A2533_REPO", "/mnt/secure/rp/big-5")); COHD = Path(os.getenv("A2533_COH", "/mnt/secure/a2533/cohorts"))
RENDER = Path(os.getenv("A2533_RENDER", str(Path(__file__).resolve().parent / "render_pinned.py")))
B = "gs://BUCKET_NAME"
TYPES = ["search", "comment", "like", "purchase", "watch"]
SECS = {"search": ["search_activity"], "watch": ["youtube_watches"], "like": ["youtube_likes"],
        "comment": ["tiktok_comments", "ig_comments"], "purchase": ["amazon_orders", "tiktok_shop_orders", "email_transactions"]}
DATE, SEED, DOSE_DATE = "2026-08-20T14:12:08", 20261120, "2026-08-11T16:08:22"
A7_FULL_MED = {"search": 639, "comment": 749, "like": 1176, "purchase": 1283, "watch": 1152}
STORED_MED = {"search": 363, "comment": 474, "like": 900, "purchase": 1009, "watch": 876}
DOSE = {"search": ("search_min1000_show10", 1000), "watch": ("watch_min1000_show10", 1000), "purchase": ("purchase_min200_show10", 200),
        "like": ("like_min100_show10", 100), "comment": ("comment_min100_show10", 100)}
EN = set("the and you of to is that it for with this are have my your what how why when from they we be can do does about".split())
DE = set("der das und ich du ist nicht ein eine zu den mit sich auf für von dem es sie wir ihr wie wo warum wann oder aber auch bei nach kann haben mein dein im".split())
WORD = re.compile(r"[^\W\d_]+"); NUM = re.compile(r"^\s*\d+[\.\)]\s*")
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout

def bodies(row, t):
    out = []
    for c in SECS[t]:
        v = row.get(c) if hasattr(row, "get") else None
        if isinstance(v, str) and v.strip():
            ls = v.split("\n"); out.append((v, ls[1:]))
    return out
def measures(row, t):
    b = bodies(row, t)
    v1 = "\n".join(l for _, ls in b for l in ls)
    v2 = "\n".join(NUM.sub("", l) for _, ls in b for l in ls)
    v3 = "\n\n".join(v for v, _ in b)
    toks = [w.lower() for w in WORD.findall(v1)]
    en = sum(w in EN for w in toks); de = sum(w in DE for w in toks)
    pun = sum(unicodedata.category(c).startswith("P") for c in v1)
    return {"v1": len(v1), "v2": len(v2), "v3": len(v3), "en": en, "de": de, "punct": pun}

def main():
    t0 = time.time(); chk = {"local_synthetic": LOCAL}
    sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    (W / "ids313_sorted.txt").write_text("\n".join(bal) + "\n")
    want = {}
    for l in (W / "freeze.tsv").read_text().splitlines():
        if l.strip(): t, u, _ = l.split("\t"); want.setdefault(t, set()).add(u)
    od = W / "prof"
    if not (od / "typealone10_ablation_only_watch.parquet").exists():
        r = subprocess.run([sys.executable, str(RENDER), "produce", "--repo", str(REPO), "--ids-file", str(W / "ids313_sorted.txt"),
                            "--outdir", str(od), "--date", DATE, "--seed", str(SEED), "--out", str(W / "produce.json")],
                           capture_output=True, text=True, cwd=str(REPO / "src" / "prepare"))
        (W / "produce.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
        assert r.returncode == 0, "render failed (see produce.log in tmpfs)"
    chk["produce"] = json.loads((W / "produce.json").read_text()).get("produce"); chk["render_seconds"] = round(time.time() - t0)
    from build_prompts import build_prompt
    prof, rows = {}, []
    for t in TYPES:
        p = pd.read_parquet(od / f"typealone10_ablation_only_{t}.parquet"); p.index = p.index.astype(str); prof[t] = p
        order = (od / f"order_{t}.txt").read_text().split()
        chk[f"{t}_missing_freeze"] = len(want.get(t, set()) - set(p.index)); chk[f"{t}_missing_313"] = len(set(bal) - set(p.index))
        chk[f"{t}_order_starts_with_313_sorted"] = order[:len(bal)] == bal
        ids = sorted(want.get(t, set()) | set(bal))
        full = [len(build_prompt(p.loc[u])) for u in ids]
        chk[f"{t}_fullprompt_chars_median"] = [int(np.median(full)), A7_FULL_MED[t]]
        for u in ids: rows.append({"user_id": u, "type": t, **measures(p.loc[u], t)})
    ok = all(chk[f"{t}_missing_freeze"] == 0 and chk[f"{t}_missing_313"] == 0 and chk[f"{t}_order_starts_with_313_sorted"] for t in TYPES)
    ok_len = all(chk[f"{t}_fullprompt_chars_median"][0] == A7_FULL_MED[t] for t in TYPES)
    chk["render_accepted"] = bool(ok and (ok_len or LOCAL)); chk["fullprompt_median_reproduces_A7"] = bool(ok_len)
    if not chk["render_accepted"]:
        (W / "a2533_text_checks.json").write_text(json.dumps(chk, indent=1)); sys.exit("RENDER NOT ACCEPTED: nothing written")
    T = pd.DataFrame(rows)
    # character-count variant fixed by the stored cohort medians (cohort = the frozen set of the type plus the 313)
    med = {v: {t: float(np.median(T[(T.type == t) & T.user_id.isin(want.get(t, set()) | set(bal))][v])) for t in TYPES} for v in ("v1", "v2", "v3")}
    chk["cohort_median_chars_by_variant"] = med; chk["stored_cohort_median_chars"] = STORED_MED
    match = [v for v in ("v1", "v2", "v3") if all(med[v][t] == STORED_MED[t] for t in TYPES)]
    chk["chars_variant_used"] = match[0] if match else "v1"
    chk["chars_variant_reproduces_stored_medians"] = bool(match)
    if not match: chk["deviation"] = "no character-count variant reproduced the stored medians; v1 used (body lines joined by newline)"
    T["chars"] = T[chk["chars_variant_used"]]
    T["logchars"] = np.log(T["v1"].clip(lower=1))
    T["eng_nohit"] = ((T.en + T.de) == 0).astype(float)
    T["eng_share"] = np.where(T.eng_nohit == 0, T.en / (T.en + T.de).where(lambda x: x > 0, 1), np.nan)
    T["punct100"] = 100 * T.punct / T["v1"].clip(lower=1)
    chk["n_rows"] = int(len(T)); chk["eng_nohit_share_313"] = {t: round(float(T[(T.type == t) & T.user_id.isin(bal)].eng_nohit.mean()), 4) for t in TYPES}
    del prof
    # record counts in the 365-day window before the dose-response build time
    import cohorts, importlib.util
    from config import PROFILES_COMPLETE_PATH
    from datetime import datetime as _dt
    cols = sum(SECS.values(), [])
    full = pd.read_parquet(PROFILES_COMPLETE_PATH, columns=cols + ["user_id", "household"])
    if "user_id" in full.columns: full = full.set_index("user_id")
    full.index = full.index.astype(str)
    cutoff = _dt.fromisoformat(DOSE_DATE) - pd.Timedelta(days=365).to_pytimedelta()
    C = pd.DataFrame({sec: full[sec].map(lambda v: cohorts._count_items(v, cohorts.TIME_FIELD.get(sec), cutoff)) for sec in cols})
    cnt = pd.DataFrame({t: C[SECS[t]].sum(1) for t in TYPES})
    conc = {}
    for t, (coh, thr) in DOSE.items():
        f = COHD / f"{coh}.csv"
        if not f.exists(): conc[t] = "cohort file not available"; continue
        m = pd.read_csv(f, dtype={"user_id": str}).set_index("user_id"); com = m.index.intersection(cnt.index)
        conc[t] = {"threshold": thr, "n_cohort_file": int(len(m)), "n_common": int(len(com)),
                   "count_exact_share": round(float((cnt.loc[com, t] == m.loc[com, t]).mean()), 4),
                   "meets_agreement_share": round(float(((cnt.loc[com, t] >= thr) == m.loc[com, f"meets_{t}"].astype(bool)).mean()), 4),
                   "n_meets_profile_source": int((cnt.loc[com, t] >= thr).sum()), "n_meets_cohort_file": int(m[f"meets_{t}"].astype(bool).sum()),
                   "n_in_cohort_file": int(m["in_cohort"].astype(bool).sum())}
    chk["dose_counts_window_end"] = DOSE_DATE; chk["dose_counts_concordance"] = conc
    cl = cnt.stack().rename("count365").reset_index(); cl.columns = ["user_id", "type", "count365"]
    T = T.merge(cl, on=["user_id", "type"], how="left")
    chk["count_missing_rows"] = int(T.count365.isna().sum())
    # household fields (build_household_df, as hh_adjusted.py)
    spec = importlib.util.spec_from_file_location("b02", REPO / "src" / "prepare" / "02_build_profiles.py")
    b02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b02)
    hh = b02.build_household_df(full[["household"]]); del full
    if hh is not None: hh.index = hh.index.astype(str); pd.to_pickle(hh, W / "hh.pkl")
    chk["household_df_columns"] = [] if hh is None else [str(c) for c in hh.columns]
    T.drop(columns=["en", "de", "punct"]).to_parquet(W / "text.parquet")
    chk["seconds"] = round(time.time() - t0)
    (W / "a2533_text_checks.json").write_text(json.dumps(chk, indent=1, default=str))
    print(json.dumps({k: v for k, v in chk.items() if k != "produce"}, default=str))

if __name__ == "__main__":
    main()

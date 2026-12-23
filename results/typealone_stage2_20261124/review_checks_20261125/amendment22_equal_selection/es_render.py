"""Render profiles with a pinned date and seeded sampling."""
import argparse, json, random, re, shutil, sys, time
from datetime import datetime as _dt
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["validate", "render", "produce", "es"])
ap.add_argument("--ids-file", type=Path, default=None, help="produce: the balanced ids, one per line")
ap.add_argument("--outdir", type=Path, default=None, help="produce: where the per-type profile sets go")
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--ref-dir", type=Path)
ap.add_argument("--dates", default="")
ap.add_argument("--date", default=None)
ap.add_argument("--seed", type=int, default=20261120)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

PREP = args.repo / "src" / "prepare"
sys.path[:0] = [str(args.repo / "lib" / "utils"), str(PREP)]
import config as cfgmod
import cohorts
spec = importlib.util.spec_from_file_location("b02", PREP / "02_build_profiles.py")
b02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b02)
from build_prompts import build_prompt

COLS = ["intro", "demographics", "household", "search_activity", "youtube_likes", "youtube_watches",
        "tiktok_comments", "ig_comments", "amazon_orders", "tiktok_shop_orders", "email_transactions"]
TYPE_SECTIONS = {"search": ["search_activity"], "watch": ["youtube_watches"], "like": ["youtube_likes"],
                 "comment": ["tiktok_comments", "ig_comments"],
                 "purchase": ["amazon_orders", "tiktok_shop_orders", "email_transactions"]}
CONFIG = cohorts.load_config()


def pin(date_str, seed):
    t = _dt.fromisoformat(date_str)
    class FixedDT(_dt):
        @classmethod
        def now(cls, tz=None):
            return t
    cohorts.datetime = FixedDT
    b02.datetime = FixedDT
    master = random.Random(seed)
    class RandomShim:
        @staticmethod
        def Random(*a):
            return random.Random(master.getrandbits(64))
        def __getattr__(self, k):
            return getattr(random, k)
    b02.random = RandomShim()


t0 = time.time()
src = cfgmod.PROFILES_COMPLETE_PATH
avail = set(pd.read_parquet(src, columns=["user_id"]).columns) if False else None
full = pd.read_parquet(src, columns=[c for c in COLS] + ["user_id"])
if "user_id" in full.columns:
    full = full.set_index("user_id")
full.index = full.index.astype(str)
print("loaded", full.shape, round(time.time() - t0), "s", flush=True)
COH = cfgmod.COHORTS_DIR; COH.mkdir(parents=True, exist_ok=True)


def counts_at(date_str):
    """Per-user, per-section counts within the window, computed on the loaded frame."""
    pin(date_str, args.seed)
    cutoff = cohorts.datetime.now() - pd.Timedelta(days=CONFIG["window_days"]).to_pytimedelta()
    out = {}
    for sec in sum(TYPE_SECTIONS.values(), []):
        tf = cohorts.TIME_FIELD.get(sec)
        out[sec] = full[sec].map(lambda v: cohorts._count_items(v, tf, cutoff))
    return pd.DataFrame(out)


class A:  # args stand-in for build_cohort_profiles / derive_variants
    def __init__(self, variants, from_variant=None):
        self.variants, self.from_variant, self.write_full, self.auto_variant = variants, from_variant, False, False


def render(cohort, variants, date_str, seed, limits_override=None, ids=None):
    if cohort not in CONFIG["cohorts"]:      # an ad-hoc label: reuse balanced10's definition
        CONFIG["cohorts"][cohort] = dict(CONFIG["cohorts"]["balanced10"])
    pin(date_str, seed)
    orig_cl, orig_sl, orig_lc = b02.category_limits, b02.section_limits, b02.load_cohort
    if limits_override is not None:
        b02.category_limits = lambda name, config=None: {**orig_cl(name, config), **limits_override}
        def sl(name, config=None):
            lim = b02.category_limits(name, config); cats = (config or CONFIG)["categories"]
            return {s: v for c, v in lim.items() if v is not None for s in cats[c]}
        b02.section_limits = sl
    if ids is not None:
        b02.load_cohort = lambda name: pd.Index(ids)
    try:
        b02.build_cohort_profiles(full, cohort, A(variants), CONFIG)
    finally:
        b02.category_limits, b02.section_limits, b02.load_cohort = orig_cl, orig_sl, orig_lc
    return {v: pd.read_parquet(cohorts.profiles_path(cohort, v)) for v in variants.split(",")}


NUM = re.compile(r"^\s*\d+[\.\)]\s*")
def lines(s):
    return [NUM.sub("", l).strip() for l in (s or "").split("\n") if l.strip()]


def compare_sections(ours, theirs, secs):
    """Per user: identical text across the type's sections? Plus aggregate failure kinds."""
    res = {"n": 0, "identical": 0, "both_empty": 0, "missing_ours": 0, "missing_theirs": 0,
           "same_lines_other_order": 0, "fewer_lines_ours": 0, "more_lines_ours": 0, "same_count_diff_text": 0}
    for uid in theirs.index:
        if uid not in ours.index:
            res["missing_ours"] += 1; continue
        res["n"] += 1
        a = "\n\n".join(str(ours.at[uid, s]) for s in secs if s in ours.columns and pd.notna(ours.at[uid, s]))
        b = "\n\n".join(str(theirs.at[uid, s]) for s in secs if s in theirs.columns and pd.notna(theirs.at[uid, s]))
        if a == b:
            res["identical"] += 1; res["both_empty"] += (a == ""); continue
        if not a: res["missing_ours"] += 1; continue
        if not b: res["missing_theirs"] += 1; continue
        la, lb = lines(a), lines(b)
        if sorted(la) == sorted(lb): res["same_lines_other_order"] += 1
        elif len(la) < len(lb): res["fewer_lines_ours"] += 1
        elif len(la) > len(lb): res["more_lines_ours"] += 1
        else: res["same_count_diff_text"] += 1
    res["identical_share"] = round(res["identical"] / max(res["n"], 1), 4)
    return res


out = {"mode": args.mode, "seed": args.seed, "source_rows": int(len(full)),
       "columns_read": COLS, "window_days": CONFIG["window_days"]}

if args.mode == "validate":
    M = args.ref_dir
    mcounts = pd.read_csv(M / "_section_counts_365d.csv", dtype={"user_id": str}).set_index("user_id")
    mcoh = pd.read_csv(M / "balanced10.csv", dtype={"user_id": str}).set_index("user_id")
    mmeta = json.loads((M / "balanced10.json").read_text())
    mprof = pd.read_parquet(M / "profiles_balanced10_ablation_all.parquet"); mprof.index = mprof.index.astype(str)
    max_ids = sorted(mcoh.index[mcoh["in_cohort"]])
    out["max_balanced10"] = {k: mmeta[k] for k in ("n_total", "n_cohort", "built_at", "window_days")}
    out["dates"] = {}
    for d in [x for x in args.dates.split(",") if x]:
        r = {}
        c = counts_at(d)
        common = c.index.intersection(mcounts.index)
        r["counts_exact_share"] = {s: round(float((c.loc[common, s] == mcounts.loc[common, s]).mean()), 4)
                                   for s in c.columns}
        # our cohort at this date (same rule as cohorts.resolve_cohort on the counts)
        cat = pd.DataFrame({t: c[secs].sum(1) for t, secs in TYPE_SECTIONS.items()})
        req = mmeta.get("require") or {t: 10 for t in TYPE_SECTIONS}
        ours_ids = set(cat.index[(cat[list(req)] >= pd.Series(req)).all(1)])
        r["cohort"] = {"n_ours": len(ours_ids), "n_max": len(max_ids), "overlap": len(ours_ids & set(max_ids))}
        # render ablation_all for HIS 313 and compare deterministic sections
        prof = render("balanced10", "ablation_all", d, args.seed, ids=max_ids)["ablation_all"]
        prof.index = prof.index.astype(str)
        r["sections"] = {t: compare_sections(prof, mprof, TYPE_SECTIONS[t]) for t in ("like", "comment", "purchase")}
        r["sections"]["search_identical_share"] = compare_sections(prof, mprof, ["search_activity"])["identical_share"]
        r["sections"]["watch_identical_share"] = compare_sections(prof, mprof, ["youtube_watches"])["identical_share"]
        out["dates"][d] = r
        print(d, json.dumps({k: r[k] for k in ("counts_exact_share", "cohort")}),
              {t: r["sections"][t]["identical_share"] for t in ("like", "comment", "purchase")}, flush=True)
    score = {d: np.mean([r["sections"][t]["identical_share"] for t in ("like", "comment", "purchase")])
             for d, r in out["dates"].items()}
    best = max(score, key=score.get); out["best_date"] = best
    pool = render("balanced10", "ablation_all", best, args.seed,
                  limits_override={"search": None, "watch": None}, ids=max_ids)["ablation_all"]
    pool.index = pool.index.astype(str)
    for t, sec in (("search", "search_activity"), ("watch", "youtube_watches")):
        tot = hit = 0
        for uid in mprof.index:
            mine = lines(mprof.at[uid, sec]) if pd.notna(mprof.at[uid, sec]) else []
            have = set(lines(pool.at[uid, sec])) if uid in pool.index and pd.notna(pool.at[uid, sec]) else set()
            tot += len(mine); hit += sum(l in have for l in mine)
        out[f"{t}_max_lines_in_our_pool"] = {"lines": tot, "found": hit, "share": round(hit / max(tot, 1), 4)}
    print("best", best, out["search_max_lines_in_our_pool"], out["watch_max_lines_in_our_pool"], flush=True)

elif args.mode == "produce":
    # One profile set per type: the balanced ids get their ablation_all-derived only_<type>
    # profile.
    d = args.date; od = args.outdir; od.mkdir(parents=True, exist_ok=True)
    bal = [l.strip() for l in args.ids_file.read_text().splitlines() if l.strip()]
    c = counts_at(d)
    cat = pd.DataFrame({t: c[secs].sum(1) for t, secs in TYPE_SECTIONS.items()})
    render("balanced10", "ablation_all", d, args.seed, ids=bal)
    b02.load_cohort = lambda name: pd.Index(bal)
    b02.derive_variants("balanced10", A(",".join(f"ablation_only_{t}" for t in TYPE_SECTIONS), "ablation_all"), CONFIG)
    balp = {t: pd.read_parquet(cohorts.profiles_path("balanced10", f"ablation_only_{t}")) for t in TYPE_SECTIONS}
    res = {"date": d, "seed": args.seed, "n_balanced": len(bal), "types": {}}
    rng = np.random.default_rng(args.seed)
    for t in TYPE_SECTIONS:
        others = sorted(set(cat.index[cat[t] >= 10]) - set(bal))
        lim = {k: (10 if k == t else 0) for k in TYPE_SECTIONS}
        rest = render("typealone10", f"ablation_only_{t}", d, args.seed, limits_override=lim, ids=others)[f"ablation_only_{t}"]
        bp = balp[t]; bp.index = bp.index.astype(str); rest.index = rest.index.astype(str)
        full_t = pd.concat([bp, rest[rest.columns.intersection(bp.columns)]])
        full_t.index.name = "user_id"
        full_t.to_parquet(od / f"typealone10_ablation_only_{t}.parquet")
        order = sorted(bp.index) + list(rng.permutation(sorted(rest.index)))
        (od / f"order_{t}.txt").write_text("\n".join(order) + "\n")
        bal_lt10 = int((cat.loc[cat.index.intersection(bal), t] < 10).sum())
        res["types"][t] = {"profiles": int(len(full_t)), "balanced": int(len(bp)), "others_ge10": int(len(rest)),
                           "balanced_with_lt10_records": bal_lt10, **lengths_fn(full_t)} if False else \
                          {"profiles": int(len(full_t)), "balanced": int(len(bp)), "others_ge10": int(len(rest)),
                           "balanced_with_lt10_records": bal_lt10}
        print(t, res["types"][t], flush=True)
    out["produce"] = res

elif args.mode == "es":
    # Amendment 22: gate (re-render the frozen 313 unchanged, must equal the frozen search/watch
    # profiles exactly), then latest-ten render (RANDOMIZED_TIME_SECTIONS emptied).
    import hashlib
    d = args.date; od = args.outdir
    bal = sorted(l.strip() for l in args.ids_file.read_text().splitlines() if l.strip())
    ES = ("search", "watch")
    def derive(): 
        b02.load_cohort = lambda name: pd.Index(bal)
        b02.derive_variants("balanced10", A(",".join(f"ablation_only_{t}" for t in ES), "ablation_all"), CONFIG)
        return {t: pd.read_parquet(cohorts.profiles_path("balanced10", f"ablation_only_{t}")) for t in ES}
    frozen = {}
    for t in ES:
        f = pd.read_parquet(od / f"frozen_{t}.parquet"); f.index = f.index.astype(str); frozen[t] = f.loc[bal]
    render("balanced10", "ablation_all", d, args.seed, ids=bal); g = derive()
    for t in ES: g[t].index = g[t].index.astype(str)
    gate = {t: compare_sections(g[t], frozen[t], TYPE_SECTIONS[t]) for t in ES}
    out["gate"] = gate; out["ids_sha16"] = hashlib.sha256("\n".join(bal).encode()).hexdigest()[:16]; out["n_ids"] = len(bal)
    print("gate", json.dumps(gate), flush=True)
    if not all(gate[t]["identical"] == len(bal) for t in ES):
        args.out.write_text(json.dumps(out, indent=1)); print("GATE_FAILED", flush=True); sys.exit(2)
    b02.RANDOMIZED_TIME_SECTIONS = set()
    render("balanced10", "ablation_all", d, args.seed, ids=bal); new = derive()
    chk = {}
    cutoff = pd.Timestamp(d) - pd.Timedelta(days=CONFIG["window_days"])
    for t in ES:
        nw = new[t]; nw.index = nw.index.astype(str); nw = nw.loc[bal]; sec = TYPE_SECTIONS[t][0]
        cnt = [len(lines(nw.at[u, sec]))-1 if pd.notna(nw.at[u, sec]) else 0 for u in bal]   # minus the intro line of the section
        ov = []
        for u in bal:
            a = set(lines(nw.at[u, sec])[1:]); b = set(lines(frozen[t].at[u, sec])[1:]); ov.append(len(a & b) / max(len(a), 1))
        # newest check for the first five people: the rendered ten equal the ten newest timestamped items in the window
        tf = cohorts.TIME_FIELD.get(sec); ok5 = 0
        for u in bal[:5]:
            items = [it for it in b02._as_list(full.at[u, sec]) if isinstance(it, dict) and b02._to_naive_dt(it.get(tf)) is not None
                     and b02._to_naive_dt(it.get(tf)) >= cutoff.to_pydatetime() and b02._to_naive_dt(it.get(tf)) <= pd.Timestamp(d).to_pydatetime()]
            items.sort(key=lambda it: b02._to_naive_dt(it.get(tf)), reverse=True)
            key = "query" if t == "search" else "video_title"
            want = [str(it.get(key) or it.get("channel_name") or "").strip() for it in items[:10]]
            got = lines(nw.at[u, sec])[1:]
            ok5 += int(len(got) == 10 and all(w and w in g_ for w, g_ in zip(want, got)))
        chk[t] = {"n": int(len(nw)), "records_eq10": int(sum(c == 10 for c in cnt)), "records_min": int(min(cnt)), "records_max": int(max(cnt)),
                  "overlap_with_old_mean": round(float(np.mean(ov)), 4), "newest_check_first5_ok": ok5}
        keep = [c for c in frozen[t].columns]
        nw[[c for c in keep if c in nw.columns]].to_parquet(od / f"typealone_es_{t}.parquet")
    out["checks"] = chk; print("checks", json.dumps(chk), flush=True)

else:  # render
    import config as C
    qs = C.load_question_set("ipip120"); batches = qs.batches()
    q_chars = [len(C.render_question_prompt(qs, b)) for b in batches]
    d = args.date
    c = counts_at(d)
    cat = pd.DataFrame({t: c[secs].sum(1) for t, secs in TYPE_SECTIONS.items()})
    def lengths(prof):
        p = np.array([len(build_prompt(row)) for _, row in prof.iterrows()])
        tot = (p[:, None] + np.array(q_chars)[None, :]).ravel()        # system + user per request
        return {"profiles": int(len(p)), "chars_median": int(np.median(tot)), "chars_p95": int(np.percentile(tot, 95)),
                "chars_max": int(tot.max()), "tok_median": int(np.median(tot) / 3.5),
                "tok_p95": int(np.percentile(tot, 95) / 3.5), "tok_max": int(tot.max() / 3.5)}
    res = {"date": d, "balanced10": {}, "everyone_ge10": {}}
    if args.ref_dir and (args.ref_dir / "balanced10.csv").exists():   # the 313, for comparability
        mc = pd.read_csv(args.ref_dir / "balanced10.csv", dtype={"user_id": str}).set_index("user_id")
        bal_ids = sorted(mc.index[mc["in_cohort"]]); res["balanced10_ids"] = "max_balanced10_csv"
    else:
        bal_ids = sorted(cat.index[(cat >= 10).all(1)]); res["balanced10_ids"] = "ours_at_date"
    allp = render("balanced10", "ablation_all", d, args.seed, ids=bal_ids)["ablation_all"]
    res["balanced10"]["n"] = len(bal_ids)
    only = ",".join(f"ablation_only_{t}" for t in TYPE_SECTIONS)
    b02.load_cohort = lambda name: pd.Index(bal_ids)
    b02.derive_variants("balanced10", A(only, "ablation_all"), CONFIG)
    for t in TYPE_SECTIONS:
        res["balanced10"][t] = lengths(pd.read_parquet(cohorts.profiles_path("balanced10", f"ablation_only_{t}")))
    for t in TYPE_SECTIONS:
        ids = sorted(cat.index[cat[t] >= 10])
        lim = {k: (10 if k == t else 0) for k in TYPE_SECTIONS}
        prof = render("balanced10", f"ablation_only_{t}", d, args.seed, limits_override=lim, ids=ids)[f"ablation_only_{t}"]
        res["everyone_ge10"][t] = lengths(prof)
        print(t, res["everyone_ge10"][t], flush=True)
    out["render"] = res

out["runtime_s"] = round(time.time() - t0)
args.out.write_text(json.dumps(out, indent=1, default=str))
print("all done", out["runtime_s"], "s")

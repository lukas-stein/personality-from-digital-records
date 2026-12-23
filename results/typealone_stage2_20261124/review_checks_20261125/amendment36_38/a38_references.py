"""Amendment 38: how often a generated answer takes up words of the person's own records."""
import json, os, re, sys, time, subprocess, hashlib, shutil
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.getenv("A38_CODE", "/mnt/secure/code"))
import reanalysis as ra
REPO = Path(os.getenv("A38_REPO", "/mnt/secure/rp/big-5")); sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
W = Path(os.getenv("A38_W", "/mnt/secure/a38")); PROFD = Path(os.getenv("A38_PROF", "/mnt/secure/prof"))
SURV = Path(os.getenv("A38_SURVEY", "/mnt/secure/a37/big5_survey.parquet"))
BK = "gs://BUCKET_NAME"; B = f"{BK}/results_amend36_38"
TYPES = ["search", "comment", "like", "purchase", "watch"]; DOM = list("NEOAC")
SECS = {"search": ["search_activity"], "watch": ["youtube_watches"], "like": ["youtube_likes"],
        "comment": ["tiktok_comments", "ig_comments"], "purchase": ["amazon_orders", "tiktok_shop_orders", "email_transactions"]}
A7_FULL_MED = {"search": 639, "comment": 749, "like": 1176, "purchase": 1283, "watch": 1152}
TOK = re.compile(r"[^\W_]+")
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def toks(text, mn):
    if not isinstance(text, str): return set()
    return {w for w in TOK.findall(text.casefold()) if len(w) >= mn and any(c.isalpha() for c in w)}
def r4(x): return None if x is None or not np.isfinite(x) else round(float(x), 4)
def ci(pt, d): d = np.asarray(d, float); return [r4(pt), r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]

def decisive_facet_accuracy(chk):
    """Per type and facet: mean over split seeds 0-19 of the partial r of the decisive OOF facet predictions (full cohort)."""
    E = W / "emb"; E.mkdir(exist_ok=True)
    if not (E / "base313").exists(): g("rsync", "-r", f"{BK}/base313/", str(E / "base313"))
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    assert sha(W / "freeze.tsv")[:16] == "6adc19808bb2147b"
    bal = sorted(set((E / "base313" / "ids_comment.txt").read_text().split()))
    s = pd.read_parquet(W / "analysis_inputs.parquet"); s.index = s.index.astype(str); s = s[s[ra.TARGETS].notna().all(axis=1)]
    w1 = pd.read_parquet(SURV)
    if "user_id" in w1.columns: w1 = w1.set_index("user_id")
    w1.index = w1.index.astype(str); w1 = w1[~w1.index.duplicated()]
    QIDS = None; rows = {t: {} for t in TYPES}
    for un in (W / "units.txt").read_text().split():
        _, t, src = un.split("__"); p = E / f"{un}.npz"
        for _ in range(5):
            if g("cp", f"{BK}/emb/{un}.npz", str(p))[0] == 0 and g("cat", f"{BK}/emb/{un}.npz.sha256")[1].strip() == sha(p): break
            time.sleep(15)
        else: raise RuntimeError("pull failed " + un)
        z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
        if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
        Em = z["E"][[zq.index(q) for q in QIDS]]
        for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
            if want.get((t, u)) == src and u not in bal: rows[t][u] = Em[:, j, :].reshape(-1)
        p.unlink()
    out = {}
    for t in TYPES:
        ids = (E / "base313" / f"ids_{t}.txt").read_text().split()
        Em = np.stack([np.load(E / "base313" / t / f"{q}.npy") for q in QIDS])
        for j, u in enumerate(ids): rows[t][u] = Em[:, j, :].reshape(-1)
        users = sorted(u for u in rows[t] if u in s.index)
        chk.setdefault("decisive_cohort_n", {})[t] = len(users)
        yf = w1.reindex(users)[ra.FACETS].to_numpy(float); ok = ~np.isnan(yf).any(1)
        users = [u for u, k in zip(users, ok) if k]; yf = yf[ok]; chk.setdefault("facet_cohort_n", {})[t] = len(users)
        X = np.stack([rows[t][u] for u in users]).astype(np.float32); rows[t] = None
        K = ra.gram(X); del X; Z = ra.demo_matrix(s.loc[users])
        out[t] = np.mean([ra.partial_r(yf, ra.oof(K, yf, sd), Z) for sd in range(20)], axis=0)
        print("facet accuracy", t, round(float(out[t].mean()), 4), flush=True)
    return out

def main():
    t0 = time.time(); chk = {}; res = {"amendment": 38, "status": "descriptive", "types": TYPES}
    out = W / "amendment38.json"
    import config as C
    from build_prompts import build_prompt
    qs = C.load_question_set("ipip120"); mode = C.load_response_mode("paragraph"); batches = qs.batches()
    qbatch = {q: b for b in batches for q in b}
    btpl = mode.batch_template or qs.batch_template
    def fixed_user(b):
        items = "\n".join(qs.batch_item_template.format(index=i, question="") for i in range(1, len(b) + 1))
        return btpl.format(n=len(b), questions=items, expected="")
    fixed_user_toks = {mn: {tuple(b): toks(fixed_user(b), mn) for b in batches} for mn in (5, 7)}
    stmt_toks = {mn: {q: toks(qs.questions[q], mn) for q in qs.ids} for mn in (5, 7)}
    dom_of = {q: qs.domain(q) for q in qs.ids}
    fac_of = {q: f"{qs.meta[q]['domain']}{int(qs.meta[q]['facet'])}" for q in qs.ids}   # e.g. "N1" -> b5_N_f1
    assert all(sum(v == f for v in fac_of.values()) == 4 for f in set(fac_of.values())) and len(set(fac_of.values())) == 30
    chk["facet_source"] = "config.IPIP120_ITEMS (domain, facet)"
    fr = pd.read_csv(W / "freeze.tsv", sep="\t", header=None, names=["t", "u", "s"])
    TYPE_RES = {}; specific_fac = {}
    for t in TYPES:
        prof = pd.read_parquet(PROFD / f"typealone10_ablation_only_{t}.parquet"); prof.index = prof.index.astype(str)
        order = (PROFD / f"order_{t}.txt").read_text().split()
        frz = set(fr[fr.t == t].u); vll = set(fr[(fr.t == t) & (fr.s == "vll")].u)
        chk.setdefault("render_check_fullprompt_median", {})[t] = [int(np.median([len(build_prompt(prof.loc[u])) for u in sorted(frz | set((W / 'base313_ids' / f'ids_{t}.txt').read_text().split()))])), A7_FULL_MED[t]]
        if chk["render_check_fullprompt_median"][t][0] != A7_FULL_MED[t]:
            res["checks"] = chk; res["stopped"] = f"re-render of {t} does not reproduce the frozen profiles (Amendment 7 median): nothing computed"
            out.write_text(json.dumps(res, indent=1)); subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment38.json"]); return
        ans = {}
        for h in (4, 5):
            d = pd.read_parquet(W / f"gen{h}" / f"typealone10__ablation_only_{t}__ipip120_vllm.parquet"); d.index = d.index.astype(str)
            for u in d.index.intersection(list(vll)):
                r = d.loc[u, [f"{q}_res" for q in qs.ids]]
                if r.notna().all() and all(isinstance(x, str) and x.strip() for x in r): ans[u] = list(r)
        people = [u for u in order if u in ans and u in prof.index]
        chk.setdefault("n_people", {})[t] = len(people); chk.setdefault("frozen_vll_sets", {})[t] = len(vll)
        n = len(people); partner = {people[i]: people[(i + 1) % n] for i in range(n)}
        TR = {}
        for mn in (5, 7):
            rec = {}; fixed_prof = {}
            for u in people:
                row = prof.loc[u]; body, heads = [], []
                for c in SECS[t]:
                    v = row.get(c)
                    if isinstance(v, str) and v.strip(): ls = v.split("\n"); heads.append(ls[0]); body.extend(ls[1:])
                rec[u] = toks("\n".join(body), mn)
                fixed_prof[u] = toks(row.get("intro"), mn) | toks("\n".join(heads), mn)
            own = np.zeros((n, 120), bool); base = np.zeros((n, 120), bool)
            for i, u in enumerate(people):
                for j, q in enumerate(qs.ids):
                    tk = toks(ans[u][j], mn) - stmt_toks[mn][q] - fixed_user_toks[mn][tuple(qbatch[q])] - fixed_prof[u]
                    own[i, j] = bool(tk & rec[u]); base[i, j] = bool(tk & rec[partner[u]])
            TR[mn] = (own, base)
        TYPE_RES[t] = TR
        bi = ra.boot_idx(n)
        blk = {}
        for mn in (5, 7):
            own, base = TR[mn]; o, b_ = own.mean(1), base.mean(1)   # per-person rates (equal 120 paragraphs per person)
            def trio(cols):
                oc, bc = own[:, cols].mean(1), base[:, cols].mean(1)
                return {"own": ci(oc.mean(), oc[bi].mean(1)), "baseline": ci(bc.mean(), bc[bi].mean(1)), "specific": ci((oc - bc).mean(), (oc - bc)[bi].mean(1))}
            ent = {"all_paragraphs": trio(list(range(120))),
                   "by_domain": {d: trio([j for j, q in enumerate(qs.ids) if dom_of[q] == d]) for d in DOM}}
            if fac_of:
                facs = sorted(set(fac_of.values()), key=lambda f: (DOM.index(f[0]) if f[0] in DOM else 9, f))
                ent["by_facet"] = {f: trio([j for j, q in enumerate(qs.ids) if fac_of[q] == f]) for f in facs}
            cntp = own.sum(1)
            ent["share_people_with_at_least_one_referring_paragraph"] = r4((cntp >= 1).mean())
            ent["median_referring_paragraphs_per_person"] = float(np.median(cntp))
            ent["reading_rarely"] = bool(ent["all_paragraphs"]["specific"][0] < 0.01)
            blk[f"min_len_{mn}"] = ent
        res.setdefault("per_type", {})[t] = {"n_people": n, **blk}
        if fac_of: specific_fac[t] = blk["min_len_5"]["by_facet"]
        print("type", t, n, round(time.time() - t0), flush=True)
    res["checks"] = chk
    out.write_text(json.dumps(res, indent=1))                          # rates first, then the decisive facet accuracy
    if fac_of:
        acc = decisive_facet_accuracy(chk)
        res["spearman_specific_rate_vs_facet_accuracy"] = {}
        for t in TYPES:
            fk = list(specific_fac[t].keys()); sp = np.array([specific_fac[t][f]["specific"][0] for f in fk])
            ac = np.array([acc[t][ra.FACETS.index(f"b5_{f[0]}_f{f[1:]}")] if f"b5_{f[0]}_f{f[1:]}" in ra.FACETS else np.nan for f in fk])
            rho = spearmanr(sp, ac).correlation
            res["spearman_specific_rate_vs_facet_accuracy"][t] = {"rho": r4(rho), "n_facets": int(np.isfinite(ac).sum()), "test": "none (descriptive)"}
    res["german_share"] = "not reported: no stored language tag in the answer files (120 <q>_res columns only) or in the profile source"
    res["reading"] = {t: ("the answers for this type rarely take up the wording of the records (specific rate < 0.01)"
                          if res["per_type"][t]["min_len_5"]["reading_rarely"] else "descriptive: specific reference rate as reported")
                      for t in TYPES}
    res["reading_note"] = "lower bound (paraphrase/translation not counted); a shared word shows the paragraph took up the record, not that the reference produced the accuracy"
    res["checks"] = chk; res["seconds"] = round(time.time() - t0)
    out.write_text(json.dumps(res, indent=1)); subprocess.run(["gcloud", "storage", "cp", "-q", str(out), f"{B}/amendment38.json"])
    shutil.rmtree(W / "emb", ignore_errors=True)
    print(json.dumps(res["reading"]))

if __name__ == "__main__":
    main()

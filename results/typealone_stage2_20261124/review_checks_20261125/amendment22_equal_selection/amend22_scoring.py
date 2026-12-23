"""Amendment 22 scoring: equal-selection check."""
import json, time, hashlib, subprocess, sys, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.getenv("A22_CODE", "/mnt/secure/code"))
import reanalysis as ra

B = "gs://BUCKET_NAME"; W = Path(os.getenv("A22_W", "/mnt/secure/a22s")); W.mkdir(parents=True, exist_ok=True)
LOCAL = os.getenv("A22_LOCAL") == "1"
TYPES = ["search", "comment", "like", "purchase", "watch"]; NEW = ["search", "watch"]; DOMC = [f"b5_{d}_avg" for d in "NEOAC"]; SEEDS = list(range(20))
OVERLAP_SHA = "00d6c4f6a9af553df6a36b6faabb3b419cc68a16eb667ac58821fee662fd4456"; SET_O = "overlap|search+comment+like+purchase+watch"
def g(*a): r = subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True, timeout=3600); return r.returncode, r.stdout
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pull(obj, dst, check=True):
    if LOCAL: assert Path(dst).exists(), f"synthetic input missing: {dst}"; return
    for _ in range(5):
        if g("cp", obj, str(dst))[0] == 0 and (not check or g("cat", obj + ".sha256")[1].strip() == sha(dst)): return
        time.sleep(15)
    raise RuntimeError("pull failed " + obj)
def ci(pt, dr, e42):
    d = np.asarray(dr, float) - e42
    return [round(float(pt), 4), round(float(pt + np.percentile(d, 2.5)), 4), round(float(pt + np.percentile(d, 97.5)), 4), round(float(e42), 4)]
CON = lambda D: (D["comment"] + D["search"]) / 2 - (D["like"] + D["watch"]) / 2

def main():
    t0 = time.time(); chk = {"local_synthetic": LOCAL}
    pull(f"{B}/inputs/analysis_inputs.parquet", W / "inputs.parquet"); pull(f"{B}/freeze/freeze.tsv", W / "freeze.tsv")
    chk["freeze_sha16"] = sha(W / "freeze.tsv")[:16]
    if not LOCAL:
        assert chk["freeze_sha16"] == "6adc19808bb2147b"
        g("cp", f"{B}/freeze/units.txt", str(W / "units.txt")); g("rsync", "-r", f"{B}/base313/", str(W / "base313"))
    for t in NEW: pull(f"{B}/results_amend22/es_{t}_emb.parquet", W / f"es_{t}_emb.parquet", check=False)
    chk["new_emb_sha256"] = {t: sha(W / f"es_{t}_emb.parquet") for t in NEW}
    want = {(t, u): st for t, u, st in (l.split("\t") for l in (W / "freeze.tsv").read_text().splitlines() if l.strip())}
    bal = sorted(set((W / "base313" / "ids_comment.txt").read_text().split()))
    s = pd.read_parquet(W / "inputs.parquet"); s.index = s.index.astype(str); s = s[s[DOMC].notna().all(axis=1)]

    QIDS = None; rows = {t: {} for t in TYPES}
    for un in (W / "units.txt").read_text().split():
        _, t, src = un.split("__"); p = W / f"{un}.npz"; pull(f"{B}/emb/{un}.npz", p)
        z = np.load(p, allow_pickle=True); zq = [str(q) for q in z["qids"]]
        if QIDS is None: QIDS = sorted(zq, key=lambda q: int(q.split("q")[-1]))
        E = z["E"][[zq.index(q) for q in QIDS]]
        for j, u in enumerate(np.asarray(z["ids"]).astype(str)):
            if want.get((t, u)) == src and u not in bal: rows[t][u] = E[:, j, :].reshape(-1)
        if not LOCAL: p.unlink()
    DIM = None
    for t in TYPES:
        ids = (W / "base313" / f"ids_{t}.txt").read_text().split()
        E = np.stack([np.load(W / "base313" / t / f"{q}.npy") for q in QIDS]); DIM = E.shape[2]
        for j, u in enumerate(ids): rows[t][u] = E[:, j, :].reshape(-1)
    for (t, u) in want: assert u in rows[t]
    if not LOCAL: assert DIM == 768 and len(QIDS) == 120
    chk["n_questions"] = len(QIDS); chk["dim_per_question"] = int(DIM)

    # new features of the 313 in the decisive layout
    newrows = {}
    for t in NEW:
        e = pd.read_parquet(W / f"es_{t}_emb.parquet"); e.index = e.index.astype(str)
        eq = sorted([c[:-4] for c in e.columns if c.endswith("_emb")], key=lambda q: int(q.split("q")[-1]))
        assert eq == QIDS, f"{t}: question set/order differs from the decisive features"
        assert set(e.index) == set((W / "base313" / f"ids_{t}.txt").read_text().split()), f"{t}: people differ from the 313"
        A = np.stack([np.stack(e[f"{q}_emb"].map(lambda v: np.asarray(v, np.float64)).to_list()) for q in QIDS], 1)   # n, 120, d
        assert A.shape[1:] == (len(QIDS), DIM), f"{t}: shape {A.shape}"
        A32 = A.astype(np.float32); chk[f"{t}_float32_roundtrip_maxdiff"] = float(np.abs(A32.astype(np.float64) - A).max())
        newrows[t] = {u: A32[j].reshape(-1) for j, u in enumerate(e.index)}
        same = np.mean([np.array_equal(newrows[t][u], rows[t][u]) for u in newrows[t]]); chk[f"{t}_share_313_identical_features"] = round(float(same), 4)
    users = {t: sorted(u for u in rows[t] if u in s.index) for t in TYPES}
    common = sorted(set.intersection(*(set(users[t]) for t in TYPES))); n3 = len(common)
    chk["n_per_type"] = {t: len(users[t]) for t in TYPES}; chk["n_313"] = n3
    if not LOCAL: assert n3 == 313
    for t in NEW: assert all(u in newrows[t] for u in common)
    Zc = ra.demo_matrix(s.loc[common]); rb = ra.boot_idx(n3)
    def score(K, y, ii):
        P = {sd: ra.oof(K, y, sd) for sd in SEEDS + [ra.BSEED]}; yy = y[ii]
        seeds = np.array([ra.partial_r(yy, P[sd][ii], Zc) for sd in SEEDS])
        return dict(seeds=seeds, e42=ra.partial_r(yy, P[ra.BSEED][ii], Zc), draws=ra.boot_partial(yy, P[ra.BSEED][ii], Zc, rb))
    old, new = {}, {}
    for t in TYPES:
        u = users[t]; pos = {x: i for i, x in enumerate(u)}; ii = np.array([pos[x] for x in common]); y = s.loc[u, DOMC].to_numpy(float)
        X = np.stack([rows[t][x] for x in u]).astype(np.float32); old[t] = score(ra.gram(X), y, ii)
        if t in NEW:
            for x in common: X[pos[x]] = newrows[t][x]
            new[t] = score(ra.gram(X), y, ii)
        del X; rows[t] = None
        print(t, "scored", round(time.time() - t0), flush=True)
    # old must reproduce the published overlap set
    if not LOCAL:
        g("cp", f"{B}/results/final/overlap_draws.npz", str(W / "overlap_draws.npz")); assert sha(W / "overlap_draws.npz") == OVERLAP_SHA
        z = np.load(W / "overlap_draws.npz"); dev = {}
        for t in TYPES:
            dev[t] = max(float(np.abs(z[f"{SET_O}|{t}|adj_seeds"] - old[t]["seeds"]).max()), float(np.abs(z[f"{SET_O}|{t}|adj_42"] - old[t]["e42"]).max()),
                         float(np.abs(z[f"{SET_O}|{t}|adj_draws"].astype(float) - old[t]["draws"]).max()))
        chk["old_vs_published_overlap_maxdiff"] = dev
        assert max(dev.values()) < 1e-5, f"old values do not reproduce the published 313 values: {dev}"
    S = lambda d: (d["seeds"].mean(), d["draws"].mean(1), d["e42"].mean())
    res = {"amendment": 22, "n_313": n3, "interval_convention": "point = mean over split seeds 0-19; interval = point + percentiles(draw - seed-42 estimate) over ra.boot_idx(313) (= published overlap draws); 4th value = seed-42 estimate",
           "per_type": {}}
    for t in NEW:
        po, do, eo = S(old[t]); pn, dn, en = S(new[t])
        res["per_type"][t] = {"old_mean_adj_r": ci(po, do, eo), "new_mean_adj_r": ci(pn, dn, en), "new_minus_old": ci(pn - po, dn - do, en - eo),
                              "old_per_trait": dict(zip("NEOAC", old[t]["seeds"].mean(0).round(4).tolist())),
                              "new_per_trait": dict(zip("NEOAC", new[t]["seeds"].mean(0).round(4).tolist())),
                              "new_minus_old_per_trait": {d: ci(new[t]["seeds"].mean(0)[j] - old[t]["seeds"].mean(0)[j], new[t]["draws"][:, j] - old[t]["draws"][:, j],
                                                                new[t]["e42"][j] - old[t]["e42"][j]) for j, d in enumerate("NEOAC")}}
    cur = {t: (new[t] if t in NEW else old[t]) for t in TYPES}
    pt = lambda D, k: {t: S(D[t])[k] for t in TYPES}
    c_new = ci(CON(pt(cur, 0)), CON(pt(cur, 1)), CON(pt(cur, 2))); c_old = ci(CON(pt(old, 0)), CON(pt(old, 1)), CON(pt(old, 2)))
    res["contrast313_rerendered"] = c_new; res["contrast313_published_recomputed"] = c_old; res["contrast313_published"] = [0.126, 0.066, 0.185]
    res["contrast313_new_minus_published"] = ci(CON(pt(cur, 0)) - CON(pt(old, 0)), CON(pt(cur, 1)) - CON(pt(old, 1)), CON(pt(cur, 2)) - CON(pt(old, 2)))
    sign = np.sign(c_old[0])
    if (sign > 0 and c_new[1] > 0) or (sign < 0 and c_new[2] < 0): rd = "excludes zero in the same direction as before: the ranking does not depend on the selection rule"
    elif (sign > 0 and c_new[2] < 0) or (sign < 0 and c_new[1] > 0): rd = "reverses: the contrast excludes zero in the opposite direction (said plainly)"
    else: rd = "includes zero: no evidence for the ranking once all types use the latest ten records"
    res["reading"] = rd
    res["deployment_note"] = ("descriptive: the new search and watch answers come from one self-hosted vLLM deployment (gemma-4-31B-it bf16); the old "
                              "313 answers are those of the decisive set (freeze rule, hosted API where both exist; mixed deployments). new - old therefore "
                              "includes a deployment difference besides the selection rule (SI Table S9: agreement of predictions .92-.97 per trait; "
                              "vLLM - hosted API -0.019 [-0.039, +0.003] beyond age and gender on the 313 comment profiles)")
    res["checks"] = chk; res["seconds"] = round(time.time() - t0)
    out = W / "amendment22.json"; out.write_text(json.dumps(res, indent=1))
    if not LOCAL: g("cp", str(out), f"{B}/results_amend22/scoring/amendment22.json")
    print(json.dumps({k: res[k] for k in ("per_type", "contrast313_rerendered", "contrast313_published_recomputed", "reading", "seconds")}))

if __name__ == "__main__":
    main()

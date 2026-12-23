"""Amendment 7, Part 2: embed the full profiles directly."""
import hashlib, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, ollama
W = Path("/mnt/secure/a7"); X = W / "x"; B = "gs://BUCKET_NAME"; REPO = W / "repo" / "big-5"
def put(p, name):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest(); Path(str(p) + ".sha256").write_text(h)
    for f in (Path(p), Path(str(p) + ".sha256")): subprocess.run(["gcloud", "storage", "cp", "-q", str(f), f"{B}/results_amend7/p2/{name}{'' if f == Path(p) else '.sha256'}"], check=True)
chk = {}
got = W / "max"
if not (got / "profiles_all_consumers_all_data.parquet").exists():
    env = dict(os.environ, PYTHONPATH=str(X / "tools"))
    r = subprocess.run([sys.executable, str(W / "fetch_members.py"), str(X / "tmp"), str(got),
                        r"(profiles_all_consumers_all_data\.parquet|features/all_consumers__all_data__ipip120\.npz)$"],
                       capture_output=True, text=True, cwd=str(X), env=env)
    (X / ".env").unlink(missing_ok=True); shutil.rmtree(X / "tmp", ignore_errors=True)
    chk["fetch_rc"] = r.returncode; chk["fetch_log_tail"] = [l for l in r.stdout.splitlines() if "extracted" in l or "need" in l or "matching" in l]
    if r.returncode != 0: print(r.stderr[-1500:].replace(os.environ.get("HOME", ""), "~")); sys.exit("fetch failed")
chk["env_removed"] = not (X / ".env").exists()
prof = pd.read_parquet(got / "profiles_all_consumers_all_data.parquet"); prof.index = prof.index.astype(str)
chk["n_profiles"] = len(prof); chk["columns"] = list(prof.columns)
sys.path[:0] = [str(REPO / "lib" / "utils"), str(REPO / "src" / "prepare")]
from build_prompts import build_prompt
from prompt_builder import load_scaffolding
REC = {"intro", "search_activity", "youtube_watches", "youtube_likes", "tiktok_comments", "ig_comments", "amazon_orders", "tiktok_shop_orders", "email_transactions"}
blank = [c for c in prof.columns if c not in REC]
chk["blanked_for_five"] = blank
# household fields actually rendered
if "household" in prof.columns:
    sc = load_scaffolding("de"); labels = {k: v for k, v in sc.items() if isinstance(v, str) and ("label" in k or "household" in k) and len(v) > 3}
    hh = prof["household"].fillna("").astype(str)
    chk["household_nonempty"] = int((hh.str.strip() != "").sum())
    chk["household_label_counts"] = {k: int(hh.str.contains(v.split("{")[0].strip()[:40], regex=False).sum()) for k, v in labels.items() if v.split("{")[0].strip()}
def full_text(row): return build_prompt(row)
def five_text(row):
    r = row.copy()
    for c in blank: r[c] = None
    return build_prompt(r)
def chunks(t, L=4000):
    out, cur = [], ""
    for line in t.split("\n"):
        while len(line) > L: out.append(line[:L]); line = line[L:]
        if len(cur) + len(line) + 1 > L and cur: out.append(cur); cur = ""
        cur = cur + "\n" + line if cur else line
    if cur: out.append(cur)
    return out
def emb1(text):
    for a in range(5):
        try: return ollama.embed(model="qwen3-embedding:8b", input=text, dimensions=768)["embeddings"][0]
        except Exception:
            if a == 4: raise
            time.sleep(2 ** a)
ids = list(prof.index)
BLK = 300
def gls(*a): return subprocess.run(["gcloud", "storage", *a], capture_output=True, text=True).stdout
have = set(l.rsplit("/", 1)[-1] for l in gls("ls", f"{B}/results_amend7/p2/blocks/").split())
VERS = sys.argv[1:] or ["full", "five"]
for name, fn in [(v, {"full": full_text, "five": five_text}[v]) for v in VERS]:
    t0 = time.time(); stats = []
    for k in range(0, len(ids), BLK):
        bn = f"{name}_{k // BLK:03d}.npz"
        if bn in have: continue
        sub = ids[k:k + BLK]; texts = [fn(prof.loc[u]) for u in sub]; parts = [chunks(t) for t in texts]
        flat = [c for p_ in parts for c in p_]
        with ThreadPoolExecutor(6) as ex: V = np.asarray(list(ex.map(emb1, flat)), dtype=np.float64)
        E = np.zeros((len(sub), 768)); m = 0
        for i_, p_ in enumerate(parts):
            w = np.array([len(c) for c in p_], float); E[i_] = (V[m:m + len(p_)] * w[:, None]).sum(0) / w.sum(); m += len(p_)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        nch = [len(p_) for p_ in parts]; L = [len(t) for t in texts]
        bp = W / bn; np.savez(bp, ids=np.array(sub), E=E.astype(np.float32), nch=np.array(nch), L=np.array(L))
        subprocess.run(["gcloud", "storage", "cp", "-q", str(bp), f"{B}/results_amend7/p2/blocks/{bn}"], check=True)
        print(name, k + len(sub), "/", len(ids), round(time.time() - t0), "s", flush=True); del texts, parts, flat, V
    # assemble the version from all blocks
    subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/results_amend7/p2/blocks/{name}_*.npz", str(W)], check=True)
    Z = [np.load(W / f"{name}_{k // BLK:03d}.npz") for k in range(0, len(ids), BLK)]
    E = np.concatenate([z_["E"] for z_ in Z]); nch = np.concatenate([z_["nch"] for z_ in Z]); L = np.concatenate([z_["L"] for z_ in Z])
    assert [str(x) for z_ in Z for x in z_["ids"]] == ids
    chk[name] = {"chars_median": int(np.median(L)), "chars_max": int(L.max()), "chunks_total": int(nch.sum()),
                 "share_more_than_one_chunk": round(float((nch > 1).mean()), 4), "chunks_max": int(nch.max())}
    p = W / f"emb_{name}.npz"; np.savez(p, ids=np.array(ids), E=E.astype(np.float32)); put(p, f"emb_{name}.npz")
    print(name, chk[name], flush=True)
# llm_features.npz was uploaded separately (results_amend7/p2/llm_features.npz, sha 200e0c7b...)
cn = "checks_" + "_".join(VERS) + ".json"; (W / cn).write_text(json.dumps(chk, indent=1)); put(W / cn, cn)
subprocess.run(["gcloud", "storage", "cp", "-q", str(W / cn), f"{B}/results_amend7/p2/DONE_" + "_".join(VERS)])
print(json.dumps({k: v for k, v in chk.items() if k not in ("columns",)}))

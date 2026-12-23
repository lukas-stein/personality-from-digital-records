"""Freeze list: per type, everyone with all 120 answers complete, and whose answers are used."""
import glob, pandas as pd
from pathlib import Path
H = Path.home(); TYPES = ["search", "comment", "like", "purchase", "watch"]
bal = set(Path("/mnt/secure/profiles/order_comment_stage1_balanced.txt").read_text().split())
def complete(paths):
    out = set()
    for p in paths:
        if not Path(p).exists(): continue
        d = pd.read_parquet(p); d.index = d.index.astype(str); d = d[[c for c in d.columns if c.endswith("_res")]]
        if d.shape[1] != 120: continue
        ok = d.notna().all(axis=1) & d.astype(str).apply(lambda c: c.str.strip() != "").all(axis=1)
        out |= set(d.index[ok])
    return out - bal
rows, n = [], {}
for t in TYPES:
    gem = complete([H / f"run/responses/typealone10__ablation_only_{t}__ipip120.parquet"])
    vll = complete([p for p in glob.glob(str(H / f"run/responses_vllm*/*/typealone10__ablation_only_{t}__ipip120_vllm.parquet")) if ".tmp/" not in p and ".prev/" not in p]) - gem
    rows += [f"{t}\t{i}\tgem" for i in sorted(gem)] + [f"{t}\t{i}\tvll" for i in sorted(vll)]; n[t] = {"gem": len(gem), "vll": len(vll)}
Path("/mnt/secure/freeze.tsv").write_text("\n".join(rows) + "\n"); print(n)

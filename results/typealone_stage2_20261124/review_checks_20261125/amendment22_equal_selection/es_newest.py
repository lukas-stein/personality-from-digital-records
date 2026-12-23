"""Newest-first check: the ten rendered records equal the ten newest in the window."""
import sys, re, json, importlib.util
from pathlib import Path
import pandas as pd
H = Path.home() / "big-5"; sys.path[:0] = [str(H / "lib" / "utils"), str(H / "src" / "prepare")]
import cohorts
spec = importlib.util.spec_from_file_location("b02", H / "src/prepare/02_build_profiles.py"); b02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b02)
NUM = re.compile(r"^\s*\d+[\.\)]\s*")
def lines(s): return [NUM.sub("", l).strip() for l in (s or "").split("\n") if l.strip()]
d = pd.Timestamp("2026-08-20T14:12:08"); cut = d - pd.Timedelta(days=cohorts.load_config()["window_days"])
bal = open("/mnt/secure/es/ids313.txt").read().split()
full = pd.read_parquet("/mnt/secure/es/src.parquet", columns=["user_id", "search_activity", "youtube_watches"]); full = full.set_index("user_id") if "user_id" in full.columns else full; full.index = full.index.astype(str)
res = {}
for t, sec, key in [("search", "search_activity", "query"), ("watch", "youtube_watches", "video_title")]:
    nw = pd.read_parquet(f"/mnt/secure/es/typealone_es_{t}.parquet"); nw.index = nw.index.astype(str)
    tf = cohorts.TIME_FIELD.get(sec); ok = 0; fewer_avail = 0
    for u in bal:
        its = []
        for it in b02._as_list(full.at[u, sec]):
            if not isinstance(it, dict): continue
            ts = b02._to_naive_dt(it.get(tf))
            if ts is not None and cut.to_pydatetime() <= ts <= d.to_pydatetime(): its.append((ts, it))
        its = [it for _, it in sorted(its, key=lambda x: x[0], reverse=True)]
        fewer_avail += len(its) < 10
        want = [str(it.get(key) or it.get("channel_name") or "").strip() for it in its[:10]]
        got = lines(nw.at[u, sec])[2:]
        ok += int(len(got) == 10 and len(want) == 10 and all(w and w in g for w, g in zip(want, got)))
    res[t] = {"n": len(bal), "newest_ten_match": ok, "fewer_than_10_in_window": fewer_avail}
print(json.dumps(res))

"""Amendment 14: outright placement on the full profiles of the main analysis."""
import json, os, re, subprocess, sys, time, threading, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
HERE = Path.home() / "big-5"; sys.path[:0] = [str(HERE / "lib" / "utils"), str(HERE / "src" / "prepare")]
from build_prompts import build_prompt
QUESTION = ("Schätzen Sie diese Person auf jedem der fünf folgenden Persönlichkeitsmerkmale ein, auf einer Skala von 0 bis 100 "
            "im Vergleich zu Erwachsenen im Allgemeinen (50 = durchschnittlich).\n"
            "Offenheit: Neugier, Fantasie und Interesse an Ideen, Kunst und neuen Erfahrungen.\n"
            "Gewissenhaftigkeit: Ordnung, Sorgfalt und Selbstdisziplin.\n"
            "Extraversion: Geselligkeit, Durchsetzungsvermögen und Energie im Umgang mit anderen.\n"
            "Verträglichkeit: Wärme, Kooperationsbereitschaft und Rücksicht auf andere.\n"
            "Neurotizismus: Neigung zu negativen Gefühlen wie Ängstlichkeit, Sorge und Traurigkeit.\n"
            "Antworten Sie ausschließlich in genau dieser Form: O=<Zahl>; C=<Zahl>; E=<Zahl>; A=<Zahl>; N=<Zahl>")
PAT = {k: re.compile(rf"\b{k}\s*=\s*(\d{{1,3}})") for k in "OCEAN"}
URL = "http://127.0.0.1:8000/v1/chat/completions"; MODEL = "google/gemma-4-31B-it"
B = "gs://BUCKET_NAME/results_amend14"
TEST = int(sys.argv[sys.argv.index("--test") + 1]) if "--test" in sys.argv else 0
CONC = int(os.getenv("CONC", "32"))
W = Path("/mnt/secure/fp"); OUT = W / "out"; OUT.mkdir(parents=True, exist_ok=True)
def parse(text):
    v = {}
    for k, p in PAT.items():
        m = p.findall(text or "")
        if len(m) != 1 or not 0 <= int(m[0]) <= 100: return None
        v[k] = int(m[0])
    return v
def ask(sysmsg):
    body = {"model": MODEL, "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": QUESTION}],
            "temperature": 0.5, "max_tokens": 2500, "chat_template_kwargs": {"enable_thinking": True}}
    for a in range(5):
        try:
            r = requests.post(URL, json=body, timeout=1800)
            if r.status_code == 400 and "context" in r.text.lower(): return "", {"nofit": True}
            r.raise_for_status(); d = r.json(); ch = d["choices"][0]; m = ch["message"]
            return m.get("content") or "", {"in_tok": d["usage"]["prompt_tokens"], "out_tok": d["usage"]["completion_tokens"],
                                             "finish": ch.get("finish_reason"), "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or "")}
        except Exception:
            time.sleep(5 * (a + 1))
    return "", {"error": True}
def push(path):
    h = hashlib.sha256(path.read_bytes()).hexdigest(); Path(str(path) + ".sha256").write_text(h)
    for f in (path, Path(str(path) + ".sha256")): subprocess.run(["gcloud", "storage", "cp", "-q", str(f), f"{B}/{f.name}"], capture_output=True)
prof = pd.read_parquet(W / "max" / "profiles_all_consumers_all_data.parquet"); prof.index = prof.index.astype(str)
ids = sorted(prof.index)
if TEST: ids = ids[:TEST]
path = OUT / "placement_full.parquet"   # the test answers are part of the run (as in Amendment 12)
if not path.exists(): subprocess.run(["gcloud", "storage", "cp", "-q", f"{B}/{path.name}", str(path)], capture_output=True)
done = pd.read_parquet(path) if path.exists() else None
todo = [u for u in ids if done is None or u not in done.index]
rows = {}; lock = threading.Lock(); t0 = time.time()
def work(u):
    sysmsg = build_prompt(prof.loc[u]); tries = 0; v = None; meta = {}; text = ""
    while tries < 2 and v is None:
        tries += 1; text, meta = ask(sysmsg); v = parse(text)
        if meta.get("nofit"): break
    r = {"raw": text[:500], **(v or {k: None for k in "OCEAN"}), "tries": tries, "ok": v is not None, "nofit": bool(meta.get("nofit")),
         "chars": len(sysmsg), **{k: meta.get(k) for k in ("in_tok", "out_tok", "finish", "reasoning_chars", "error")}}
    with lock:
        rows[u] = r
        if len(rows) % 100 == 0:
            df = pd.concat([x for x in (done, pd.DataFrame.from_dict(rows, orient="index")) if x is not None]); df.index.name = "user_id"; df.to_parquet(path); push(path)
            print(json.dumps({"n": len(df), "ok": int(df["ok"].sum()), "nofit": int(df["nofit"].sum()), "elapsed_s": round(time.time() - t0),
                              "rate_per_min": round(len(rows) / max(1, time.time() - t0) * 60, 2)}), flush=True)
with ThreadPoolExecutor(CONC) as ex: list(ex.map(work, todo))
df = pd.concat([x for x in (done, pd.DataFrame.from_dict(rows, orient="index")) if x is not None]); df.index.name = "user_id"; df.to_parquet(path); push(path)
s = {"n": len(df), "expected": len(ids), "ok": int(df["ok"].sum()), "nofit": int(df["nofit"].sum()), "errors": int(df["error"].notna().sum()) if "error" in df else 0,
     "retries_used": int((df["tries"] > 1).sum()), "median_in_tok": float(pd.to_numeric(df["in_tok"]).median()), "max_in_tok": float(pd.to_numeric(df["in_tok"]).max()),
     "median_out_tok": float(pd.to_numeric(df["out_tok"]).median()), "elapsed_s": round(time.time() - t0), "rate_per_min": round(len(todo) / max(1, time.time() - t0) * 60, 2)}
(OUT / ("stats_test.json" if TEST else "stats.json")).write_text(json.dumps(s)); push(OUT / ("stats_test.json" if TEST else "stats.json"))
print(json.dumps(s)); print("TEST_DONE" if TEST else "ALL_DONE", flush=True)

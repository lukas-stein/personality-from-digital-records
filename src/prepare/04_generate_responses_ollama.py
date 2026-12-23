"""Step 4: Generate LLM responses for each variant, served by a local Ollama."""

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ollama
import pandas as pd
from tqdm import tqdm

THIS_FILE = Path(__file__).resolve()
# config.py and cohorts.py live in src/prepare/, build_prompts.py in lib/utils/.
_prepare_dirs = [p for p in THIS_FILE.parents if (p / "config.py").exists()]
if not _prepare_dirs:
    raise SystemExit("config.py not found above this file — run it from inside the repo.")
PREPARE_DIR = _prepare_dirs[0]
PROJECT_ROOT = PREPARE_DIR.parent.parent
LIB_UTILS_DIR = PROJECT_ROOT / "lib" / "utils"
for _path in (str(LIB_UTILS_DIR), str(PREPARE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from build_prompts import build_prompt
from cohorts import profiles_path, run_slug
from config import (
    RESPONSES_DIR,
    DEFAULT_QUESTION_SET, QUESTION_SETS,
    DEFAULT_RESPONSE_MODE, RESPONSE_MODES,
    missing_answers, parse_batch_response, render_question_prompt,
    load_question_set, load_response_mode, load_variants, load_env,
)

load_env()
SAVE_EVERY = 5  # checkpoint parquet after this many users

# Which weights a tag carries is part of the tag itself with Ollama — the quantization is baked
# into what was pulled (`gemma4:26b-it-q4_K_M`), so there is no separate knob for it.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:26b")

# Reasoning models (gpt-oss) think before they answer, and Ollama counts those tokens against
# num_predict.
_THINK = os.getenv("OLLAMA_THINK")
OLLAMA_THINK = {"true": True, "false": False}.get(_THINK.lower(), _THINK) if _THINK else None

# An answer is one paragraph.
MAX_TOKENS = 300

# Whole-request budget in seconds.
REQUEST_TIMEOUT = 120.0

# Retries per batch after the first attempt, unless the response mode asks for more (direct
# scoring does, see config.RESPONSE_MODES).
MAX_RETRIES = 2
MAX_BACKOFF = 8

# Ollama truncates a prompt that does not fit the context window instead of refusing it, and it
# does so silently — the run would then quietly compare variants on profiles that were cut off.
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# German text, tokenizers of the SentencePiece family: close enough to tell a
# 500-token prompt from a 30k-token one, which is all the warning needs.
CHARS_PER_TOKEN = 3.5

# Requests in flight per host.
CONCURRENCY = 4

# Loading a model of this size costs more than a whole batch of answers, so it stays resident
# between batches rather than being unloaded after the default five idle minutes.
KEEP_ALIVE = "30m"

# Thresholds for spotting a repetition loop.
DEGENERATE_MIN_WORDS = 40
DEGENERATE_MAX_RUN = 6
DEGENERATE_MIN_UNIQUE_RATIO = 0.35

OLLAMA_HOSTS = (
    os.getenv("OLLAMA_HOSTS")
    or os.getenv("OLLAMA_HOST")
    or "http://127.0.0.1:11434"
)


class DegenerateResponse(Exception):
    """The model looped instead of answering. Retryable: same prompt, new sample."""


def looks_degenerate(text: str | None) -> bool:
    """Whether a response is a repetition loop rather than an answer."""
    if not text or not text.strip():
        return True

    words = text.split()
    if len(words) < DEGENERATE_MIN_WORDS:
        return False

    longest_run = run = 1
    for previous, current in zip(words, words[1:]):
        run = run + 1 if current == previous else 1
        longest_run = max(longest_run, run)
    if longest_run >= DEGENERATE_MAX_RUN:
        return True

    return len(set(words)) / len(words) < DEGENERATE_MIN_UNIQUE_RATIO


def merge_and_save_responses(results: list, out_path, existing_df: pd.DataFrame | None) -> pd.DataFrame:
    """Pivot batch results to wide format, merge with existing, write parquet."""
    if not results:
        return existing_df if existing_df is not None else pd.DataFrame()

    results_df = pd.DataFrame(results)
    new_responses = results_df.pivot(index="user_id", columns="q_id", values="response")
    new_responses.columns = [f"{c}_res" for c in new_responses.columns]
    new_responses.index.name = "user_id"

    if existing_df is not None and len(existing_df) > 0:
        combined = new_responses.combine_first(existing_df)
        # combine_first sorts both axes; restore the file's own order so a
        # checkpoint does not silently reshuffle users or columns.
        columns = list(existing_df.columns) + [
            c for c in new_responses.columns if c not in existing_df.columns
        ]
        index = list(existing_df.index) + [
            i for i in new_responses.index if i not in existing_df.index
        ]
        combined = combined.reindex(index=index, columns=columns)
        combined.index.name = "user_id"
    else:
        combined = new_responses

    combined.to_parquet(out_path)
    return combined


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, default=None,
                        help="Comma-separated variant names (default: all variants)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of users (for testing)")
    parser.add_argument("--cohort", type=str, required=True,
                        help="Cohort from cohorts.yaml — selects the profiles to prompt with")
    parser.add_argument("--questions", type=str, default=DEFAULT_QUESTION_SET,
                        choices=sorted(QUESTION_SETS),
                        help=f"Which question set to put to the model (default: "
                             f"{DEFAULT_QUESTION_SET}). Anything other than the default "
                             f"is named in the output file, because answers to different "
                             f"questions must not merge into one.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Questions per prompt (default: the set's own — 1 for "
                             "b5_15, 5 for ipip120). Each batch takes one question per "
                             "Big Five domain. Token and time budgets scale with it.")
    parser.add_argument("--mode", type=str, default=DEFAULT_RESPONSE_MODE,
                        choices=sorted(RESPONSE_MODES),
                        help=f"How the model answers (default: {DEFAULT_RESPONSE_MODE}). "
                             f"'direct' asks for one digit 1-5 per statement instead of "
                             f"a paragraph and writes its own output file.")
    parser.add_argument("--hosts", type=str, default=OLLAMA_HOSTS,
                        help="Ollama base URL. Several may be given comma-separated, but "
                             "only do that when they serve the identical model tag.")
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT,
                        help=f"Seconds to wait per question in a request (default: "
                             f"{REQUEST_TIMEOUT:g}, so a batch of five waits five times "
                             f"as long). Widened on each retry, so a merely busy host is "
                             f"not retried away.")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help=f"Cap on generated tokens per question, multiplied by the batch "
                             f"size (default: {MAX_TOKENS} for paragraphs, which need ~110; "
                             f"the mode's own for direct scores, where a digit needs ~5).")
    parser.add_argument("--retries", type=int, default=None,
                        help=f"Retries per batch after the first attempt (default: "
                             f"{MAX_RETRIES}; the mode's own for direct scores, which need "
                             f"more to escape the model's repetition loop).")
    parser.add_argument("--save-raw", action="store_true",
                        help="Also log the untouched model output of every attempt, failed "
                             "ones included, to {slug}_raw.csv. For inspecting what the model "
                             "actually writes; the responses file is unaffected.")
    parser.add_argument("--num-ctx", type=int, default=NUM_CTX,
                        help=f"Context window in tokens (default: {NUM_CTX}). A prompt that "
                             f"exceeds it is silently truncated by Ollama, so it must fit "
                             f"the cohort's rendered profiles.")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY,
                        help=f"Requests in flight per host (default: {CONCURRENCY}). Match "
                             f"it to OLLAMA_NUM_PARALLEL on the server.")
    return parser.parse_args()


def parse_hosts(hosts: str) -> list[str]:
    return [h.strip().rstrip("/") for h in hosts.split(",") if h.strip()]


def field(obj, name):
    """Read one field of an Ollama response, whichever shape the client returns."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def response_text(resp) -> str | None:
    return field(field(resp, "message"), "content")


def build_clients(hosts: list[str], timeout: float, max_retries: int) -> dict:
    """One client per (host, attempt), because the timeout is baked into it."""
    return {
        (host, attempt): ollama.Client(host=host, timeout=timeout * min(attempt + 1, 3))
        for host in hosts
        for attempt in range(max_retries + 1)
    }


def installed_models(client) -> set[str]:
    """Model tags a host has pulled, or an empty set when it does not say."""
    listing = client.list()
    models = field(listing, "models") or []
    return {field(m, "model") or field(m, "name") for m in models} - {None}


def check_hosts(clients: dict, hosts: list[str], model: str) -> bool:
    """Fail before the first batch rather than after 15k identical errors."""
    ok = True
    for host in hosts:
        try:
            tags = installed_models(clients[(host, 0)])
        except Exception as e:
            print(f"ERROR: {host} is not reachable ({type(e).__name__}: {e})")
            ok = False
            continue
        # An empty listing means the host answered but told us nothing useful;
        # that is not evidence the model is missing.
        if tags and model not in tags:
            print(f"ERROR: {host} does not have '{model}'. Pull it there:")
            print(f"       ollama pull {model}")
            ok = False
    return ok


def prompt_token_estimate(profiles_df: pd.DataFrame) -> pd.Series:
    """Rough token count of the rendered profiles, for the context-window check."""
    return profiles_df.apply(lambda row: len(build_prompt(row)), axis=1) / CHARS_PER_TOKEN


def main():
    args = parse_args()
    RESPONSES_DIR.mkdir(parents=True, exist_ok=True)

    question_set = load_question_set(args.questions)
    response_mode = load_response_mode(args.mode)
    question_batches = question_set.batches(args.batch_size)
    batch_size = max(len(b) for b in question_batches)

    repeated = question_set.repeated_domain_batches(question_batches)
    if repeated:
        print(f"  WARNING: {len(repeated)} batch(es) ask one domain twice — the domains "
              f"hold unequal numbers of questions, so the last batches double up.")

    variants = load_variants()
    if args.variants:
        selected = args.variants.split(",")
        variants = {k: v for k, v in variants.items() if k in selected}

    if not variants:
        print("No variants selected.")
        return

    hosts = parse_hosts(args.hosts)
    if not hosts:
        print("ERROR: --hosts is empty.")
        return
    # Round-robin across requests, shared by every worker thread.
    next_host = itertools.count()
    # Explicit flag, else the mode's own, else the default; `is None` because 0
    # is a legitimate choice.
    max_retries = next(
        r for r in (args.retries, response_mode.retries, MAX_RETRIES) if r is not None
    )
    # Budgets are per question, so a batch gets a proportionally larger share rather than five
    # answers competing for one answer's room.
    max_tokens_per_question = (
        args.max_tokens or response_mode.max_tokens_per_question or MAX_TOKENS
    )
    max_tokens_per_request = max_tokens_per_question * batch_size
    clients = build_clients(hosts, args.timeout * batch_size, max_retries)

    print(f"Model: {OLLAMA_MODEL}"
          + (f" (think={OLLAMA_THINK})" if OLLAMA_THINK is not None else ""))
    print(f"Questions: {question_set.name} — {len(question_set.ids)} questions in "
          f"{len(question_batches)} request(s) per user"
          + (f", {batch_size} per prompt" if batch_size > 1 else ", one per prompt"))
    print(f"Mode: {response_mode.name}"
          + (" — one digit 1-5 per statement, no prose" if not response_mode.free_text else ""))
    if len(hosts) == 1:
        print(f"Host: {hosts[0]}")
    else:
        print(f"Hosts: {', '.join(hosts)} (round-robin)")
    if not check_hosts(clients, hosts, OLLAMA_MODEL):
        return

    workers = args.concurrency * len(hosts)
    print(f"Limits: num_predict={max_tokens_per_request}, num_ctx={args.num_ctx}, "
          f"up to {max_retries} retries, "
          f"timeout={args.timeout * batch_size:g}s (x2, x3 on retries), "
          f"{workers} requests in flight"
          + (f" — {max_tokens_per_question}/{args.timeout:g}s per question x {batch_size}"
             if batch_size > 1 else ""))

    for variant_name, variant_def in variants.items():
        print(f"\n{'='*60}")
        print(f"Variant: {variant_name} — {variant_def.get('description', '')}")
        print(f"{'='*60}")

        # The variant's profiles already contain only its own sections.
        path = profiles_path(args.cohort, variant_def.get("profiles", variant_name))
        if not path.exists():
            print(f"  Skipping: {path.name} not found. Run "
                  f"02_build_profiles.py --cohort {args.cohort} first.")
            continue

        profiles_df = pd.read_parquet(path)
        profiles_df.index = profiles_df.index.astype(str)
        print(f"  Profiles: {len(profiles_df)} users, "
              f"{len(profiles_df.columns)} sections")

        # num_ctx has to hold the profile, the questions and the answers at once.
        estimate = prompt_token_estimate(profiles_df) + max_tokens_per_request
        print(f"  Prompt size: ~{int(estimate.median())} tokens median, "
              f"~{int(estimate.max())} max (estimated, including {max_tokens_per_request} "
              f"tokens of answer)")
        if estimate.max() > 0.9 * args.num_ctx:
            # Truncation is silent, so this is the only warning there will be.
            needed = int(estimate.max() * 1.2)
            print(f"  WARNING: prompts approach or exceed num_ctx={args.num_ctx} and "
                  f"would be truncated from the front. Re-run with "
                  f"--num-ctx {needed} (or a smaller cohort budget).")

        # Responses depend on the cohort too: it sets how many items the prompt
        # showed, so the same user and variant answer differently per cohort.
        slug = run_slug(args.cohort, variant_name, question_set.slug, response_mode.slug)
        out_path = RESPONSES_DIR / f"{slug}.parquet"

        # Determine which users still need responses
        all_user_ids = sorted(profiles_df.index.tolist())

        existing_df = None
        if out_path.exists():
            existing_df = pd.read_parquet(out_path)
            existing_df.index = existing_df.index.astype(str)
            print(f"  Existing responses: {len(existing_df)} users")

        # A batch is put to the model as a whole, so one gap in it re-asks all of its questions.
        todo = {}
        for uid in all_user_ids:
            missing = missing_answers(existing_df, uid, question_set.ids)
            if missing:
                todo[uid] = [b for b in question_batches if not missing.isdisjoint(b)]

        todo_ids = [uid for uid in all_user_ids if uid in todo]
        # --limit applies to the outstanding users, not to the cohort.
        if args.limit:
            todo_ids = todo_ids[:args.limit]
            todo = {uid: todo[uid] for uid in todo_ids}

        if not todo_ids:
            print("  All users already have complete responses. Skipping.")
            continue

        fresh = sum(
            1 for uid in todo_ids
            if existing_df is None or uid not in existing_df.index
        )
        n_requests = sum(len(batches) for batches in todo.values())
        gap_note = f", {len(todo_ids) - fresh} with gaps to fill" if fresh < len(todo_ids) else ""
        print(f"  Users to process: {len(todo_ids)} ({fresh} new{gap_note}) — "
              f"{n_requests} requests (checkpoint every {SAVE_EVERY} users)")

        error_log = []
        host_log = []
        raw_log = []  # filled only with --save-raw

        def ask_batch(uid: str, batch: list) -> list:
            """Put one batch of questions to the model; one record per question back."""
            row = profiles_df.loc[uid]
            # No include/exclude: step 02 already reduced the file to this
            # variant's sections, so everything present belongs in the prompt.
            system_prompt = build_prompt(row)
            user_message = render_question_prompt(question_set, batch, response_mode)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ]
            assigned = next(next_host)
            for attempt in range(max_retries + 1):
                # A retry moves to the next host, so one being stuck behind a
                # long queue does not cost the request.
                host = hosts[(assigned + attempt) % len(hosts)]
                text = None  # what came back on this attempt, for the error log
                try:
                    resp = clients[(host, attempt)].chat(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        options={
                            "temperature": 0.5,
                            "num_predict": max_tokens_per_question * len(batch),
                            "num_ctx": args.num_ctx,
                        },
                        keep_alive=KEEP_ALIVE,
                        **({"think": OLLAMA_THINK} if OLLAMA_THINK is not None else {}),
                    )
                    text = response_text(resp)
                    if args.save_raw:
                        # Before any judgement, so rejected attempts are in too.
                        thinking = field(field(resp, "message"), "thinking")
                        raw_log.append({
                            "user_id": uid, "q_ids": " ".join(batch), "attempt": attempt,
                            "host": host, "done_reason": field(resp, "done_reason"),
                            "eval_count": field(resp, "eval_count"),
                            "thinking_chars": len(thinking or ""),
                            "raw": text,
                        })
                    # Hitting the cap is itself a symptom for prose.
                    done_reason = field(resp, "done_reason")
                    if done_reason == "length" and response_mode.free_text:
                        raise DegenerateResponse(
                            f"truncated at {max_tokens_per_question * len(batch)} tokens "
                            f"(done_reason=length)"
                        )
                    # Split first, then judge each answer on its own.
                    answers = parse_batch_response(text, batch, response_mode)
                    if response_mode.free_text:
                        degenerate = [q for q, a in answers.items() if looks_degenerate(a)]
                        if degenerate:
                            raise DegenerateResponse(f"repetition loop in {degenerate}")
                    return [
                        {"user_id": uid, "q_id": q_id, "response": answers[q_id], "host": host}
                        for q_id in batch
                    ]
                except Exception as e:
                    # Temperature is non-zero, so retrying the identical prompt
                    # draws a different sample — that is what breaks the loop.
                    if attempt == max_retries:
                        # The class name carries the failure mode: an httpx
                        # timeout says almost nothing in its message alone.
                        error_log.extend(
                            {
                                "user_id": uid,
                                "q_id": q_id,
                                "host": host,
                                "error": f"{type(e).__name__}: {e}",
                                # The start of the raw answer: "unparseable"
                                # says that it failed, only the text says why.
                                "raw": (text or "")[:200],
                            }
                            for q_id in batch
                        )
                        return [
                            {"user_id": uid, "q_id": q_id, "response": None, "host": None}
                            for q_id in batch
                        ]
                    time.sleep(min(2 ** attempt, MAX_BACKOFF))

        n_batches = (len(todo_ids) + SAVE_EVERY - 1) // SAVE_EVERY
        for batch_idx in range(n_batches):
            batch_ids = todo_ids[batch_idx * SAVE_EVERY : (batch_idx + 1) * SAVE_EVERY]
            tasks = [
                (uid, question_batch)
                for uid in batch_ids
                for question_batch in todo[uid]
            ]
            print(
                f"  Batch {batch_idx + 1}/{n_batches}: "
                f"{len(batch_ids)} users ({len(tasks)} requests)"
            )

            batch_results = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_task = {
                    executor.submit(ask_batch, uid, question_batch): (uid, question_batch)
                    for uid, question_batch in tasks
                }
                desc = f"  {variant_name} [{batch_idx + 1}/{n_batches}]"
                for future in tqdm(as_completed(future_to_task), total=len(future_to_task), desc=desc):
                    batch_results.extend(future.result())

            host_log.extend(
                {"user_id": r["user_id"], "q_id": r["q_id"], "host": r.get("host")}
                for r in batch_results
            )
            existing_df = merge_and_save_responses(batch_results, out_path, existing_df)
            print(f"  Checkpoint saved: {out_path} ({len(existing_df)} users)")

        print(f"  Done: {out_path} ({len(existing_df)} users)")

        # Which host answered is a property of the run, not of the model, so it stays beside the
        # responses — enough to test afterwards whether it made a difference.
        if host_log:
            log_df = pd.DataFrame(host_log)
            log_df.to_csv(RESPONSES_DIR / f"{slug}_hosts.csv", index=False)
            counts = log_df["host"].fillna("unknown").value_counts()
            print("  Served by: " + ", ".join(f"{h} {n}" for h, n in counts.items()))

        if raw_log:
            # Appended, not replaced: a gap-filling pass adds its attempts to
            # the ones already logged instead of erasing the evidence.
            raw_path = RESPONSES_DIR / f"{slug}_raw.csv"
            pd.DataFrame(raw_log).to_csv(raw_path, mode="a", index=False,
                                         header=not raw_path.exists())
            print(f"  Raw model output of {len(raw_log)} attempts appended to {raw_path.name}")

        errors_path = RESPONSES_DIR / f"{slug}_errors.csv"
        if error_log:
            errors_df = pd.DataFrame(error_log)
            # Separated because they call for different responses.
            n_loops = int(errors_df["error"].str.contains("repetition loop|truncated at").sum())
            n_timeouts = int(errors_df["error"].str.contains("imeout|imed out").sum())
            # A third symptom once questions are batched.
            n_unparsed = int(errors_df["error"].str.contains(
                "missing answers|no numbered answers|appears twice|empty answer|not a score").sum())
            print(f"  {len(errors_df)} questions failed after all retries "
                  f"({n_loops} repetition loops, {n_timeouts} timeouts, "
                  f"{n_unparsed} unparseable batches)")
            print(f"  Re-run the same command to retry them — a user is only "
                  f"skipped once every question has an answer.")
            errors_df.to_csv(errors_path, index=False)
        elif errors_path.exists():
            # The gaps this file described have since been filled; leaving it
            # would report failures that no longer exist.
            errors_path.unlink()
            print(f"  Removed stale {errors_path.name} — no failures left.")


if __name__ == "__main__":
    main()

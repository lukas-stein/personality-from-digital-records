"""Step 5: Embed LLM response texts using Ollama (qwen3-embedding:8b)."""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import ollama
import pandas as pd
from tqdm import tqdm

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]
LIB_UTILS_DIR = PROJECT_ROOT / "lib" / "utils"
if str(LIB_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_UTILS_DIR))

from cohorts import run_slug
from config import (
    RESPONSES_DIR, EMBEDDINGS_DIR,
    DEFAULT_QUESTION_SET, QUESTION_SETS,
    load_question_set, load_variants, load_env,
)

load_env()

OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:8b")
OLLAMA_EMBED_DIMENSIONS = int(os.getenv("OLLAMA_EMBED_DIMENSIONS", "768"))


def embed_texts(
    texts: List[str],
    model: str = OLLAMA_EMBED_MODEL,
    dimensions: int = OLLAMA_EMBED_DIMENSIONS,
    max_retries: int = 2,
    verbose: bool = True,
) -> List[Optional[List[float]]]:
    """Embed a list of texts via ollama.embed(), one at a time with retries."""
    results: List[Optional[List[float]]] = []
    pbar = tqdm(texts, desc="  Embedding", disable=not verbose)
    for text in pbar:
        emb = None
        for attempt in range(max_retries + 1):
            try:
                resp = ollama.embed(model=model, input=text, dimensions=dimensions)
                emb = resp["embeddings"][0]
                break
            except Exception as e:
                if attempt == max_retries:
                    if verbose:
                        print(f"\n  Failed to embed text after {max_retries + 1} attempts: {e}")
                else:
                    time.sleep(2 ** attempt)
        results.append(emb)
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, default=None,
                        help="Comma-separated variant names (default: all with responses)")
    parser.add_argument("--cohort", type=str, required=True,
                        help="Cohort from cohorts.yaml — responses and embeddings are "
                             "named per cohort")
    parser.add_argument("--questions", type=str, default=DEFAULT_QUESTION_SET,
                        choices=sorted(QUESTION_SETS),
                        help=f"Question set the responses were generated with (default: "
                             f"{DEFAULT_QUESTION_SET}). Selects both the file to read and "
                             f"the columns to embed.")
    return parser.parse_args()


def main():
    args = parse_args()
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    question_set = load_question_set(args.questions)
    question_ids = question_set.ids

    print(f"Using Ollama embedding model: {OLLAMA_EMBED_MODEL}")
    print(f"Embedding dimensionality: {OLLAMA_EMBED_DIMENSIONS}")
    print(f"Questions: {question_set.name} — {len(question_ids)} columns per user")

    variants = load_variants()
    if args.variants:
        selected = args.variants.split(",")
        variant_names = [v for v in selected if v in variants]
    else:
        variant_names = list(variants.keys())

    for variant_name in variant_names:
        slug = run_slug(args.cohort, variant_name, question_set.slug)
        resp_path = RESPONSES_DIR / f"{slug}.parquet"
        if not resp_path.exists():
            print(f"Skipping {variant_name}: no response file at {resp_path}")
            continue

        emb_path = EMBEDDINGS_DIR / f"{slug}.parquet"

        print(f"\n{'='*60}")
        print(f"Embedding variant: {variant_name}")
        print(f"{'='*60}")

        responses_df = pd.read_parquet(resp_path)
        responses_df.index = responses_df.index.astype(str)

        # Already-embedded users are skipped, and the file does not record which model produced
        # them.
        existing_ids = set()
        if emb_path.exists():
            existing_df = pd.read_parquet(emb_path)
            existing_ids = set(existing_df.index.astype(str))
            print(f"  Existing embeddings: {len(existing_ids)} users "
                  f"(kept as-is — delete {emb_path.name} to re-embed with Ollama)")

        todo_ids = [uid for uid in responses_df.index if uid not in existing_ids]
        if not todo_ids:
            print("  All users already embedded. Skipping.")
            continue

        todo_df = responses_df.loc[todo_ids].copy()
        print(f"  Users to embed: {len(todo_df)}")

        for q_id in question_ids:
            res_col = f"{q_id}_res"
            emb_col = f"{q_id}_emb"

            if res_col not in todo_df.columns:
                print(f"  WARNING: {res_col} not found, skipping")
                continue

            texts = todo_df[res_col].fillna("").tolist()
            print(f"\n  Embedding {res_col} ({len(texts)} texts)...")

            embeddings = embed_texts(texts)
            todo_df[emb_col] = embeddings

        emb_cols = [f"{q_id}_emb" for q_id in question_ids]
        emb_cols = [c for c in emb_cols if c in todo_df.columns]
        new_embedded = todo_df[emb_cols]
        new_embedded.index.name = "user_id"

        if existing_ids and emb_path.exists():
            existing_df = pd.read_parquet(emb_path)
            combined = pd.concat([existing_df, new_embedded])
        else:
            combined = new_embedded

        combined.to_parquet(emb_path)
        print(f"\n  Saved: {emb_path} ({len(combined)} users)")


if __name__ == "__main__":
    main()

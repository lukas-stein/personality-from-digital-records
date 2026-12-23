"""Step 6: Assemble final matrices (Big Five targets + Ollama embeddings)."""

import argparse
import sys

import numpy as np
import pandas as pd

from cohorts import load_cohort, run_slug
from config import (
    DEFAULT_QUESTION_SET, EMBEDDINGS_DIR, FEATURES_DIR, QUESTION_SETS,
    SURVEY_PATH, TARGET_COLS, load_question_set, load_variants,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        type=str,
        default=None,
        help="Comma-separated variant names (default: all variants in variants.yaml)",
    )
    parser.add_argument(
        "--cohort",
        type=str,
        required=True,
        help="Cohort from cohorts.yaml — defines the analysis sample",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=DEFAULT_QUESTION_SET,
        choices=sorted(QUESTION_SETS),
        help=f"Question set the embeddings were produced from (default: "
             f"{DEFAULT_QUESTION_SET}). Selects both the file to read and the "
             f"columns that become features.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    if not SURVEY_PATH.exists():
        print(f"ERROR: {SURVEY_PATH} not found. Run 01_fetch_survey.py first.")
        sys.exit(1)

    survey_df = pd.read_parquet(SURVEY_PATH)
    survey_df.index = survey_df.index.astype(str)

    # Restricting the survey frame is enough: every variant aligns against it.
    n_before = len(survey_df)
    survey_df = survey_df.loc[survey_df.index.intersection(load_cohort(args.cohort))]
    print(f"Cohort '{args.cohort}': {len(survey_df)} / {n_before} users with survey labels")

    variants = load_variants()
    if args.variants:
        selected = [v.strip() for v in args.variants.split(",") if v.strip()]
        variant_names = [v for v in selected if v in variants]
        missing = [v for v in selected if v not in variants]
        if missing:
            print(f"WARNING: Unknown variants ignored: {missing}")
    else:
        variant_names = list(variants.keys())

    question_set = load_question_set(args.questions)
    emb_cols = [f"{q_id}_emb" for q_id in question_set.ids]
    print(f"Questions: {question_set.name} — {len(emb_cols)} embeddings per user")

    for variant_name in variant_names:
        slug = run_slug(args.cohort, variant_name, question_set.slug)
        emb_path = EMBEDDINGS_DIR / f"{slug}.parquet"
        if not emb_path.exists():
            print(f"Skipping {variant_name}: no embedding file at {emb_path}")
            continue

        print(f"\n{'=' * 60}")
        print(f"Assembling features: {variant_name}")
        print(f"{'=' * 60}")

        emb_df = pd.read_parquet(emb_path)
        emb_df.index = emb_df.index.astype(str)

        missing_cols = [c for c in emb_cols if c not in emb_df.columns]
        if missing_cols:
            print(f"  Skipping: embedding columns missing: {missing_cols}")
            continue

        common_idx = emb_df.index.intersection(survey_df.index)
        if len(common_idx) == 0:
            print("  Skipping: no overlapping users between embeddings and survey")
            continue

        y_df = survey_df.loc[common_idx, TARGET_COLS].dropna()
        if y_df.empty:
            print("  Skipping: no users with complete Big Five targets")
            continue

        emb_sub = emb_df.loc[y_df.index, emb_cols]

        embedding_dim = None
        for col in emb_cols:
            for value in emb_sub[col]:
                if isinstance(value, (list, np.ndarray)) and len(value) > 0:
                    embedding_dim = len(value)
                    break
            if embedding_dim is not None:
                break

        if embedding_dim is None:
            print("  Skipping: no valid embedding vectors found")
            continue

        valid_mask = pd.Series(True, index=emb_sub.index)
        for col in emb_cols:
            col_valid = emb_sub[col].apply(
                lambda x: isinstance(x, (list, np.ndarray)) and len(x) == embedding_dim
            )
            valid_mask &= col_valid

        invalid_users = int((~valid_mask).sum())
        if invalid_users > 0:
            print(f"  Dropping users with missing/invalid embeddings: {invalid_users}")

        keep_idx = emb_sub.index[valid_mask]
        if len(keep_idx) == 0:
            print("  Skipping: no users remain after embedding validation")
            continue

        emb_valid = emb_sub.loc[keep_idx]
        y_valid = y_df.loc[keep_idx]

        emb_arrays = []
        feature_names = []
        for col in emb_cols:
            arr = np.stack(
                emb_valid[col].apply(lambda x: np.asarray(x, dtype=np.float32)).to_list(),
                axis=0,
            )
            emb_arrays.append(arr)
            feature_names.extend([f"{col}_{i}" for i in range(embedding_dim)])

        X = np.hstack(emb_arrays).astype(np.float32)
        y = y_valid.values.astype(np.float32)
        user_ids = np.array(keep_idx.tolist())
        feature_names = np.array(feature_names)

        out_path = FEATURES_DIR / f"{slug}.npz"
        np.savez(out_path, X=X, y=y, user_ids=user_ids, feature_names=feature_names)

        print(f"  X shape: {X.shape}")
        print(f"  y shape: {y.shape}")
        print(f"  Users: {len(user_ids)}")
        print(f"  Features: {len(feature_names)} ({len(emb_cols)} x {embedding_dim})")
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()

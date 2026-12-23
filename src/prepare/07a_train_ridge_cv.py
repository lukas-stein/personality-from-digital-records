"""Step 7: Train Ridge models to predict Big Five traits from embeddings."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

import targets  # noqa: E402
from cohorts import run_slug  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_QUESTION_SET, QUESTION_SETS, load_question_set,
)

THIS_FILE = Path(__file__).resolve()
BASE_DIR = THIS_FILE.parent
STORE_DIR = BASE_DIR / ".store"
FEATURES_DIR = STORE_DIR / "features"


def load_variants() -> dict:
    variants_path = BASE_DIR / "variants.yaml"
    with open(variants_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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
        help="Cohort from cohorts.yaml — features and models are named per cohort",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=DEFAULT_QUESTION_SET,
        choices=sorted(QUESTION_SETS),
        help=f"Question set the features were built from (default: {DEFAULT_QUESTION_SET}). "
             f"This step never looks at the questions themselves — it needs the name only "
             f"to read and write the right files.",
    )
    targets.add_target_args(parser)
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge alpha")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for CV splits")
    parser.add_argument(
        "--pca-components",
        type=int,
        default=None,
        help="Optional PCA dimensionality reduction (e.g. 128 for 768->128)",
    )
    return parser.parse_args()


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def train_run(slug: str, data, domain: str | None, args, model_dir: Path) -> None:
    """Cross-validate and save one model: the five domains, or one domain's facets."""
    X, y, target_cols = targets.load_xy(data, domain)
    feature_names = data["feature_names"]

    print(f"\n{'=' * 60}")
    print(f"Training Ridge model: {slug} [{targets.run_label(domain)}]")
    print(f"{'=' * 60}")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}, Targets: {y.shape[1]}")

    # Facet rows without a complete score are dropped, so a run can end up with
    # fewer samples than folds even though the feature file is large enough.
    if X.shape[0] < args.folds:
        print(f"Skipping: {X.shape[0]} samples is fewer than --folds {args.folds}")
        return

    if args.pca_components is not None:
        if args.pca_components <= 0 or args.pca_components > X.shape[1]:
            raise ValueError(
                f"--pca-components must be in [1, {X.shape[1]}], got {args.pca_components}"
            )
        print(f"Applying PCA: {X.shape[1]} -> {args.pca_components} dimensions")

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    pearson_scores = {col: [] for col in target_cols}
    r2_scores = {col: [] for col in target_cols}
    rmse_scores = {col: [] for col in target_cols}

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        if args.pca_components is not None:
            pca = PCA(n_components=args.pca_components, random_state=args.seed)
            X_train = pca.fit_transform(X_train)
            X_val = pca.transform(X_val)

        model = Ridge(alpha=args.alpha)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        for i, col in enumerate(target_cols):
            y_true_col = y_val[:, i]
            y_pred_col = y_pred[:, i]
            pearson_scores[col].append(pearson_corr(y_true_col, y_pred_col))
            r2_scores[col].append(float(r2_score(y_true_col, y_pred_col)))
            rmse_scores[col].append(float(np.sqrt(mean_squared_error(y_true_col, y_pred_col))))

    print("\nCross-validation metrics (mean across folds):")
    for col in target_cols:
        print(
            f"  {col}: "
            f"Pearson={np.mean(pearson_scores[col]):.4f}, "
            f"R2={np.mean(r2_scores[col]):.4f}, "
            f"RMSE={np.mean(rmse_scores[col]):.4f}"
        )

    print(
        "  Overall: "
        f"Pearson={np.mean([np.mean(pearson_scores[c]) for c in target_cols]):.4f}, "
        f"R2={np.mean([np.mean(r2_scores[c]) for c in target_cols]):.4f}, "
        f"RMSE={np.mean([np.mean(rmse_scores[c]) for c in target_cols]):.4f}"
    )

    final_pca = None
    if args.pca_components is not None:
        final_pca = PCA(n_components=args.pca_components, random_state=args.seed)
        X_final = final_pca.fit_transform(X)
    else:
        X_final = X

    final_model = Ridge(alpha=args.alpha)
    final_model.fit(X_final, y)

    out_path = model_dir / f"{slug}_{targets.model_suffix('ridge', domain)}.joblib"
    joblib.dump(
        {
            "model": final_model,
            "pca": final_pca,
            "feature_names": feature_names,
            "target_cols": np.array(target_cols),
        },
        out_path,
    )
    print(f"\nSaved model: {out_path}")


def main():
    args = parse_args()
    model_dir = STORE_DIR / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    questions_slug = load_question_set(args.questions).slug
    domains = targets.resolve_domains(args.target, args.domain)

    variants = load_variants()
    if args.variants:
        selected = [v.strip() for v in args.variants.split(",") if v.strip()]
        variant_names = [v for v in selected if v in variants]
        missing = [v for v in selected if v not in variants]
        if missing:
            print(f"WARNING: Unknown variants ignored: {missing}")
    else:
        variant_names = list(variants.keys())

    for variant_name in variant_names:
        slug = run_slug(args.cohort, variant_name, questions_slug)
        feat_path = FEATURES_DIR / f"{slug}.npz"
        if not feat_path.exists():
            print(f"Skipping {variant_name}: no feature file at {feat_path}")
            continue

        data = np.load(feat_path, allow_pickle=True)
        for domain in domains:
            train_run(slug, data, domain, args, model_dir)


if __name__ == "__main__":
    main()

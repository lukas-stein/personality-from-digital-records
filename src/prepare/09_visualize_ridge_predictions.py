"""Step 9: Visualize predicted vs actual Big Five traits."""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import MultiTaskElasticNet, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cohorts import run_slug  # noqa: E402
from figure_style import (  # noqa: E402 — the shared look of every paper figure
    DOMAIN_NAMES, NEUTRAL_COLOR, draw_overview, make_series, trait_colors,
)
from config import (  # noqa: E402 — source data lives outside the repo
    DEFAULT_QUESTION_SET, QUESTION_SETS, SURVEY_PATH, load_question_set,
)

THIS_FILE = Path(__file__).resolve()
BASE_DIR = THIS_FILE.parent
STORE_DIR = BASE_DIR / ".store"
FEATURES_DIR = STORE_DIR / "features"
MODEL_DIR = STORE_DIR / "model"
FIGURES_DIR = STORE_DIR / "figures"
ANALYSIS_DIR = STORE_DIR / "analysis"
DOMAINS = ["N", "E", "O", "A", "C"]
TARGET_COLS = ["b5_N_avg", "b5_E_avg", "b5_O_avg", "b5_A_avg", "b5_C_avg"]

# Descriptive labels for the six facets per domain, in the order the facet target columns are
# numbered (b5_{domain}_f1..f6).
FACET_NAMES = {
    "N": ["Anxiety", "Anger", "Depression", "Self-Consciousness", "Immoderation", "Vulnerability"],
    "E": ["Friendliness", "Gregariousness", "Assertiveness", "Activity Level",
          "Excitement-Seeking", "Cheerfulness"],
    "O": ["Imagination", "Artistic Interests", "Emotionality", "Adventurousness",
          "Intellect", "Liberalism"],
    "A": ["Trust", "Morality", "Altruism", "Cooperation", "Modesty", "Sympathy"],
    "C": ["Self-Efficacy", "Orderliness", "Dutifulness", "Achievement-Striving",
          "Self-Discipline", "Cautiousness"],
}


# Per-architecture: candidate model-file suffixes (first match wins) and a
# factory for the per-fold OOF refit.
MODELS = {
    "ridge": {
        "suffixes": ["ridge"],
        "make_fold_model": lambda b: Ridge(alpha=float(b["model"].alpha)),
    },
    "elasticnet": {
        "suffixes": ["multitask_elasticnet", "elasticnet"],
        "make_fold_model": lambda b: make_pipeline(
            StandardScaler(),
            MultiTaskElasticNet(alpha=float(b["alpha"]), l1_ratio=float(b["l1_ratio"]), max_iter=5000),
        ),
    },
}


# Grid of the nested cross-validation.
ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0)
PCA_GRID = (None, 64, 128, 256)

# Feature columns per block when accumulating the Gram matrix in float64: bounds
# the memory of the float64 copy (rows x block x 8 bytes), not the result.
GRAM_BLOCK = 8192


def find_model_path(slug: str, suffixes: list[str]) -> Path | None:
    """Return the first existing model file across the architecture's name variants."""
    for suffix in suffixes:
        path = MODEL_DIR / f"{slug}_{suffix}.joblib"
        if path.exists():
            return path
    return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", type=str, default=None, help="Comma-separated variant names")
    p.add_argument("--cohort", type=str, required=True,
                   help="Cohort from cohorts.yaml — features, models and figures are per cohort")
    p.add_argument("--questions", type=str, default=DEFAULT_QUESTION_SET,
                   choices=sorted(QUESTION_SETS),
                   help=f"Question set the features were built from (default: "
                        f"{DEFAULT_QUESTION_SET}). This step never looks at the questions "
                        f"themselves — it needs the name only to find features, models and "
                        f"figures.")
    p.add_argument(
        "--model",
        choices=list(MODELS),
        default="ridge",
        help="Model architecture to visualize ('ridge' or 'elasticnet')",
    )
    p.add_argument(
        "--target",
        choices=["domains", "facets"],
        default="domains",
        help="Predict the 5 Big Five domains ('domains') or the 6 facets of one domain ('facets')",
    )
    p.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Domain whose facets to visualize (--target facets; omit for all five domains)",
    )
    p.add_argument(
        "--eval-mode",
        choices=["oof", "nested", "train"],
        default="oof",
        help="Prediction mode: out-of-fold CV with the saved hyperparameters ('oof'), nested "
             "CV that chooses them inside every outer fold ('nested', ridge only, needs no "
             "trained model), or in-sample training fit ('train')",
    )
    p.add_argument("--folds", type=int, default=5,
                   help="Number of CV folds when --eval-mode oof; the outer folds of 'nested'")
    p.add_argument("--inner-folds", type=int, default=5,
                   help="Inner folds that choose the hyperparameters under --eval-mode nested "
                        "(default: 5)")
    p.add_argument("--alpha-grid", type=str,
                   default=",".join(f"{a:g}" for a in ALPHA_GRID),
                   help="Ridge alphas the inner loop chooses from (--eval-mode nested)")
    p.add_argument("--pca-grid", type=str,
                   default=",".join("none" if w is None else str(w) for w in PCA_GRID),
                   help="PCA widths the inner loop chooses from; 'none' is no reduction "
                        "(--eval-mode nested)")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="Bootstrap draws behind the confidence intervals; 0 draws the "
                        "points without intervals (default: 2000)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for CV splits")
    return p.parse_args()


def load_variants() -> dict:
    with open(BASE_DIR / "variants.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_facet_targets(user_ids: np.ndarray, target_cols: list[str]) -> pd.DataFrame:
    """Read facet target columns from the survey parquet, aligned to user_ids."""
    if not SURVEY_PATH.exists():
        raise FileNotFoundError(f"Missing survey file: {SURVEY_PATH} (run 01_fetch_survey.py first)")
    survey = pd.read_parquet(SURVEY_PATH)
    survey.index = survey.index.astype(str)
    missing = [c for c in target_cols if c not in survey.columns]
    if missing:
        raise ValueError(f"Survey is missing facet columns: {missing}")
    return survey.reindex([str(u) for u in user_ids])[target_cols]


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Undefined when either side is (near-)constant (e.g. an over-regularized model
    # predicting the mean); report 0.0 instead of NaN, matching 07a.
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.std() < 1e-12 or yp.std() < 1e-12:
        return 0.0
    corr = float(np.corrcoef(yt, yp)[0, 1])
    return corr if np.isfinite(corr) else 0.0


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# The three metrics reported per trait: the key used below and the column label it gets in the
# Markdown table and on a figure axis.
METRICS = [
    ("r", "Pearson r"),
    ("r2", "R²"),
    ("rmse", "RMSE"),
]

# Fixed ceiling for the r axis of every overview figure.
R_AXIS_MAX = 0.50

# Bootstrap draws per batch. The resampled arrays are (batch, n_fold, n_traits),
# so the batch size — not the number of draws — bounds peak memory.
BOOTSTRAP_CHUNK = 250

# Both overview figures show r and R².
OVERVIEW_METRICS = ["r", "r2"]


def trait_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, list[float]]:
    """r, R² and RMSE for every trait, as three parallel lists."""
    n_traits = y_true.shape[1]
    return {
        "r": [pearson_corr(y_true[:, i], y_pred[:, i]) for i in range(n_traits)],
        "r2": [r2_score(y_true[:, i], y_pred[:, i]) for i in range(n_traits)],
        "rmse": [rmse(y_true[:, i], y_pred[:, i]) for i in range(n_traits)],
    }


def get_predictions(
    X: np.ndarray,
    y: np.ndarray,
    bundle: dict,
    make_fold_model,
    *,
    eval_mode: str,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, list[float]] | None, np.ndarray | None]:
    """Predict Big Five traits and (for OOF) per-fold-averaged metrics."""
    model = bundle["model"]
    pca = bundle["pca"]

    if eval_mode == "train":
        X_in = pca.transform(X) if pca is not None else X
        return model.predict(X_in), None, None

    if folds < 2:
        raise ValueError("--folds must be >= 2 for out-of-fold evaluation.")
    if folds > X.shape[0]:
        raise ValueError(f"--folds cannot exceed sample size ({X.shape[0]}).")

    pca_components = None if pca is None else int(pca.n_components_)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)

    y_pred = np.zeros_like(y, dtype=np.float32)
    fold_ids = np.zeros(X.shape[0], dtype=np.int32)
    per_fold = []  # one {metric: [n_traits]} dict per fold
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        if pca_components is not None:
            reducer = PCA(n_components=pca_components, random_state=seed)
            X_train = reducer.fit_transform(X_train)
            X_val = reducer.transform(X_val)

        fold_model = make_fold_model(bundle)
        fold_model.fit(X_train, y_train)
        fold_pred = fold_model.predict(X_val)
        y_pred[val_idx] = fold_pred
        fold_ids[val_idx] = fold
        per_fold.append(trait_metrics(y[val_idx], fold_pred))

    fold_means = {
        key: np.mean([fold[key] for fold in per_fold], axis=0).tolist()
        for key, _ in METRICS
    }
    return y_pred, fold_means, fold_ids


def bootstrap_draws(y_true: np.ndarray, y_pred: np.ndarray, fold_ids: np.ndarray | None,
                    draws: int, seed: int) -> dict[str, np.ndarray]:
    """Bootstrap replicates of the plotted metrics: {'r', 'r2'} -> (draws, n_traits)."""
    rng = np.random.default_rng(seed)
    n_traits = y_true.shape[1]
    folds = ([np.flatnonzero(fold_ids == f) for f in np.unique(fold_ids)]
             if fold_ids is not None else [np.arange(y_true.shape[0])])

    out = {key: np.zeros((draws, n_traits), dtype=np.float64) for key in ("r", "r2")}
    done = 0
    while done < draws:
        batch = min(BOOTSTRAP_CHUNK, draws - done)
        r_total = np.zeros((batch, n_traits), dtype=np.float64)
        r2_total = np.zeros((batch, n_traits), dtype=np.float64)
        for members in folds:
            rows = members[rng.integers(0, len(members), size=(batch, len(members)))]
            a = y_true[rows].astype(np.float64)
            b = y_pred[rows].astype(np.float64)
            # Residual sum of squares before centering — R² is about the raw
            # distance between prediction and truth, not about their shapes.
            ss_res = ((a - b) ** 2).sum(axis=1)
            a -= a.mean(axis=1, keepdims=True)
            b -= b.mean(axis=1, keepdims=True)
            ss_tot = (a * a).sum(axis=1)
            # A constant resampled trait has no variance to explain; report 0,
            # matching r2_score above rather than emitting a NaN or a 1.
            r2_total += np.where(ss_tot > 0, 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0), 0.0)
            den = np.sqrt(ss_tot * (b * b).sum(axis=1))
            r_total += np.divide((a * b).sum(axis=1), den, out=np.zeros_like(den), where=den > 0)
        out["r"][done:done + batch] = r_total / len(folds)
        out["r2"][done:done + batch] = r2_total / len(folds)
        done += batch
    return out


def ci_bounds(draws: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval along the draw axis."""
    lo, hi = np.quantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return np.atleast_1d(lo), np.atleast_1d(hi)


def plot_scatter(variant_name, trait_id, trait_label, color, y_true_trait, y_pred_trait, suffix, tag):
    """Save a single predicted-vs-actual scatter plot."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true_trait, y_pred_trait, s=18, alpha=0.7, color=color)
    low = min(float(np.min(y_true_trait)), float(np.min(y_pred_trait)))
    high = max(float(np.max(y_true_trait)), float(np.max(y_pred_trait)))
    line_x = np.array([low, high], dtype=np.float32)

    # Ideal line: perfect agreement between actual and predicted.
    ax.plot(line_x, line_x, linestyle="--", color="black", linewidth=1, label="Ideal")

    # Predicted trend line (least-squares fit).
    slope, intercept = np.polyfit(y_true_trait, y_pred_trait, 1)
    ax.plot(line_x, slope * line_x + intercept, color="black", linewidth=2, label="Predicted fit")

    p = pearson_corr(y_true_trait, y_pred_trait)
    r2 = r2_score(y_true_trait, y_pred_trait)
    e = rmse(y_true_trait, y_pred_trait)

    ax.set_title(f"{variant_name} [{tag}]: {trait_label} ({suffix})")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    # Monospaced and column-aligned so the three metrics read as one block
    # rather than as a sentence — R² and RMSE are meant to be as visible as r.
    ax.text(
        0.03,
        0.97,
        f"N     {len(y_true_trait):>7d}\n"
        f"r     {p:>7.2f}\n"
        f"R²    {r2:>7.2f}\n"
        f"RMSE  {e:>7.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
    )
    out_path = FIGURES_DIR / f"{variant_name}_{tag}_{trait_id}_pred_vs_actual.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def overview_panels() -> list[tuple]:
    """(key, axis label) per panel, in OVERVIEW_METRICS order."""
    labels = dict(METRICS)
    return [(key, labels[key]) for key in OVERVIEW_METRICS]


def row_label(trait_id: str, trait_label: str) -> str:
    """How one trait names itself on the y axis of an overview figure."""
    if trait_label != trait_id:
        return f"{trait_id} {trait_label}"
    return DOMAIN_NAMES.get(trait_id, trait_id)


def variant_series(metrics_by_variant: dict, metric_keys: list[str], show_avg: bool) -> list[dict]:
    """One drawable series per variant, in row order, for a single-run figure."""
    series = []
    for i, (variant_name, run) in enumerate(metrics_by_variant.items()):
        entry = make_series(variant_name, i)
        for key in metric_keys:
            values = list(run["metrics"][key])
            if show_avg:
                values.append(float(np.mean(values)))
            ci = (run["ci"] or {}).get(key)
            if ci is None:
                # No bootstrap: the whisker collapses onto the point.
                lo, hi = list(values), list(values)
            else:
                lo = list(ci["lo"]) + ([ci["avg_lo"]] if show_avg else [])
                hi = list(ci["hi"]) + ([ci["avg_hi"]] if show_avg else [])
            entry["values"][key] = np.asarray(values, dtype=np.float64)
            entry["lo"][key] = np.asarray(lo, dtype=np.float64)
            entry["hi"][key] = np.asarray(hi, dtype=np.float64)
        series.append(entry)
    return series


def plot_overview(metrics_by_variant: dict, tag: str, trait_ids: list[str],
                  trait_labels: list[str], colors: list, cohort: str, show_avg: bool,
                  legend_title: str | None = None):
    """The per-run overview: one row per trait, r and R² side by side."""
    rows = [(row_label(tid, lab), color, False, 0)
            for tid, lab, color in zip(trait_ids, trait_labels, colors)]
    if show_avg:
        rows.append(("Average", NEUTRAL_COLOR, True, 1))
    draw_overview(rows, variant_series(metrics_by_variant, OVERVIEW_METRICS, show_avg),
                  overview_panels(),
                  FIGURES_DIR / f"metrics_overview_{cohort}_{tag}.png", tag,
                  fixed_max={"r": R_AXIS_MAX}, legend_title=legend_title)


def plot_facet_overview(facet_runs: dict, domain_run: dict | None, cohort: str, tag: str,
                        legend_title: str | None = None):
    """One image for every facet of every domain, five blocks of six rows."""
    metric_keys = OVERVIEW_METRICS
    colors = trait_colors(len(DOMAINS))

    # Each row remembers where its number comes from: the run it was measured in
    # and its index inside that run.
    rows, sources = [], []
    for d, domain in enumerate(DOMAINS):
        if domain_run:
            rows.append((DOMAIN_NAMES[domain], colors[d], True, d))
            sources.append((domain_run, DOMAINS.index(domain)))
        run = facet_runs.get(domain)
        if not run:
            continue
        for i, name in enumerate(FACET_NAMES[domain]):
            # No indent: the tick labels are right-aligned, so leading spaces do
            # nothing. The bold domain row is what separates the levels.
            rows.append((f"{domain}{i + 1} {name}", colors[d], False, d))
            sources.append((run, i))

    if not rows:
        print("No facet runs to draw.")
        return

    # A variant is a series across all six runs; the variants of the first facet run set the
    # order, and a run missing one leaves NaN rows rather than shifting the others.
    variants = list(next(iter(facet_runs.values())).keys())
    series = []
    for si, variant in enumerate(variants):
        entry = make_series(variant, si)
        for key in metric_keys:
            values, lo, hi = [], [], []
            for run, idx in sources:
                cell = run.get(variant)
                if cell is None:
                    values.append(np.nan)
                    lo.append(np.nan)
                    hi.append(np.nan)
                    continue
                value = float(cell["metrics"][key][idx])
                ci = (cell["ci"] or {}).get(key)
                values.append(value)
                lo.append(float(ci["lo"][idx]) if ci else value)
                hi.append(float(ci["hi"][idx]) if ci else value)
            entry["values"][key] = np.asarray(values, dtype=np.float64)
            entry["lo"][key] = np.asarray(lo, dtype=np.float64)
            entry["hi"][key] = np.asarray(hi, dtype=np.float64)
        series.append(entry)

    draw_overview(rows, series, overview_panels(),
                  FIGURES_DIR / f"metrics_facets_{cohort}_{tag}.png", tag,
                  fixed_max={"r": R_AXIS_MAX}, legend_title=legend_title)


# ── Nested cross-validation ──────────────────────────────────────────────────
# Why nested.

_GRAM_CACHE: dict = {}


def gram_matrix(X: np.ndarray) -> np.ndarray:
    """X X' in float64, accumulated over blocks of feature columns."""
    n = X.shape[0]
    G = np.zeros((n, n), dtype=np.float64)
    for start in range(0, X.shape[1], GRAM_BLOCK):
        block = np.asarray(X[:, start:start + GRAM_BLOCK], dtype=np.float64)
        G += block @ block.T
    return G


def cached_gram(key: str, load_X) -> np.ndarray:
    """The Gram matrix of one feature file, computed once per process."""
    if key not in _GRAM_CACHE:
        _GRAM_CACHE[key] = gram_matrix(load_X())
    return _GRAM_CACHE[key]


def fold_solution(G: np.ndarray, train: np.ndarray, val: np.ndarray) -> tuple:
    """Eigenvalues and eigenvectors of the centred training block, and the validation
    block projected on them — everything a fold needs for any (k, alpha)."""
    K = G[np.ix_(train, train)]
    row_mean = K.mean(axis=1)
    total = K.mean()
    K_centred = K - row_mean[:, None] - row_mean[None, :] + total

    K_val = G[np.ix_(val, train)]
    K_val_centred = K_val - K_val.mean(axis=1, keepdims=True) - row_mean[None, :] + total

    eigenvalues, eigenvectors = np.linalg.eigh(K_centred)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    eigenvectors = eigenvectors[:, order]
    # Directions that carry no variance beyond rounding belong to no PCA.
    rank = int((eigenvalues > eigenvalues[0] * len(train) * np.finfo(np.float64).eps).sum())
    return eigenvalues[:rank], eigenvectors[:, :rank], K_val_centred @ eigenvectors[:, :rank]


def pca_ridge_predict(solution: tuple, y_train: np.ndarray, k: int | None,
                      alpha: float) -> np.ndarray:
    """PCA(k) + Ridge(alpha) predictions for the validation consumers of a fold."""
    eigenvalues, eigenvectors, val_projection = solution
    k = len(eigenvalues) if k is None else min(k, len(eigenvalues))
    y_mean = y_train.mean(axis=0)
    loadings = eigenvectors[:, :k].T @ (y_train - y_mean)
    return val_projection[:, :k] @ (loadings / (eigenvalues[:k, None] + alpha)) + y_mean


def mean_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson r averaged over the targets — the criterion 08a selects on.
    A constant side counts as 0, as everywhere else in the pipeline."""
    a = y_true - y_true.mean(axis=0)
    b = y_pred - y_pred.mean(axis=0)
    den = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    r = np.divide((a * b).sum(axis=0), den, out=np.zeros_like(den), where=den > 1e-24)
    return float(r.mean())


def nested_oof(G: np.ndarray, y: np.ndarray, *, alphas=ALPHA_GRID, widths=PCA_GRID,
               outer_folds: int = 5, inner_folds: int = 5, seed: int = 42) -> dict:
    """Out-of-fold predictions with the hyperparameters chosen inside each fold."""
    y = np.asarray(y, dtype=np.float64)
    grid = [(k, float(alpha)) for k in widths for alpha in alphas]
    y_pred = np.zeros_like(y)
    fold_ids = np.zeros(len(y), dtype=np.int32)
    choices = []

    outer = KFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    for fold, (train, val) in enumerate(outer.split(y)):
        best, best_score = grid[0], float("nan")
        if len(grid) > 1:
            scores = np.zeros(len(grid))
            inner = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
            for inner_train, inner_val in inner.split(train):
                solution = fold_solution(G, train[inner_train], train[inner_val])
                for g, (k, alpha) in enumerate(grid):
                    prediction = pca_ridge_predict(solution, y[train[inner_train]], k, alpha)
                    scores[g] += mean_pearson(y[train[inner_val]], prediction)
            scores /= inner_folds
            best, best_score = grid[int(np.argmax(scores))], float(scores.max())

        solution = fold_solution(G, train, val)
        y_pred[val] = pca_ridge_predict(solution, y[train], best[0], best[1])
        fold_ids[val] = fold
        choices.append({"outer_fold": fold, "pca": "none" if best[0] is None else best[0],
                        "alpha": best[1], "inner_r": best_score,
                        "n_train": int(len(train)), "n_val": int(len(val))})

    return {"y_pred": y_pred.astype(np.float32), "fold_ids": fold_ids, "choices": choices}


def nested_predictions(args, feat_path: Path, data, keep: np.ndarray | None,
                       y_true: np.ndarray) -> tuple:
    """Nested-CV predictions in the shape get_predictions() returns, plus the choices."""
    G = cached_gram(str(feat_path), lambda: data["X"])
    if keep is not None and not keep.all():
        rows = np.flatnonzero(keep)
        G = G[np.ix_(rows, rows)]

    alphas = tuple(float(a) for a in args.alpha_grid.split(",") if a.strip())
    widths = tuple(None if w.strip().lower() in ("none", "0") else int(w)
                   for w in args.pca_grid.split(",") if w.strip())
    out = nested_oof(G, y_true, alphas=alphas, widths=widths, outer_folds=args.folds,
                     inner_folds=args.inner_folds, seed=args.seed)

    y_pred, fold_ids = out["y_pred"], out["fold_ids"]
    per_fold = [trait_metrics(y_true[fold_ids == f], y_pred[fold_ids == f])
                for f in np.unique(fold_ids)]
    fold_means = {key: np.mean([fold[key] for fold in per_fold], axis=0).tolist()
                  for key, _ in METRICS}
    return y_pred, fold_means, fold_ids, out["choices"]


def write_metrics_table(metrics_by_variant: dict, suffix: str, tag: str, trait_ids: list[str],
                        trait_labels: list[str], cohort: str, interval_note: str | None):
    """Write the exact per-trait metrics as a Markdown table, a section per variant."""
    # A third case: direct scores are pooled over one sample, neither
    # fold-averaged nor fitted in-sample.
    note = {"OOF-CV": "fold-mean per trait",
            "Nested-CV": "outer-fold mean per trait",
            "Train-fit": "in-sample per trait"}.get(suffix, "pooled per trait")
    # Facets carry descriptive names (FACET_NAMES); domains and unnamed facets
    # do not, and then a second column would only repeat the first.
    named = trait_labels != trait_ids

    lines = [
        f"# Metric overview — {tag} ({suffix})",
        "",
        f"Cohort `{cohort}` — {note}.",
        "",
        "Pearson r and R²: higher is better, 0 = no better than the sample mean "
        "(R² < 0 = worse than it).",
        "RMSE: lower is better, in the trait's own units.",
        "",
    ]
    if interval_note:
        lines[-1:] = [f"Interval: {interval_note}.", ""]

    header_base = ["Trait"] + (["Facet"] if named else [])
    divider_base = ["---"] + (["---"] if named else [])

    for variant_name, run in metrics_by_variant.items():
        metrics, ci = run["metrics"], run["ci"]

        # The interval column exists only where a bootstrap ran, so the header is
        # built per section rather than once for the file.
        header, divider = list(header_base), list(divider_base)
        for key, label in METRICS:
            header.append(label)
            divider.append("---:")
            if ci is not None and key in ci:
                header.append("95 % CI")
                divider.append("---:")

        lines += [
            f"## {variant_name} (N = {run['n']})",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(divider) + " |",
        ]
        for i, trait_id in enumerate(trait_ids):
            cells = [trait_id] + ([trait_labels[i]] if named else [])
            for key, _ in METRICS:
                cells.append(f"{metrics[key][i]:.3f}")
                if ci is not None and key in ci:
                    cells.append(f"[{ci[key]['lo'][i]:.3f}, {ci[key]['hi'][i]:.3f}]")
            lines.append("| " + " | ".join(cells) + " |")

        avg_cells = ["**Avg**"] + ([""] if named else [])
        for key, _ in METRICS:
            avg_cells.append(f"**{float(np.mean(metrics[key])):.3f}**")
            if ci is not None and key in ci:
                avg_cells.append(f"[{ci[key]['avg_lo']:.3f}, {ci[key]['avg_hi']:.3f}]")
        lines += ["| " + " | ".join(avg_cells) + " |", ""]

    out_path = ANALYSIS_DIR / f"metrics_{cohort}_{tag}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_path}")


def resolve_targets(target: str, model: str, domain: str | None, base_suffixes: list[str]):
    """Return (target_cols, trait_ids, trait_labels, model_suffixes, tag) for the chosen mode."""
    if target == "facets":
        target_cols = [f"b5_{domain}_f{i}" for i in range(1, 7)]
        trait_ids = [f"{domain}{i}" for i in range(1, 7)]
        names = FACET_NAMES.get(domain)
        trait_labels = names if names else trait_ids
        model_suffixes = [f"{domain}_facets_{s}" for s in base_suffixes]
        tag = f"{model}_{domain}_facets"
    else:
        target_cols = TARGET_COLS
        trait_ids = [t.replace("b5_", "").replace("_avg", "") for t in target_cols]
        trait_labels = trait_ids
        model_suffixes = base_suffixes
        tag = model
    return target_cols, trait_ids, trait_labels, model_suffixes, tag


def process_target(args, spec, names, target, domain, draw: bool = True):
    """Evaluate one domains/facets target and return its metrics per variant."""
    nested = args.eval_mode == "nested"
    target_cols, trait_ids, trait_labels, model_suffixes, tag = resolve_targets(
        target, run_label(args), domain, spec["suffixes"]
    )
    colors = trait_colors(len(target_cols))
    suffix = {"oof": "OOF-CV", "nested": "Nested-CV"}.get(args.eval_mode, "Train-fit")
    # Per run: the metrics the figures show, the sample size behind them, and the
    # bootstrap intervals for r and R² (None with --bootstrap 0).
    metrics_by_variant: dict[str, dict] = {}
    choices = []  # nested only: what each outer fold chose, per variant

    for variant_name in names:
        slug = run_slug(args.cohort, variant_name, load_question_set(args.questions).slug)
        feat_path = FEATURES_DIR / f"{slug}.npz"
        # Nested CV fits its own models inside the folds and reads none from disk.
        model_path = None if nested else find_model_path(slug, model_suffixes)
        if not feat_path.exists() or (model_path is None and not nested):
            print(f"Skipping {variant_name} [{tag}]: missing feature/model file")
            continue

        data = np.load(feat_path, allow_pickle=True)
        keep = None
        if target == "facets":
            # Facet targets live in the survey parquet, aligned via the feature file's user_ids.
            y_df = load_facet_targets(data["user_ids"].astype(str), target_cols)
            keep = y_df.notna().all(axis=1).to_numpy()
            y_true = y_df.to_numpy(dtype=np.float32)[keep]
        else:
            y_true = data["y"].astype(np.float32)

        if nested:
            y_pred, fold_means, fold_ids, chosen = nested_predictions(
                args, feat_path, data, keep, y_true)
            choices += [{"variant": slug, **c} for c in chosen]
            print(f"  {slug} [{tag}] chosen per outer fold: "
                  + ", ".join(f"pca={c['pca']} alpha={c['alpha']:g}" for c in chosen))
        else:
            X = data["X"].astype(np.float32)
            if keep is not None:
                X = X[keep]
            bundle = joblib.load(model_path)
            y_pred, fold_means, fold_ids = get_predictions(
                X,
                y_true,
                bundle,
                spec["make_fold_model"],
                eval_mode=args.eval_mode,
                folds=args.folds,
                seed=args.seed,
            )

        # Scatter plots show the pooled out-of-fold fit, so the box on each one
        # reports pooled numbers.
        if draw:
            for i in range(len(target_cols)):
                plot_scatter(
                    slug, trait_ids[i], trait_labels[i], colors[i],
                    y_true[:, i], y_pred[:, i], suffix, tag,
                )

        # The overview uses the per-fold-averaged metrics (matching 07a's
        # report); fall back to pooled when there are no folds ('train' mode).
        overview = fold_means if fold_means is not None else trait_metrics(y_true, y_pred)

        interval = None
        if args.bootstrap:
            draws = bootstrap_draws(y_true, y_pred, fold_ids, args.bootstrap, args.seed)
            interval = {}
            for key in ("r", "r2"):
                lo, hi = ci_bounds(draws[key])
                # The 'Average' row is the mean over traits.
                avg_lo, avg_hi = ci_bounds(draws[key].mean(axis=1))
                interval[key] = {"lo": lo.tolist(), "hi": hi.tolist(),
                                 "avg_lo": float(avg_lo[0]), "avg_hi": float(avg_hi[0])}

        metrics_by_variant[slug] = {
            "metrics": overview, "n": int(y_true.shape[0]), "ci": interval,
        }

    if metrics_by_variant and draw:
        interval_note = (f"95 % bootstrap CI over consumers ({args.bootstrap} draws, "
                         f"resampled within folds)" if args.bootstrap else None)
        if nested:
            # Where the hyperparameters came from is what the tag promises, so the
            # table says it whether or not an interval was drawn.
            how = (f"alpha and PCA width chosen inside each of the {args.folds} outer folds by "
                   f"{args.inner_folds}-fold CV over alpha in {{{args.alpha_grid}}} and PCA "
                   f"width in {{{args.pca_grid}}}")
            interval_note = f"{interval_note}. Nested CV: {how}" if interval_note else \
                f"nested CV, {how}"
            choices_path = ANALYSIS_DIR / f"nested_choices_{args.cohort}_{tag}.csv"
            pd.DataFrame(choices).to_csv(choices_path, index=False)
            print(f"Saved {choices_path}")
        plot_overview(metrics_by_variant, tag, trait_ids, trait_labels, colors,
                      args.cohort, show_avg=target == "domains")
        write_metrics_table(
            metrics_by_variant, suffix, tag, trait_ids, trait_labels, args.cohort,
            interval_note=interval_note,
        )
    return metrics_by_variant


def run_label(args) -> str:
    """The name a run's outputs carry: the architecture, marked when nested."""
    return f"{args.model}_nested" if args.eval_mode == "nested" else args.model


def main():
    args = parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    spec = MODELS[args.model]
    if args.eval_mode == "nested" and args.model != "ridge":
        # The Gram-matrix solution above is the ridge pipeline's; the elastic net
        # has no such closed form.
        print("--eval-mode nested is implemented for --model ridge only.")
        return

    variants = load_variants()
    names = [v.strip() for v in args.variants.split(",")] if args.variants else list(variants.keys())
    unknown = [v for v in names if v not in variants]
    if unknown:
        print(f"WARNING: Unknown variants ignored: {unknown}. Available: {list(variants)}")
    names = [v for v in names if v in variants]
    if not names:
        print("No valid variants selected. Nothing to do.")
        return

    if args.target != "facets":
        process_target(args, spec, names, args.target, None)
        return

    # --domain draws that one domain's six facets and nothing else.
    if args.domain:
        process_target(args, spec, names, "facets", args.domain)
        return

    # Without it: all five domains, one image set each, and then the combined
    # figure carrying every facet of every domain.
    facet_runs = {}
    for domain in DOMAINS:
        run = process_target(args, spec, names, "facets", domain)
        if run:
            facet_runs[domain] = run
    if not facet_runs:
        return

    # Block headers for the combined figure: the domains the facets belong to, scored by the
    # domains model.
    domain_run = process_target(args, spec, names, "domains", None, draw=False)
    plot_facet_overview(facet_runs, domain_run, args.cohort, run_label(args))


if __name__ == "__main__":
    main()

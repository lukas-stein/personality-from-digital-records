"""Step 11: How the correlation grows with the number of items a prompt carried."""

import argparse
import importlib.util
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import MultiTaskElasticNet, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cohorts import category_limits, load_config, run_slug
from figure_style import (  # the shared look of every paper figure
    AXIS_FONTSIZE, LABEL_WIDTH, OKABE_ITO, PANEL_WIDTH, SERIES_MARKERS, TICK_FONTSIZE,
    place_legend, save,
)
from config import (
    BIG5_DIMS, DEFAULT_QUESTION_SET, FEATURES_DIR, FIGURES_DIR, QUESTION_SETS, STORE_DIR,
    load_question_set, load_variants,
)

MODEL_DIR = STORE_DIR / "model"
ANALYSIS_DIR = STORE_DIR / "analysis"

# Model-file name variants per architecture, first match wins — same list 09 uses.
MODEL_SUFFIXES = {
    "ridge": ["ridge"],
    "elasticnet": ["multitask_elasticnet", "elasticnet"],
}

# Same fixed ceiling as the overview figures in 09. Heights across runs only mean
# something if the axis does not move with the data.
R_AXIS_MAX = 0.50

# Bootstrap draws per batch. The resampled arrays are (batch, n_users, 5), so the
# batch size — not the number of draws — bounds peak memory.
BOOTSTRAP_CHUNK = 250

DEFAULT_NAME = "correlation_by_item_count"


def frozen_tools():
    """The frozen-model functions of 12_shap_datatype_value.py."""
    path = Path(__file__).resolve().with_name("12_shap_datatype_value.py")
    spec = importlib.util.spec_from_file_location("shap_datatype_value", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cohorts", type=str, default=None,
                   help="Comma-separated cohorts (default: every cohort in cohorts.yaml). "
                        "Combined with every variant; pairs without a model are skipped.")
    p.add_argument("--variants", type=str, default=None,
                   help="Comma-separated variants (default: every variant in variants.yaml). "
                        "One line per variant in the figure.")
    p.add_argument("--questions", type=str, default=DEFAULT_QUESTION_SET,
                   choices=sorted(QUESTION_SETS),
                   help=f"Question set the runs were built from (default: "
                        f"{DEFAULT_QUESTION_SET}) — selects the model and feature files.")
    p.add_argument("--model", choices=list(MODEL_SUFFIXES), default="ridge",
                   help="Model architecture to read (default: ridge)")
    p.add_argument("--eval-mode", choices=["oof", "saved"], default="oof",
                   help="'oof' reruns each saved model's cross-validation with its own "
                        "hyperparameters (default); 'saved' applies the model to the "
                        "consumers it was fitted on, which inflates every correlation")
    p.add_argument("--frozen-model", type=str, default=None,
                   help="Score every point with the frozen fold models of this training run "
                        "(a slug such as all_consumers__all_data) instead of each run's own "
                        "model. Needs that run's feature file and 07a bundle; a run then needs "
                        "only its feature file, and --model / --eval-mode are not used.")
    p.add_argument("--folds", type=int, default=5,
                   help="CV folds for --eval-mode oof; match the training call to reproduce "
                        "its number (default: 5). Also the folds of the frozen run.")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="Bootstrap draws for the interval; 0 uses Fisher's z (default: 2000)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for the bootstrap resampling (default: 42)")
    p.add_argument("--name", type=str, default=DEFAULT_NAME,
                   help=f"Stem of the figure and CSV written to .store (default: {DEFAULT_NAME}, "
                        f"with _frozen_<run> appended under --frozen-model, so the two analyses "
                        f"never overwrite each other)")
    p.add_argument("--y-min", type=float, default=0.0,
                   help="Lower end of the correlation axis (default: 0.0)")
    p.add_argument("--y-max", type=float, default=R_AXIS_MAX,
                   help=f"Upper end of the correlation axis (default: {R_AXIS_MAX}); raised "
                        f"automatically if a point would be cut off")
    return p.parse_args()


# ── Inputs ───────────────────────────────────────────────────────────────────

def find_model_path(slug: str, suffixes: list[str]):
    """The first existing model file across the architecture's name variants."""
    for suffix in suffixes:
        path = MODEL_DIR / f"{slug}_{suffix}.joblib"
        if path.exists():
            return path
    return None


def model_predictions(bundle: dict, X: np.ndarray) -> np.ndarray:
    """The saved model's prediction for the rows it was fitted on (--eval-mode saved)."""
    pca = bundle.get("pca")
    return bundle["model"].predict(pca.transform(X) if pca is not None else X)


def fold_model_from(bundle: dict, kind: str):
    """An unfitted copy of the saved model's configuration, for one CV fold."""
    if kind == "ridge":
        return Ridge(alpha=float(bundle["model"].alpha))
    return make_pipeline(
        StandardScaler(),
        MultiTaskElasticNet(alpha=float(bundle["alpha"]), l1_ratio=float(bundle["l1_ratio"]),
                            max_iter=5000),
    )


def oof_predictions(bundle: dict, kind: str, X: np.ndarray, y: np.ndarray,
                    folds: int, seed: int) -> np.ndarray:
    """Out-of-fold predictions from the saved model's recipe (--eval-mode oof)."""
    if folds < 2:
        raise ValueError("--folds must be >= 2.")
    if folds > X.shape[0]:
        raise ValueError(f"--folds cannot exceed sample size ({X.shape[0]}).")

    pca = bundle.get("pca")
    components = None if pca is None else int(pca.n_components_)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)

    y_pred = np.zeros_like(y, dtype=np.float32)
    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        if components is not None:
            reducer = PCA(n_components=components, random_state=seed)
            X_train = reducer.fit_transform(X_train)
            X_val = reducer.transform(X_val)
        model = fold_model_from(bundle, kind)
        model.fit(X_train, y[train_idx])
        y_pred[val_idx] = model.predict(X_val)
    return y_pred


# ── The x axis ───────────────────────────────────────────────────────────────

def variant_categories(variant_def: dict, config: dict) -> list[str]:
    """The cohort categories a variant's sections belong to."""
    include = variant_def.get("include")
    if include is None:
        return list(config["categories"])
    sections = set(include)
    return [cat for cat, cols in config["categories"].items() if sections & set(cols)]


def item_budget(cohort: str, variant_def: dict, config: dict) -> int | None:
    """Items the cohort lets this variant's prompt carry, or None if undefined."""
    categories = variant_categories(variant_def, config)
    if not categories:
        return None
    limits = category_limits(cohort, config)
    return int(sum(limits.get(c, 0) for c in categories))


# ── Metrics ──────────────────────────────────────────────────────────────────

def trait_corrs(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson r per trait; 0.0 where a side is (near-)constant, as in 09."""
    out = []
    for i in range(y_true.shape[1]):
        yt = y_true[:, i].astype(np.float64)
        yp = y_pred[:, i].astype(np.float64)
        if yt.std() < 1e-12 or yp.std() < 1e-12:
            out.append(0.0)
            continue
        r = float(np.corrcoef(yt, yp)[0, 1])
        out.append(r if np.isfinite(r) else 0.0)
    return np.asarray(out)


def fisher_ci(r: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a correlation, via Fisher's z transform."""
    if n <= 3 or abs(r) >= 1:
        return float("nan"), float("nan")
    crit = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}.get(round(level, 2), 1.960)
    z, se = math.atanh(r), 1.0 / math.sqrt(n - 3)
    return math.tanh(z - crit * se), math.tanh(z + crit * se)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, draws: int, seed: int,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile interval for the mean correlation, resampling consumers."""
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    means = []
    remaining = draws
    while remaining > 0:
        batch = min(BOOTSTRAP_CHUNK, remaining)
        idx = rng.integers(0, n, size=(batch, n))
        a = y_true[idx].astype(np.float64)
        b = y_pred[idx].astype(np.float64)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        r = np.divide((a * b).sum(axis=1), den, out=np.zeros_like(den), where=den > 0)
        means.append(r.mean(axis=1))
        remaining -= batch
    pooled = np.concatenate(means)
    lo, hi = np.quantile(pooled, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


# ── Collection ───────────────────────────────────────────────────────────────

def selected(names: str | None, available: dict, kind: str) -> list[str]:
    """Names from the command line, checked against the yaml that defines them."""
    if not names:
        return list(available)
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in available]
    if unknown:
        print(f"WARNING: unknown {kind} ignored: {unknown}. Available: {list(available)}")
    return [n for n in wanted if n in available]


def freeze(args, feature_names: np.ndarray) -> dict:
    """The fold models of --frozen-model, fitted once with that run's own recipe."""
    tools = frozen_tools()
    alpha, pca_components = tools.frozen_recipe(args.frozen_model)
    print(f"Freezing the fold models of {args.frozen_model}: ridge alpha={alpha:g}, "
          f"pca={pca_components or 'none'}, folds={args.folds}, seed={args.seed} — "
          f"one set of models for every point")
    frozen = tools.fit_frozen_models(
        args.frozen_model, feature_names, alpha=alpha, pca_components=pca_components,
        folds=args.folds, seed=args.seed,
    )
    frozen["predict"] = tools.frozen_predictions
    frozen["feature_names"] = feature_names
    return frozen


def collect_runs(args, config: dict, variants: dict) -> pd.DataFrame:
    """One row per (cohort, variant) that can be scored."""
    cohorts = selected(args.cohorts, config.get("cohorts", {}), "cohort(s)")
    names = selected(args.variants, variants, "variant(s)")
    q_slug = load_question_set(args.questions).slug
    suffixes = MODEL_SUFFIXES[args.model]

    frozen = None  # fitted on the first run that needs it, then shared by all
    rows, missing = [], 0
    for cohort in cohorts:
        for variant in names:
            slug = run_slug(cohort, variant, q_slug)
            feat_path = FEATURES_DIR / f"{slug}.npz"
            model_path = None if args.frozen_model else find_model_path(slug, suffixes)
            if not feat_path.exists() or (model_path is None and not args.frozen_model):
                missing += 1
                continue

            count = item_budget(cohort, variants[variant], config)
            if count is None:
                print(f"Skipping {slug}: '{variant}' has no section in any cohort category, "
                      f"so it has no item count to plot against")
                continue

            data = np.load(feat_path, allow_pickle=True)
            X = data["X"].astype(np.float32)
            y = data["y"].astype(np.float32)

            if args.frozen_model:
                source = f"{slug} <- {args.frozen_model}"
                try:
                    if frozen is None:
                        frozen = freeze(args, data["feature_names"])
                    elif not np.array_equal(data["feature_names"], frozen["feature_names"]):
                        raise ValueError("its feature layout differs from the frozen run's")
                    users = pd.Index(data["user_ids"].astype(str), name="user_id")
                    y_pred = frozen["predict"](X, users, frozen)
                except ValueError as err:
                    print(f"Skipping {slug}: the frozen model cannot read it ({err})")
                    continue
                seen = int(users.isin(frozen["fold_of"].index).sum())
                scored_how = f"{seen}/{len(users)} out of fold"
            else:
                source = model_path.name
                bundle = joblib.load(model_path)
                target_cols = list(bundle.get("target_cols", []))
                if len(target_cols) != y.shape[1]:
                    # A facet model predicts six columns of one domain; the feature
                    # file carries the five domain averages, so the two do not line up.
                    print(f"Skipping {model_path.name}: predicts {len(target_cols)} targets, "
                          f"the feature file has {y.shape[1]} — not a domain model")
                    continue
                try:
                    if args.eval_mode == "oof":
                        y_pred = oof_predictions(bundle, args.model, X, y, args.folds, args.seed)
                    else:
                        y_pred = model_predictions(bundle, X)
                except ValueError as err:
                    print(f"Skipping {model_path.name}: does not fit its feature file ({err})")
                    continue
                scored_how = args.eval_mode

            corrs = trait_corrs(y, y_pred)
            r = float(corrs.mean())
            if args.bootstrap:
                lo, hi = bootstrap_ci(y, y_pred, args.bootstrap, args.seed)
            else:
                lo, hi = fisher_ci(r, len(y))

            rows.append({
                "cohort": cohort, "variant": variant, "count": count, "n": int(len(y)),
                "r": r, "ci_lo": lo, "ci_hi": hi,
                "eval_mode": "frozen" if args.frozen_model else args.eval_mode,
                "model_file": source,
                **{f"r_{dim}": float(corrs[i]) for i, dim in enumerate(BIG5_DIMS)},
            })
            print(f"  {source:52s} count={count:5d} n={len(y):5d} "
                  f"r={r:.3f} [{lo:.3f}, {hi:.3f}]  ({scored_how})")

    if missing:
        needed = "feature file" if args.frozen_model else "model or feature file"
        print(f"{missing} (cohort, variant) pair(s) had no {needed} and were skipped")
    return pd.DataFrame(rows)


# ── Figure ───────────────────────────────────────────────────────────────────

def plot_curves(df: pd.DataFrame, args, interval_note: str):
    """One line per category, markers at each item count, whiskers for the CI."""
    fig, ax = plt.subplots(figsize=(LABEL_WIDTH + 2 * PANEL_WIDTH, 2.25))

    handles: dict[str, object] = {}
    for i, (variant, group) in enumerate(df.groupby("variant", sort=False)):
        g = group.sort_values("count")
        # errorbar rejects negative lengths, and a CI can sit fully on one side
        # of r when a bootstrap distribution is skewed.
        yerr = np.vstack([
            np.maximum(0.0, (g["r"] - g["ci_lo"]).fillna(0.0).to_numpy()),
            np.maximum(0.0, (g["ci_hi"] - g["r"]).fillna(0.0).to_numpy()),
        ])
        bars = ax.errorbar(g["count"], g["r"], yerr=yerr, linewidth=1.2, capsize=2,
                           elinewidth=0.9, color=OKABE_ITO[i % len(OKABE_ITO)],
                           marker=SERIES_MARKERS[i % len(SERIES_MARKERS)], markersize=3.5,
                           markeredgecolor="white", markeredgewidth=0.4, label=variant)
        handles[variant] = bars

    # Log x: the counts are a dose series (10, 30, 100, 1000), and on a linear
    # axis everything below the largest one collapses into the left edge.
    ax.set_xscale("log")
    ticks = sorted(df["count"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(t)) for t in ticks])
    ax.minorticks_off()

    # The fixed axis gives up rather than hide a point: a run outside it would otherwise be drawn
    # off the canvas, which reads as "no result" instead of "this result".
    top = args.y_max
    highest = float(np.nanmax(df[["r", "ci_hi"]].to_numpy()))
    if highest > top:
        top = highest + 0.06 * (highest - args.y_min)
        print(f"Note: a point reaches {highest:.3f}, above the fixed ceiling {args.y_max} — "
              f"axis raised to {top:.3f}, so this figure is not comparable to others")

    bottom = args.y_min
    lowest = float(np.nanmin(df[["r", "ci_lo"]].to_numpy()))
    if lowest < bottom:
        bottom = lowest - 0.06 * (top - lowest)
        print(f"Note: a point reaches {lowest:.3f}, below the axis floor {args.y_min} — "
              f"axis lowered to {bottom:.3f}, so this figure is not comparable to others")
        ax.axhline(0, color="black", linewidth=0.8)

    ax.set_ylim(bottom, top)
    # The budget is an upper limit per data type (the cohort's `limits`), which is
    # what the manuscript calls it too; the realised count can be lower.
    ax.set_xlabel("Data points used per category", fontsize=AXIS_FONTSIZE, labelpad=2)
    ax.set_ylabel("Overall Pearson correlation", fontsize=AXIS_FONTSIZE, labelpad=2)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout(pad=0.2)
    place_legend(fig, handles)
    save(fig, FIGURES_DIR / f"{args.name}.png")

    # What the footnotes used to say.
    print(f"Figure: mean r over N/E/O/A/C. Whiskers: {interval_note}.")
    if args.frozen_model:
        print(f"Figure: every point scored by the frozen fold models of {args.frozen_model}, "
              f"out of fold ({args.folds} folds) — one model and one recipe for all points; "
              f"the cohorts still differ in who is in them. Say so in the caption.")
    elif args.eval_mode == "oof":
        print(f"Figure: out-of-fold, {args.folds} folds, each model with its own saved "
              f"hyperparameters.")
    else:
        print("WARNING: in-sample fit — each model scored on the consumers it was fitted "
              "on. Small cohorts are inflated most, so the ranking reflects overfitting, "
              "not data. Say so in the caption.")


def main():
    args = parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()
    variants = load_variants()

    if args.frozen_model and args.name == DEFAULT_NAME:
        args.name = f"{DEFAULT_NAME}_frozen_{args.frozen_model}"

    if args.frozen_model:
        print(f"Scoring every run with the frozen fold models of {args.frozen_model} — no "
              f"model per run is read")
    elif args.eval_mode == "oof":
        print(f"Reading trained {args.model} models from {MODEL_DIR} — rerunning each one's "
              f"cross-validation ({args.folds} folds, seed {args.seed}) with its own "
              f"hyperparameters")
    else:
        print(f"Reading trained {args.model} models from {MODEL_DIR} — in-sample fit, "
              f"correlations are inflated and not comparable between cohorts")
    df = collect_runs(args, config, variants)
    if df.empty:
        print("No run had both a model and a feature file. Nothing to plot.")
        return

    csv_path = ANALYSIS_DIR / f"{args.name}.csv"
    df.sort_values(["variant", "count"]).to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    interval_note = (f"95 % bootstrap CI over consumers ({args.bootstrap} draws)"
                     if args.bootstrap else "95 % CI, Fisher z")
    plot_curves(df, args, interval_note)


if __name__ == "__main__":
    main()

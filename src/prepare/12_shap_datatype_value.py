"""Step 12: Which data type carries the prediction? Shapley values over data types."""

import argparse
import itertools
import math

import joblib
# Headless: set before figure_style pulls in pyplot below.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from cohorts import load_config, run_slug
from figure_style import (  # the shared look of every paper figure
    AXIS_BAND, AXIS_FONTSIZE, DIVERGING, LABEL_WIDTH, NEUTRAL_COLOR, PANEL_WIDTH,
    TEXT_COLOR, TICK_FONTSIZE, VALUE_WIDTH, draw_rows_panel, fmt_value, make_series,
    row_geometry, save, set_row_axis, stack_height,
)
from config import (
    BIG5_DIMS, DEFAULT_QUESTION_SET, FEATURES_DIR, FIGURES_DIR, QUESTION_SETS, STORE_DIR,
    load_question_set, load_variants,
)

ANALYSIS_DIR = STORE_DIR / "analysis"
MODEL_DIR = STORE_DIR / "model"

# Per-coalition defaults, applied when --alpha / --pca-components are not given.
# A frozen run takes both from the bundle of the model it freezes instead.
DEFAULT_ALPHA = 100.0
DEFAULT_PCA_COMPONENTS = 64

# Bootstrap draws per batch. The resampled arrays are (batch, n_users, 5) per
# coalition, so the batch size — not the number of draws — bounds peak memory.
BOOTSTRAP_CHUNK = 250

# The house style of the transfer figure.
HOUSE_COLORS = {"blue": "#1F5A96", "orange": "#E0701A", "grey": "#9A9A9A"}
HOUSE_MM = 1 / 25.4            # inch per mm
HOUSE_WIDTH_MM = 178           # double column, full page width
HOUSE_FS_SMALL = 6
HOUSE_LW_CI, HOUSE_LW_REF, HOUSE_MS = 0.75, 0.5, 3.5
HOUSE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.unicode_minus": True, "mathtext.default": "regular",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.5, "axes.edgecolor": "black", "axes.labelcolor": "black",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.labelpad": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "lines.markeredgewidth": 0,
    "legend.frameon": False, "legend.handletextpad": 0.5, "legend.columnspacing": 1.0,
    "figure.facecolor": "white", "savefig.dpi": 600, "savefig.facecolor": "white",
    "savefig.bbox": "standard", "savefig.pad_inches": 0.0,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 2 * HOUSE_MM, "figure.constrained_layout.w_pad": 2 * HOUSE_MM,
}

# Row labels of the transfer figure.
TYPE_NAMES = {
    "search": "Search queries",
    "watch": "Watched videos",
    "like": "Likes",
    "comment": "Comments",
    "purchase": "Purchases",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=str, default="balanced10",
                   help="Cohort the ablation runs were built for (default: balanced10, the "
                        "one that requires every data type of every consumer)")
    p.add_argument("--prefix", type=str, default="ablation_",
                   help="Variants starting with this prefix form the coalitions "
                        "(default: ablation_)")
    p.add_argument("--variants", type=str, default=None,
                   help="Explicit comma-separated variants instead of --prefix")
    p.add_argument("--questions", type=str, default=DEFAULT_QUESTION_SET,
                   choices=sorted(QUESTION_SETS),
                   help=f"Question set the features were built from (default: "
                        f"{DEFAULT_QUESTION_SET})")
    p.add_argument("--model", type=str, default=None,
                   help="Score every coalition with the frozen fold models of this training "
                        "run (a slug such as all_consumers__all_data) instead of fitting one "
                        "model per coalition. Needs the run's feature file and its 07a bundle.")
    p.add_argument("--alpha", type=float, default=None,
                   help=f"Ridge alpha, the same for every coalition (default: {DEFAULT_ALPHA:g}; "
                        f"with --model, the frozen run's own)")
    p.add_argument("--pca-components", type=int, default=None,
                   help=f"PCA width inside each fold, the same for every coalition; 0 disables "
                        f"PCA (default: {DEFAULT_PCA_COMPONENTS}; with --model, the frozen "
                        f"run's own)")
    p.add_argument("--transfer", action="store_true",
                   help="Also score each model fitted without a type on profiles that "
                        "contain it, with no refit")
    p.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5)")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for the CV split and the bootstrap (default: 42)")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="Bootstrap draws behind the intervals; 0 skips them (default: 2000)")
    p.add_argument("--name", type=str, default=None,
                   help="Stem of the output files (default: shap_datatype_value_{cohort}, "
                        "plus the question set unless it is the default)")
    args = p.parse_args()
    if args.transfer and args.model:
        p.error("--transfer compares models fitted per coalition; it cannot run with --model.")
    return args


# ── Coalitions ───────────────────────────────────────────────────────────────

def variant_categories(variant_def: dict, config: dict) -> frozenset:
    """The data types a variant's prompt contains."""
    include = variant_def.get("include")
    if include is None:
        return frozenset(config["categories"])
    sections = set(include)
    return frozenset(cat for cat, cols in config["categories"].items()
                     if sections & set(cols))


def name_set(types: frozenset, players: list[str]) -> str:
    """A coalition as a stable, readable string."""
    return "+".join(t for t in players if t in types) or "(none)"


def load_coalitions(names: list[str], variants: dict, config: dict, cohort: str,
                    q_slug: str | None) -> dict:
    """Feature matrices of every available coalition, on one shared consumer set."""
    runs, missing = {}, []
    for name in names:
        slug = run_slug(cohort, name, q_slug)
        path = FEATURES_DIR / f"{slug}.npz"
        if not path.exists():
            missing.append(name)
            continue
        data = np.load(path, allow_pickle=True)
        runs[name] = {
            "types": variant_categories(variants[name], config),
            "X": data["X"].astype(np.float32),
            "y": data["y"].astype(np.float32),
            "users": pd.Index(data["user_ids"].astype(str), name="user_id"),
            "feature_names": data["feature_names"],
        }

    if missing:
        print(f"No feature file for {len(missing)} variant(s): {missing}")
        print(f"  Build them with, per variant:")
        print(f"    python -u 02_build_profiles.py --cohort {cohort} --variants VARIANT")
        print(f"    python -u 04_generate_responses_ollama.py --cohort {cohort} --variants VARIANT")
        print(f"    python -u 05_embed_responses_ollama.py --cohort {cohort} --variants VARIANT")
        print(f"    python -u 06_assemble_features.py --cohort {cohort} --variants VARIANT")
    if not runs:
        return runs

    shared = runs[next(iter(runs))]["users"]
    for run in runs.values():
        shared = shared.intersection(run["users"])
    shared = shared.sort_values()
    if len(shared) == 0:
        raise ValueError("The coalitions share no consumers — are they the same cohort?")

    for name, run in runs.items():
        order = run["users"].get_indexer(shared)
        dropped = len(run["users"]) - len(shared)
        if dropped:
            print(f"  {name}: {dropped} consumer(s) not shared by every coalition, dropped")
        run["X"] = run["X"][order]
        run["y"] = run["y"][order]
        run["users"] = shared

    # The targets are survey answers and cannot depend on the prompt; if they
    # differ, the files are not aligned and every difference below is noise.
    reference = runs[next(iter(runs))]["y"]
    for name, run in runs.items():
        if not np.allclose(run["y"], reference, equal_nan=True):
            raise ValueError(f"{name} carries different targets for the same consumers — "
                             f"the feature files are not aligned.")
    return runs


# ── Values ───────────────────────────────────────────────────────────────────

def oof_scores(X: np.ndarray, y: np.ndarray, X_tests: list, *, alpha: float,
               pca_components: int, folds: int, seed: int) -> list:
    """Pooled out-of-fold predictions for each matrix in X_tests, same recipe as 07a."""
    if folds < 2:
        raise ValueError("--folds must be >= 2.")
    if folds > X.shape[0]:
        raise ValueError(f"--folds cannot exceed sample size ({X.shape[0]}).")

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = [np.zeros_like(y, dtype=np.float32) for _ in X_tests]
    for train_idx, val_idx in kf.split(X):
        X_train = X[train_idx]
        reducer = None
        if pca_components:
            reducer = PCA(n_components=min(pca_components, len(train_idx), X.shape[1]),
                          random_state=seed)
            X_train = reducer.fit_transform(X_train)
        model = Ridge(alpha=alpha)
        model.fit(X_train, y[train_idx])
        for X_test, y_pred in zip(X_tests, preds):
            X_val = X_test[val_idx]
            y_pred[val_idx] = model.predict(reducer.transform(X_val) if reducer else X_val)
    return preds


def oof_predictions(X: np.ndarray, y: np.ndarray, **recipe) -> np.ndarray:
    """Out-of-fold predictions of a model on its own features."""
    return oof_scores(X, y, [X], **recipe)[0]


def corr_per_trait(y: np.ndarray, y_pred: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Pearson r per trait for the given rows; (draws, n_traits) or (n_traits,)."""
    a = y[rows].astype(np.float64)
    b = y_pred[rows].astype(np.float64)
    a = a - a.mean(axis=-2, keepdims=True)
    b = b - b.mean(axis=-2, keepdims=True)
    den = np.sqrt((a * a).sum(axis=-2) * (b * b).sum(axis=-2))
    return np.divide((a * b).sum(axis=-2), den, out=np.zeros_like(den), where=den > 0)


def contributions(value: dict, players: list[str], exact: bool) -> dict:
    """Per-player contribution to the value function."""
    full = frozenset(players)
    if not exact:
        return {p: value[full] - value[full - {p}] for p in players}

    k = len(players)
    out = {}
    for player in players:
        rest = [q for q in players if q != player]
        total = None
        for size in range(len(rest) + 1):
            weight = math.factorial(size) * math.factorial(k - size - 1) / math.factorial(k)
            for subset in itertools.combinations(rest, size):
                coalition = frozenset(subset)
                step = weight * (value[coalition | {player}] - value[coalition])
                total = step if total is None else total + step
        out[player] = total
    return out


def bootstrap_contributions(runs: dict, players: list[str], exact: bool, draws: int,
                            seed: int) -> dict:
    """Percentile intervals for the contributions, resampling consumers."""
    y = runs[next(iter(runs))]["y"]
    n = y.shape[0]
    rng = np.random.default_rng(seed)

    per_player = {p: [] for p in players}
    done = 0
    while done < draws:
        batch = min(BOOTSTRAP_CHUNK, draws - done)
        rows = rng.integers(0, n, size=(batch, n))
        value = {
            run["types"]: corr_per_trait(y, run["pred"], rows).mean(axis=-1)
            for run in runs.values()
        }
        for player, series in contributions(value, players, exact).items():
            per_player[player].append(series)
        done += batch

    out = {}
    for player, chunks in per_player.items():
        pooled = np.concatenate(chunks)
        lo, hi = np.quantile(pooled, [0.025, 0.975])
        out[player] = (float(lo), float(hi))
    return out


# ── Transfer ─────────────────────────────────────────────────────────────────

def transfer_predictions(runs: dict, players: list[str], all_types: frozenset,
                         **recipe) -> dict:
    """Every prediction the transfer measures need, by name."""
    by_types = {run["types"]: run for run in runs.values()}
    full = by_types[all_types]
    preds = {"full": full["pred"]}
    for player in players:
        without = by_types[all_types - {player}]
        alone = by_types.get(frozenset({player}))
        scored = oof_scores(without["X"], without["y"],
                            [full["X"]] + ([alone["X"]] if alone else []), **recipe)
        preds[f"without:{player}"] = without["pred"]
        preds[f"transfer:{player}"] = scored[0]
        if alone:
            preds[f"alone:{player}"] = scored[1]
            preds[f"own:{player}"] = alone["pred"]
    return preds


def transfer_measures(r: dict, player: str) -> dict:
    """The measures of one type from the correlation of each prediction."""
    measures = {
        "r_full": r["full"],
        "r_without": r[f"without:{player}"],
        "r_transfer": r[f"transfer:{player}"],
        "value": r["full"] - r[f"without:{player}"],
        "transfer_gain": r[f"transfer:{player}"] - r[f"without:{player}"],
        "retrain_gap": r["full"] - r[f"transfer:{player}"],
        # Completeness: accuracy as a share of the full model, which is 100 %.
        "pct_without": 100 * r[f"without:{player}"] / r["full"],
        "pct_transfer": 100 * r[f"transfer:{player}"] / r["full"],
    }
    if f"alone:{player}" in r:
        measures["r_alone"] = r[f"alone:{player}"]
        measures["r_alone_own"] = r[f"own:{player}"]
        measures["pct_alone"] = 100 * r[f"alone:{player}"] / r["full"]
        measures["pct_alone_own"] = 100 * r[f"own:{player}"] / r["full"]
    return measures


def transfer_table(y: np.ndarray, preds: dict, players: list[str], draws: int,
                   seed: int) -> pd.DataFrame:
    """One row per type: every measure, its interval, and the per-domain values."""
    n = y.shape[0]
    sample = np.arange(n)
    r_trait = {key: corr_per_trait(y, pred, sample) for key, pred in preds.items()}
    r_mean = {key: float(r.mean()) for key, r in r_trait.items()}

    series = {player: {} for player in players}
    rng = np.random.default_rng(seed)
    done = 0
    while done < draws:
        batch = min(BOOTSTRAP_CHUNK, draws - done)
        rows = rng.integers(0, n, size=(batch, n))
        r_draw = {key: corr_per_trait(y, pred, rows).mean(axis=-1)
                  for key, pred in preds.items()}
        for player in players:
            for key, values in transfer_measures(r_draw, player).items():
                series[player].setdefault(key, []).append(values)
        done += batch

    table = []
    for player in players:
        point = transfer_measures(r_mean, player)
        row = {"type": player, "n": n, **point}
        for key in point:
            pooled = np.concatenate(series[player][key]) if draws else np.array([np.nan])
            row[f"{key}_lo"], row[f"{key}_hi"] = np.quantile(pooled, [0.025, 0.975])
        row["transfer_share"] = (point["transfer_gain"] / point["value"]
                                 if point["value"] > 0 else float("nan"))
        row["alone_share"] = (point["r_alone"] / point["r_alone_own"]
                              if point.get("r_alone_own", 0) > 0 else float("nan"))
        per_trait = transfer_measures(r_trait, player)
        for key in ("value", "transfer_gain", "r_alone", "r_alone_own",
                    "pct_without", "pct_transfer", "pct_alone", "pct_alone_own"):
            if key in per_trait:
                row |= {f"{key}_{dim}": float(per_trait[key][i])
                        for i, dim in enumerate(BIG5_DIMS)}
        table.append(row)
    return pd.DataFrame(table).sort_values("value", ascending=False).reset_index(drop=True)


# ── Frozen model ─────────────────────────────────────────────────────────────

def frozen_recipe(model_slug: str) -> tuple[float, int]:
    """alpha and PCA width of a trained run, read from its step-7a bundle."""
    path = MODEL_DIR / f"{model_slug}_ridge.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No bundle {path.name} in {MODEL_DIR} — train the run with 07a first, or "
            f"pass --alpha and --pca-components to name the recipe explicitly."
        )
    bundle = joblib.load(path)
    pca = bundle.get("pca")
    return float(bundle["model"].alpha), int(pca.n_components_) if pca is not None else 0


def fit_frozen_models(model_slug: str, feature_names: np.ndarray, *, alpha: float,
                      pca_components: int, folds: int, seed: int) -> dict:
    """The fold models of one training run, frozen, and who each was held out of."""
    path = FEATURES_DIR / f"{model_slug}.npz"
    if not path.exists():
        raise FileNotFoundError(f"No feature file {path.name} for --model {model_slug}.")
    data = np.load(path, allow_pickle=True)
    if not np.array_equal(data["feature_names"], feature_names):
        raise ValueError(
            f"{path.name} has a different feature layout than the coalitions — was it "
            f"built from the same question set? A frozen model cannot read features "
            f"it was not trained on."
        )
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    users = pd.Index(data["user_ids"].astype(str), name="user_id")

    def fit(rows: np.ndarray) -> tuple:
        X_rows = X[rows]
        reducer = None
        if pca_components:
            reducer = PCA(n_components=min(pca_components, len(rows), X.shape[1]),
                          random_state=seed)
            X_rows = reducer.fit_transform(X_rows)
        return reducer, Ridge(alpha=alpha).fit(X_rows, y[rows])

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_models, fold_of = [], np.full(len(users), -1, dtype=np.int32)
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        fold_models.append(fit(train_idx))
        fold_of[val_idx] = fold
    return {
        "slug": model_slug,
        "fold_models": fold_models,
        "full_model": fit(np.arange(len(X))),
        "fold_of": pd.Series(fold_of, index=users),
    }


def frozen_predictions(X: np.ndarray, users: pd.Index, frozen: dict) -> np.ndarray:
    """Score one coalition with the frozen models; out of fold wherever possible."""
    fold_ids = frozen["fold_of"].reindex(users).fillna(-1).astype(int).to_numpy()
    n_traits = frozen["full_model"][1].coef_.shape[0]
    y_pred = np.zeros((X.shape[0], n_traits), dtype=np.float32)
    for fold in np.unique(fold_ids):
        rows = np.flatnonzero(fold_ids == fold)
        reducer, model = frozen["full_model"] if fold < 0 else frozen["fold_models"][fold]
        X_rows = reducer.transform(X[rows]) if reducer is not None else X[rows]
        y_pred[rows] = model.predict(X_rows)
    return y_pred


# ── Figure ───────────────────────────────────────────────────────────────────

def plot_contributions(table: pd.DataFrame, mode: str, cohort: str, out_path):
    """Left: the value of each data type. Right: the same split by trait."""
    labels = table["type"].tolist()
    # One row per data type, no groups: the matrix beside it has to line up.
    rows = [(name, NEUTRAL_COLOR, True, 0) for name in labels]
    ys, line_widths, marker_sizes, row_height = row_geometry(rows)

    series = make_series(mode)
    value = table["contribution"].to_numpy(dtype=float)
    has_ci = table["ci_lo"].notna() & table["ci_hi"].notna()
    series["values"]["d"] = value
    series["lo"]["d"] = np.where(has_ci, table["ci_lo"].to_numpy(dtype=float), value)
    series["hi"]["d"] = np.where(has_ci, table["ci_hi"].to_numpy(dtype=float), value)

    grid = table[[f"d_{dim}" for dim in BIG5_DIMS]].to_numpy(dtype=float)
    # Five rows is a short figure; give it enough height that the cells are not
    # wider than they are tall.
    height = max(stack_height(ys, row_height), 0.34 * len(rows) + AXIS_BAND)
    width = LABEL_WIDTH + PANEL_WIDTH + VALUE_WIDTH + 0.42 * len(BIG5_DIMS) + 0.55
    fig, (ax_dot, ax_map) = plt.subplots(
        1, 2, figsize=(width, height), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 0.95]},
    )

    draw_rows_panel(ax_dot, rows, ys, [series], "d", "Δ Pearson r",
                    line_widths=line_widths, marker_sizes=marker_sizes,
                    tag=cohort, decimals=3, signed=True)
    set_row_axis(ax_dot, rows, ys)

    # Centred on zero, so the sign is readable at a glance and the two halves are
    # not scaled differently.
    limit = float(np.nanmax(np.abs(grid))) or 1.0
    image = ax_map.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto",
                          extent=(-0.5, len(BIG5_DIMS) - 0.5,
                                  float(ys[-1]) + 0.5, float(ys[0]) - 0.5))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax_map.text(j, ys[i], fmt_value(grid[i, j], 2, True), ha="center",
                        va="center", fontsize=TICK_FONTSIZE, color=TEXT_COLOR)
    ax_map.set_xticks(range(len(BIG5_DIMS)), BIG5_DIMS)
    ax_map.set_xlabel("Δ Pearson r per trait", fontsize=AXIS_FONTSIZE, labelpad=2)
    ax_map.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax_map.spines[side].set_visible(False)

    bar = fig.colorbar(image, ax=ax_map, fraction=0.055, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=TICK_FONTSIZE - 0.5, length=2, width=0.5)

    fig.tight_layout(pad=0.2, w_pad=0.4)
    save(fig, out_path)


def plot_transfer(table: pd.DataFrame, out_dir, name: str):
    """Completeness: accuracy as a share of the full model, per data type."""
    labels = [TYPE_NAMES.get(t, t) for t in table["type"]]
    without = ("Trained without the data type, tested without it", HOUSE_COLORS["grey"], "D")
    transfer = ("Trained without the data type, tested with it", HOUSE_COLORS["orange"], "s")
    trained = ("Trained with the data type", HOUSE_COLORS["blue"], "o")
    # (file suffix, series top to bottom within a row, x label) per figure.
    figures = [("completeness", (("pct_without", without), ("pct_transfer", transfer)),
                "Accuracy (% of full model)")]
    if "pct_alone" in table:
        figures.append(("alone", (("pct_alone", transfer), ("pct_alone_own", trained)),
                        "Accuracy on this data type alone (% of full model)"))
    # One x scale for both, so the two figures can be read against each other.
    top = max([100.0] + [float(np.nanmax(table[f"{key}_hi"]))
                         for _, series, _ in figures for key, _ in series])
    y_rows = np.arange(len(labels))[::-1]       # first type on top

    from PIL import Image  # ships with matplotlib
    for suffix, series, xlabel in figures:
        stem = f"{name}_transfer_{suffix}"
        # rc_context: the house style must not leak into the other figure of this run.
        with matplotlib.rc_context(HOUSE_RC):
            fig, ax = plt.subplots(figsize=(HOUSE_WIDTH_MM * HOUSE_MM, 62 * HOUSE_MM))
            for offset, (key, (label, color, marker)) in zip((0.15, -0.15), series):
                y = y_rows + offset
                ax.hlines(y, table[f"{key}_lo"], table[f"{key}_hi"], color=color,
                          lw=HOUSE_LW_CI, zorder=2)
                ax.plot(table[key], y, marker, color=color, ms=HOUSE_MS + 0.5, zorder=3,
                        label=label)
            ax.set_yticks(y_rows, labels)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlabel(xlabel)
            ax.set_xlim(0, top * 1.04)          # accuracy axes start at 0
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(25))
            # The full model: all data types in training and test.
            ax.axvline(100, color=HOUSE_COLORS["grey"], lw=HOUSE_LW_REF, zorder=0)
            ax.annotate("Full model", xy=(100, 1), xycoords=("data", "axes fraction"),
                        xytext=(0, 1), textcoords="offset points", ha="center",
                        va="bottom", fontsize=HOUSE_FS_SMALL, annotation_clip=False)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2,
                      borderaxespad=0.2)
            # Vector PDF for the paper, 600-dpi PNG for drafts, and a greyscale
            # proof: some journals print in grey, so every series must survive it.
            for ext in ("pdf", "png"):
                fig.savefig(out_dir / f"{stem}.{ext}")
                print(f"Saved {out_dir / f'{stem}.{ext}'}")
            plt.close(fig)
        proof = out_dir / "_greyscale_proofs" / f"{stem}_grey.png"
        proof.parent.mkdir(exist_ok=True)
        Image.open(out_dir / f"{stem}.png").convert("L").save(proof)
        print(f"Saved {proof}")


def main():
    args = parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()
    variants = load_variants()
    if args.variants:
        names = [v.strip() for v in args.variants.split(",") if v.strip()]
        unknown = [v for v in names if v not in variants]
        if unknown:
            print(f"WARNING: unknown variant(s) ignored: {unknown}")
        names = [v for v in names if v in variants]
    else:
        names = [v for v in variants if v.startswith(args.prefix)]
    if not names:
        print(f"No variants match '{args.prefix}'. Nothing to do.")
        return

    q_slug = load_question_set(args.questions).slug
    runs = load_coalitions(names, variants, config, args.cohort, q_slug)
    if not runs:
        print("No coalition has a feature file. Nothing to do.")
        return

    players = sorted({t for run in runs.values() for t in run["types"]})
    first = runs[next(iter(runs))]
    n_users = len(first["users"])
    print(f"\n{len(runs)} coalition(s) over {len(players)} data type(s) "
          f"{players}, {n_users} shared consumers")

    # The recipe: the frozen run's own, unless given explicitly; otherwise the
    # per-coalition defaults.
    alpha, pca_components = args.alpha, args.pca_components
    if args.model and (alpha is None or pca_components is None):
        bundle_alpha, bundle_pca = frozen_recipe(args.model)
        alpha = bundle_alpha if alpha is None else alpha
        pca_components = bundle_pca if pca_components is None else pca_components
    alpha = DEFAULT_ALPHA if alpha is None else alpha
    pca_components = DEFAULT_PCA_COMPONENTS if pca_components is None else pca_components

    frozen = None
    if args.model:
        print(f"Freezing the fold models of {args.model}: ridge alpha={alpha:g}, "
              f"pca={pca_components or 'none'}, folds={args.folds}, seed={args.seed} - "
              f"one set of models for every coalition")
        frozen = fit_frozen_models(
            args.model, first["feature_names"], alpha=alpha,
            pca_components=pca_components, folds=args.folds, seed=args.seed,
        )
        in_run = int(frozen["fold_of"].index.isin(first["users"]).sum())
        print(f"  {in_run} of the {n_users} consumers were in that run and are scored "
              f"out of fold; {n_users - in_run} were not and get the fit on all rows")
    else:
        print(f"Fitting ridge alpha={alpha:g}, pca={pca_components or 'none'}, "
              f"folds={args.folds}, seed={args.seed} - identical for every coalition")

    scoring = f"frozen:{args.model}" if frozen else "per_coalition"
    value, value_per_trait, rows = {}, {}, []
    for name, run in sorted(runs.items(), key=lambda kv: -len(kv[1]["types"])):
        if frozen:
            run["pred"] = frozen_predictions(run["X"], run["users"], frozen)
        else:
            run["pred"] = oof_predictions(
                run["X"], run["y"], alpha=alpha, pca_components=pca_components,
                folds=args.folds, seed=args.seed,
            )
        per_trait = corr_per_trait(run["y"], run["pred"], np.arange(n_users))
        value[run["types"]] = float(per_trait.mean())
        value_per_trait[run["types"]] = per_trait
        rows.append({
            "variant": name, "types": name_set(run["types"], players),
            "n_types": len(run["types"]), "n": n_users, "scoring": scoring,
            "r": float(per_trait.mean()),
            **{f"r_{dim}": float(per_trait[i]) for i, dim in enumerate(BIG5_DIMS)},
        })
        print(f"  {name:24s} {name_set(run['types'], players):45s} r={per_trait.mean():.3f}")

    full = frozenset(players)
    if full not in value:
        print("\nThe full coalition is missing - without it there is nothing to ablate "
              "against. Build the variant that holds every data type.")
        return

    needed = {frozenset(c) for size in range(len(players) + 1)
              for c in itertools.combinations(players, size)}
    exact = needed <= set(value)
    if exact:
        print("\nEvery coalition is present - computing exact Shapley values.")
    else:
        missing_loo = [p for p in players if (full - {p}) not in value]
        if missing_loo:
            print(f"\nNo leave-one-out run for {missing_loo} - those types cannot be valued.")
            players = [p for p in players if p not in missing_loo]
        print(f"\n{len(needed - set(value))} of {len(needed)} coalitions are missing, so "
              f"leave-one-out is reported instead of the Shapley average.")

    point = contributions(value, players, exact)
    per_trait = contributions(value_per_trait, players, exact)
    intervals = (bootstrap_contributions(runs, players, exact, args.bootstrap, args.seed)
                 if args.bootstrap else {p: (float("nan"), float("nan")) for p in players})

    mode = "exact" if exact else "loo"
    table = pd.DataFrame([
        {
            "type": player, "mode": mode, "scoring": scoring,
            "contribution": float(point[player]),
            "ci_lo": intervals[player][0], "ci_hi": intervals[player][1],
            **{f"d_{dim}": float(per_trait[player][i]) for i, dim in enumerate(BIG5_DIMS)},
        }
        for player in players
    ]).sort_values("contribution", ascending=False).reset_index(drop=True)

    print(f"\n  {'data type':12s} {'delta r':>8s} {'95 % CI':>18s}")
    for row in table.itertuples():
        print(f"  {row.type:12s} {row.contribution:+8.3f} "
              f"[{row.ci_lo:+7.3f},{row.ci_hi:+7.3f}]")

    # A frozen run is named after the model it froze, so it sits beside the per-coalition result
    # rather than replacing it.
    name = args.name or (f"shap_datatype_value_{args.cohort}"
                         + (f"_{q_slug}" if q_slug else "")
                         + (f"_frozen_{args.model}" if args.model else ""))
    table.to_csv(ANALYSIS_DIR / f"{name}.csv", index=False)
    print(f"Saved {ANALYSIS_DIR / f'{name}.csv'}")
    coalitions = pd.DataFrame(rows).sort_values(["n_types", "types"], ascending=[False, True])
    coalitions.to_csv(ANALYSIS_DIR / f"{name}_coalitions.csv", index=False)
    print(f"Saved {ANALYSIS_DIR / f'{name}_coalitions.csv'}")
    plot_contributions(table, mode, args.cohort, FIGURES_DIR / f"{name}.png")

    if args.transfer:
        print("\nTransfer: each model without a type, scored on profiles that contain it")
        preds = transfer_predictions(runs, players, full, alpha=alpha,
                                     pca_components=pca_components, folds=args.folds,
                                     seed=args.seed)
        transfer = transfer_table(first["y"], preds, players, args.bootstrap, args.seed)
        print(f"  {'data type':12s} {'value':>8s} {'transfer':>9s} {'95 % CI':>18s} {'share':>6s}")
        for row in transfer.itertuples():
            print(f"  {row.type:12s} {row.value:+8.3f} {row.transfer_gain:+9.3f} "
                  f"[{row.transfer_gain_lo:+7.3f},{row.transfer_gain_hi:+7.3f}] "
                  f"{row.transfer_share:6.2f}")
        if "r_alone" in transfer:
            print(f"\n  {'data type':12s} {'alone':>8s} {'own model':>10s} {'share':>6s}")
            for row in transfer.itertuples():
                print(f"  {row.type:12s} {row.r_alone:8.3f} {row.r_alone_own:10.3f} "
                      f"{row.alone_share:6.2f}")
        transfer.to_csv(ANALYSIS_DIR / f"{name}_transfer.csv", index=False)
        print(f"Saved {ANALYSIS_DIR / f'{name}_transfer.csv'}")
        plot_transfer(transfer, FIGURES_DIR, name)


if __name__ == "__main__":
    main()

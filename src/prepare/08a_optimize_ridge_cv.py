"""Step 8: Optimize folds, alpha, and PCA components for Ridge CV."""

import argparse
import importlib.util
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

import targets

THIS_FILE = Path(__file__).resolve()
TRAIN_FILE = THIS_FILE.with_name("07a_train_ridge_cv.py")

spec = importlib.util.spec_from_file_location("train_ridge_cv", TRAIN_FILE)
train = importlib.util.module_from_spec(spec)
if spec.loader is None:
    raise RuntimeError(f"Could not load {TRAIN_FILE}")
spec.loader.exec_module(train)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", type=str, default=None, help="Comma-separated variant names")
    p.add_argument("--cohort", type=str, required=True,
                   help="Cohort from cohorts.yaml — feature files are named per cohort")
    p.add_argument("--questions", type=str, default=train.DEFAULT_QUESTION_SET,
                   choices=sorted(train.QUESTION_SETS),
                   help=f"Question set the features were built from (default: "
                        f"{train.DEFAULT_QUESTION_SET}). Only used to find the feature file.")
    targets.add_target_args(p)
    p.add_argument("--folds-grid", type=str, default="3,5,10")
    p.add_argument("--alpha-grid", type=str, default="0.01,0.1,1,10,100")
    p.add_argument("--pca-grid", type=str, default="none,64,128,256")
    p.add_argument("--metric", choices=["pearson", "r2", "rmse"], default="pearson")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_grid_int(text: str, *, min_value: int) -> list[int]:
    vals = sorted(set(int(x.strip()) for x in text.split(",") if x.strip()))
    if not vals or vals[0] < min_value:
        raise ValueError(f"Grid must contain ints >= {min_value}.")
    return vals


def parse_grid_float(text: str) -> list[float]:
    vals = sorted(set(float(x.strip()) for x in text.split(",") if x.strip()))
    if not vals or vals[0] <= 0:
        raise ValueError("Alpha grid must contain floats > 0.")
    return vals


def parse_grid_pca(text: str) -> list[int | None]:
    out = set()
    for raw in (x.strip().lower() for x in text.split(",")):
        if not raw:
            continue
        if raw in {"none", "null", "-1"}:
            out.add(None)
        else:
            val = int(raw)
            if val <= 0:
                raise ValueError("PCA grid values must be > 0, or none.")
            out.add(val)
    if not out:
        raise ValueError("PCA grid is empty.")
    return sorted(out, key=lambda x: (-1 if x is None else x))


def score_combo(X: np.ndarray, y: np.ndarray, folds: int, alpha: float, pca: int | None, seed: int):
    min_train_size = X.shape[0] - ceil(X.shape[0] / folds)
    if pca is not None and pca > min(min_train_size, X.shape[1]):
        return None

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    pearsons, r2s, rmses = [], [], []

    for tr, va in kf.split(X):
        X_tr, X_va = X[tr], X[va]
        y_tr, y_va = y[tr], y[va]

        if pca is not None:
            reducer = PCA(n_components=pca, random_state=seed)
            X_tr = reducer.fit_transform(X_tr)
            X_va = reducer.transform(X_va)

        pred = Ridge(alpha=alpha).fit(X_tr, y_tr).predict(X_va)
        for i in range(y.shape[1]):
            pearsons.append(train.pearson_corr(y_va[:, i], pred[:, i]))
            r2s.append(float(r2_score(y_va[:, i], pred[:, i])))
            rmses.append(float(np.sqrt(mean_squared_error(y_va[:, i], pred[:, i]))))

    return {"pearson": float(np.mean(pearsons)), "r2": float(np.mean(r2s)), "rmse": float(np.mean(rmses))}


def better(metric: str, new: float, old: float | None) -> bool:
    if old is None:
        return True
    return new < old if metric == "rmse" else new > old


def main():
    args = parse_args()
    folds_grid = parse_grid_int(args.folds_grid, min_value=2)
    alpha_grid = parse_grid_float(args.alpha_grid)
    pca_grid = parse_grid_pca(args.pca_grid)

    variants = train.load_variants()
    names = [v.strip() for v in args.variants.split(",")] if args.variants else list(variants.keys())
    names = [v for v in names if v in variants]

    questions_slug = train.load_question_set(args.questions).slug
    domains = targets.resolve_domains(args.target, args.domain)

    for name in names:
        feat_path = train.FEATURES_DIR / f"{train.run_slug(args.cohort, name, questions_slug)}.npz"
        if not feat_path.exists():
            print(f"Skipping {name}: missing {feat_path}")
            continue
        data = np.load(feat_path, allow_pickle=True)

        for domain in domains:
            X, y, _ = targets.load_xy(data, domain)
            label = f"{name} [{targets.run_label(domain)}]"

            best_cfg, best_val = None, None
            for folds in folds_grid:
                if folds > X.shape[0]:
                    continue
                for alpha in alpha_grid:
                    for pca in pca_grid:
                        s = score_combo(X, y, folds, alpha, pca, args.seed)
                        if s is None:
                            continue
                        if better(args.metric, s[args.metric], best_val):
                            best_val = s[args.metric]
                            best_cfg = {"folds": folds, "alpha": alpha, "pca": pca, **s}

            if best_cfg is None:
                print(f"{label}: no valid combinations")
                continue

            pca_arg = "" if best_cfg["pca"] is None else f" --pca-components {best_cfg['pca']}"
            # The grid was searched on one cohort, one question set and one target.
            questions_arg = "" if questions_slug is None else f" --questions {args.questions}"
            print(
                f"{label} | best folds={best_cfg['folds']} alpha={best_cfg['alpha']:g} "
                f"pca={best_cfg['pca']} | pearson={best_cfg['pearson']:.4f} "
                f"r2={best_cfg['r2']:.4f} rmse={best_cfg['rmse']:.4f}"
            )
            print(
                f"  python -u 07a_train_ridge_cv.py --cohort {args.cohort} --variants {name}"
                f"{questions_arg}{targets.command_args(domain)} --folds {best_cfg['folds']} "
                f"--alpha {best_cfg['alpha']:g}{pca_arg}"
            )


if __name__ == "__main__":
    main()

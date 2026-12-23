"""What a training run predicts: the five Big Five domains, or the six facets of one."""

import numpy as np
import pandas as pd

from config import BIG5_DIMS, SURVEY_PATH, TARGET_COLS

DOMAINS = list(BIG5_DIMS)
FACETS_PER_DOMAIN = 6


def add_target_args(parser) -> None:
    """The two flags that switch a step between domains and facets."""
    parser.add_argument(
        "--target",
        choices=["domains", "facets"],
        default="domains",
        help="Predict the five Big Five domains ('domains') or the six facets of a "
             "single domain ('facets')",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        choices=DOMAINS,
        help="Whose facets to predict (--target facets; omit to run all five domains, "
             "one model each)",
    )


def resolve_domains(target: str, domain: str | None) -> list[str | None]:
    """The runs one invocation covers. `None` stands for the five domain averages."""
    if target != "facets":
        if domain is not None:
            raise ValueError("--domain applies to --target facets only.")
        return [None]
    return [domain] if domain else list(DOMAINS)


def facet_cols(domain: str) -> list[str]:
    """The six facet target columns of a domain, e.g. b5_N_f1..b5_N_f6."""
    return [f"b5_{domain}_f{i}" for i in range(1, FACETS_PER_DOMAIN + 1)]


def target_cols(domain: str | None) -> list[str]:
    """Target column names for one run."""
    return list(TARGET_COLS) if domain is None else facet_cols(domain)


def load_xy(data, domain: str | None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features and targets from one loaded feature file (.npz)."""
    X = data["X"].astype(np.float32)
    cols = target_cols(domain)

    if domain is None:
        return X, data["y"].astype(np.float32), cols

    if not SURVEY_PATH.exists():
        raise FileNotFoundError(
            f"Missing survey file: {SURVEY_PATH} (run 01_fetch_survey.py first)"
        )
    survey = pd.read_parquet(SURVEY_PATH)
    survey.index = survey.index.astype(str)
    missing = [c for c in cols if c not in survey.columns]
    if missing:
        raise ValueError(f"Survey is missing facet columns: {missing}")

    y_df = survey.reindex([str(u) for u in data["user_ids"]])[cols]
    keep = y_df.notna().all(axis=1).to_numpy()
    dropped = int((~keep).sum())
    if dropped:
        print(f"  Dropped {dropped}/{len(keep)} rows without complete {domain} facet scores")
    return X[keep], y_df.to_numpy(dtype=np.float32)[keep], cols


def model_suffix(base: str, domain: str | None) -> str:
    """Model-file suffix for one run — `{domain}_facets_{base}` for facets."""
    return base if domain is None else f"{domain}_facets_{base}"


def run_label(domain: str | None) -> str:
    """How one run names itself in the console."""
    return "domains" if domain is None else f"{domain} facets"


def command_args(domain: str | None) -> str:
    """The `--target/--domain` fragment of a suggested rerun command."""
    return "" if domain is None else f" --target facets --domain {domain}"

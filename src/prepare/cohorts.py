"""Run definition: which users enter the analysis, and how much of their data."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from config import BASE_DIR, COHORTS_DIR, PROFILES_COMPLETE_PATH, STORE_DIR

# Sections whose items carry a timestamp and are therefore restricted to the
# trailing window. Mirrors TIME_FIELD in 02_build_profiles.py.
TIME_FIELD = {
    "search_activity":    "timestamp",
    "youtube_likes":      "timestamp",
    "youtube_watches":    "timestamp",
    "tiktok_comments":    "timestamp",
    "ig_comments":        "timestamp",
    "amazon_orders":      "order_date",
    "tiktok_shop_orders": "order_date",
    "email_transactions": "date",
}


def load_config() -> dict:
    """Load the run definitions from cohorts.yaml."""
    with open(BASE_DIR / "cohorts.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _definition(config: dict, name: str) -> dict:
    cohorts = config.get("cohorts", {})
    if name not in cohorts:
        raise ValueError(f"Unknown cohort '{name}'. Defined: {list(cohorts)}")
    return cohorts[name]


def profiles_path(cohort: str, variant: str | None = None) -> Path:
    """Where 02_build_profiles.py writes, and later steps read, rendered profiles."""
    stem = f"profiles_{cohort}" if variant is None else f"profiles_{cohort}_{variant}"
    return STORE_DIR / f"{stem}.parquet"


def run_slug(
    cohort: str, variant: str, questions: str | None = None, mode: str | None = None
) -> str:
    """Filename stem for one (cohort, variant[, question set[, response mode]]) run."""
    stem = f"{cohort}__{variant}"
    for suffix in (questions, mode):
        if suffix:
            stem = f"{stem}__{suffix}"
    return stem


def category_limits(name: str, config: dict | None = None) -> dict:
    """Items per category rendered into a prompt: defaults overridden per cohort."""
    config = config or load_config()
    defaults = config.get("limits") or {}
    overrides = _definition(config, name).get("limits") or {}
    unknown = [c for c in {**defaults, **overrides} if c not in config["categories"]]
    if unknown:
        raise ValueError(f"limits refer to unknown categor(ies): {unknown}")
    return {**defaults, **overrides}


def section_limits(name: str, config: dict | None = None) -> dict:
    """Category budgets flattened onto the sections they cover."""
    config = config or load_config()
    limits = category_limits(name, config)
    return {
        section: limits[category]
        for category, sections in config["categories"].items()
        if category in limits
        for section in sections
    }


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    """Write a cohort table as CSV rather than parquet."""
    frame.to_csv(path, encoding="utf-8")


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="user_id", dtype={"user_id": str}, encoding="utf-8")


def _to_naive_dt(ts):
    if ts is None:
        return None
    try:
        dt = pd.Timestamp(ts).to_pydatetime()
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


def _count_items(items, time_field, cutoff) -> int:
    """Number of items in one profile section, optionally within the window."""
    if items is None:
        return 0
    if isinstance(items, dict):  # struct sections (e.g. demographics) — present or not
        return 1
    try:
        seq = list(items)
    except TypeError:  # NaN, scalars
        return 0

    if time_field is None or cutoff is None:
        return len(seq)

    n = 0
    for item in seq:
        if not isinstance(item, dict):
            continue
        ts = _to_naive_dt(item.get(time_field))
        if ts is not None and ts >= cutoff:
            n += 1
    return n


def section_counts(sections: list[str], window_days, recount: bool = False) -> pd.DataFrame:
    """Per-user item counts for each section of profiles_complete.parquet."""
    COHORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{int(window_days)}d" if window_days else "all"
    cache_path = COHORTS_DIR / f"_section_counts_{suffix}.csv"

    if cache_path.exists() and not recount:
        cached = _read_table(cache_path)
        if set(sections).issubset(cached.columns):
            print(f"Section counts: reusing cache {cache_path.name}")
            return cached
        print("Section counts: cache is missing sections — recounting")

    if not PROFILES_COMPLETE_PATH.exists():
        raise FileNotFoundError(f"{PROFILES_COMPLETE_PATH} not found.")

    available = set(pq.ParquetFile(PROFILES_COMPLETE_PATH).schema_arrow.names)
    unknown = [s for s in sections if s not in available]
    if unknown:
        raise ValueError(
            f"Unknown section(s) in cohorts.yaml: {unknown}. "
            f"Available: {sorted(available)}"
        )

    cutoff = datetime.now() - timedelta(days=int(window_days)) if window_days else None
    window_label = f"last {int(window_days)} days" if window_days else "all-time"
    print(f"Counting items in {PROFILES_COMPLETE_PATH.name} ({window_label})...")

    counts = {}
    for section in sections:
        # One column at a time — the file is several GB in memory otherwise.
        try:
            frame = pq.read_table(PROFILES_COMPLETE_PATH, columns=[section, "user_id"]).to_pandas()
        except OSError as exc:
            raise OSError(
                f"Cannot read {PROFILES_COMPLETE_PATH.name} with pyarrow "
                f"{pq.pa.__version__}: {exc}\n"
                "The file was written by a newer pyarrow. Build the counts from a "
                "terminal with the newer interpreter:\n"
                "    python -u cohorts.py --recount\n"
                "then re-run here — the cached counts are CSV and load anywhere."
            ) from exc
        frame.index = frame.index.astype(str)
        time_field = TIME_FIELD.get(section)
        counts[section] = frame[section].map(
            lambda items, tf=time_field: _count_items(items, tf, cutoff)
        )
        print(f"  {section}")
        del frame

    result = pd.DataFrame(counts)
    result.index.name = "user_id"
    _write_table(result, cache_path)
    print(f"Section counts cached: {cache_path}")
    return result


def category_counts(counts: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Collapse raw section counts into the semantic categories of cohorts.yaml."""
    resolved = {}
    for category, sections in categories.items():
        missing = [s for s in sections if s not in counts.columns]
        if missing:
            raise ValueError(f"Category '{category}' maps to uncounted section(s): {missing}")
        resolved[category] = counts[list(sections)].sum(axis=1)
    return pd.DataFrame(resolved)


def resolve_cohort(cat_counts: pd.DataFrame, require: dict) -> pd.DataFrame:
    """Add one bool column per criterion plus the combined `in_cohort` flag."""
    frame = cat_counts.copy()
    mask = pd.Series(True, index=frame.index)
    for category, min_items in require.items():
        if category not in frame.columns:
            raise ValueError(f"Cohort requires unknown category '{category}'")
        meets = frame[category] >= int(min_items)
        frame[f"meets_{category}"] = meets
        mask &= meets
    frame["in_cohort"] = mask
    return frame


def build_cohort(name: str, recount: bool = False) -> pd.DataFrame:
    """Resolve one cohort and write its parquet + json sidecar."""
    config = load_config()
    definition = _definition(config, name)
    categories = config["categories"]
    require = definition.get("require", {})
    window_days = config.get("window_days")

    # Count every category, not just the required ones: the cache is then
    # complete, so later runs reuse it instead of re-reading the source.
    all_sections = sorted({s for secs in categories.values() for s in secs})
    counts = section_counts(all_sections, window_days, recount=recount)
    frame = resolve_cohort(category_counts(counts, {c: categories[c] for c in require}), require)

    COHORTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_table(frame, COHORTS_DIR / f"{name}.csv")

    meta = {
        "cohort": name,
        "description": definition.get("description", ""),
        "require": require,
        "limits": category_limits(name, config),
        "categories": categories,
        "window_days": window_days,
        "source": str(PROFILES_COMPLETE_PATH),
        "n_total": int(len(frame)),
        "n_cohort": int(frame["in_cohort"].sum()),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(COHORTS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return frame


def load_cohort(name: str) -> pd.Index:
    """User IDs belonging to a built cohort."""
    path = COHORTS_DIR / f"{name}.csv"
    if not path.exists():
        # Two different problems: a name that does not exist, and one that
        # exists but has not been built yet. Only the second is worth retrying.
        defined = list(load_config().get("cohorts", {}))
        if name not in defined:
            raise ValueError(
                f"Unknown cohort '{name}'. Defined in cohorts.yaml: {defined}"
            )
        raise FileNotFoundError(
            f"Cohort '{name}' is defined but has not been built. "
            f"Run: python -u cohorts.py --cohort {name}"
        )
    frame = _read_table(path)
    return frame.index[frame["in_cohort"].astype(bool)].astype(str)


def attrition(frame: pd.DataFrame, require: dict) -> pd.DataFrame:
    """Users remaining as each criterion is added, in the order of `require`."""
    rows = []
    mask = pd.Series(True, index=frame.index)
    for category, min_items in require.items():
        alone = int((frame[category] >= int(min_items)).sum())
        mask &= frame[f"meets_{category}"]
        rows.append({
            "category": category,
            "min_items": int(min_items),
            "n_alone": alone,
            "n_cumulative": int(mask.sum()),
        })
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=str, default=None,
                        help="Cohort name (default: every cohort in cohorts.yaml)")
    parser.add_argument("--recount", action="store_true",
                        help="Discard the cached section counts and recount")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    names = [args.cohort] if args.cohort else list(config.get("cohorts", {}))
    if not names:
        print("No cohorts defined in cohorts.yaml.")
        return

    for name in names:
        print(f"\n{'=' * 60}")
        print(f"Cohort: {name} — {config['cohorts'][name].get('description', '')}")
        print(f"{'=' * 60}")

        frame = build_cohort(name, recount=args.recount)
        require = _definition(config, name).get("require", {})

        print("\n  Attrition (criteria applied in order):")
        print(f"    {'category':10} {'min':>4} {'alone':>8} {'cumulative':>12}")
        for row in attrition(frame, require).itertuples():
            print(f"    {row.category:10} {row.min_items:>4} {row.n_alone:>8} {row.n_cumulative:>12}")

        n_cohort = int(frame["in_cohort"].sum())
        print(f"\n  Cohort size: {n_cohort} / {len(frame)} users "
              f"({100 * n_cohort / len(frame):.1f}%)")

        limits = category_limits(name, config)
        print("\n  Items per category rendered into a prompt:")
        print("    " + ", ".join(f"{c}={limits[c]}" for c in sorted(limits)))
        print(f"\n  Saved: {COHORTS_DIR / f'{name}.csv'}")


if __name__ == "__main__":
    main()

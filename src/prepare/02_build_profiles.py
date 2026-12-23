"""Step 2: Subsample profiles_complete.parquet and render text profiles."""

import argparse
import sys
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm
from collections import Counter, defaultdict

from config import (  # noqa: F401 — also injects lib/utils into sys.path
    PROFILES_COMPLETE_PATH, get_variant_sections, load_variants,
)
from cohorts import (
    TIME_FIELD, category_limits, load_config, load_cohort, profiles_path, section_limits,
)
from build_prompts import SECTION_COLS, parse_prompt_sections  # noqa: E402
from prompt_builder import (  # noqa: E402
    format_purchase_amount,
    format_purchase_line,
    add_amazon_orders,
    add_household_info,
    add_ios_apps,
    add_product_categories,
    add_search_activity,
    add_tiktok_comments,
    add_top_apps,
    add_top_urls,
    add_top_youtube_channels,
    add_user_demographics,
    add_youtube_categories,
    add_youtube_likes,
    add_youtube_watches,
    load_scaffolding,
)
from survey_utils import handle_household_survey_de  # noqa: E402


LANG = "de"

# How many items per category are rendered, and how far back to look, are part of the run
# definition and come from cohorts.yaml — see cohorts.py.

# Sections that should use randomized rarity-aware subsampling.
RANDOMIZED_TIME_SECTIONS = {"search_activity", "youtube_watches"}
RECENCY_TAU_DAYS = 45.0
RARITY_ALPHA = 1.0
RARITY_BETA = 1.0


# ── Subsampling ──────────────────────────────────────────────────────────────

def _to_naive_dt(ts) -> Optional[datetime]:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=None) if ts.tzinfo else ts
    try:
        dt = pd.to_datetime(ts).to_pydatetime()
        return dt.replace(tzinfo=None) if dt.tzinfo else dt
    except Exception:
        return None


def _as_list(items: Any) -> List[Any]:
    """Coerce list-like values (incl. numpy/pyarrow arrays) to a Python list."""
    if items is None:
        return []
    if isinstance(items, list):
        return items
    if isinstance(items, (str, bytes, dict)):
        return []
    try:
        if pd.isna(items):
            return []
    except (TypeError, ValueError):
        pass
    try:
        return list(items)
    except TypeError:
        return []


def _sampling_group_key(section: str, item: dict) -> str:
    """Group key used to compute rarity boosts for randomized sections."""
    if section == "search_activity":
        return str(
            item.get("category")
            or item.get("topic")
            or item.get("domain")
            or item.get("source")
            or "other"
        )
    if section == "youtube_watches":
        return str(
            item.get("category")
            or item.get("video_category")
            or item.get("channel_name")
            or "other"
        )
    return "other"


def _weighted_sample_without_replacement(
    rows: List[tuple], weights: List[float], n: int
) -> List[tuple]:
    """Simple weighted sampling without replacement."""
    if n >= len(rows):
        return rows

    chosen: List[tuple] = []
    pool_rows = rows[:]
    pool_weights = weights[:]
    rng = random.Random()

    for _ in range(min(n, len(pool_rows))):
        total = sum(pool_weights)
        if total <= 0:
            # Fallback to uniform random if all weights collapsed.
            idx = rng.randrange(len(pool_rows))
        else:
            r = rng.random() * total
            upto = 0.0
            idx = len(pool_weights) - 1
            for i, w in enumerate(pool_weights):
                upto += w
                if upto >= r:
                    idx = i
                    break
        chosen.append(pool_rows.pop(idx))
        pool_weights.pop(idx)
    return chosen


def subsample(items: Any, section: str, cutoff: Optional[datetime], n: Optional[int]) -> List[dict]:
    """Filter to the window (if timestamped) and keep at most `n` items."""
    items = _as_list(items)
    if not items:
        return []
    if n is None:
        n = len(items)
    tf = TIME_FIELD.get(section)
    if tf is None:
        return [it for it in items if isinstance(it, dict)][:n]

    kept: List[tuple] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        dt = _to_naive_dt(it.get(tf))
        if dt is None or (cutoff is not None and dt < cutoff):
            continue
        kept.append((dt, it))
    kept.sort(key=lambda x: x[0], reverse=True)

    if section not in RANDOMIZED_TIME_SECTIONS:
        return [it for _, it in kept[:n]]

    if len(kept) <= n:
        return [it for _, it in kept]

    group_counts = Counter(_sampling_group_key(section, it) for _, it in kept)
    now = datetime.now()
    weights: List[float] = []
    for dt, it in kept:
        group_key = _sampling_group_key(section, it)
        cnt = group_counts.get(group_key, 0)
        rarity_weight = 1.0 / ((cnt + RARITY_ALPHA) ** RARITY_BETA)
        age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
        recency_weight = math.exp(-age_days / RECENCY_TAU_DAYS)
        weights.append(max(1e-12, rarity_weight * recency_weight))

    sampled = _weighted_sample_without_replacement(kept, weights, n)
    sampled.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in sampled]


def subsample_category(
    row: pd.Series, sections: List[str], cutoff: Optional[datetime], n: Optional[int]
) -> Dict[str, List[dict]]:
    """Spend one budget across several sections of the same category."""
    pooled: List[tuple] = []
    for section in sections:
        tf = TIME_FIELD.get(section)
        for item in _as_list(row.get(section)):
            if not isinstance(item, dict):
                continue
            dt = _to_naive_dt(item.get(tf)) if tf else None
            if tf is not None and (dt is None or (cutoff is not None and dt < cutoff)):
                continue
            pooled.append((dt, section, item))

    pooled.sort(key=lambda t: (t[0] is not None, t[0] or datetime.min), reverse=True)
    if n is not None:
        pooled = pooled[:n]

    out: Dict[str, List[dict]] = {section: [] for section in sections}
    for _, section, item in pooled:
        out[section].append(item)
    return out


# ── Helper DataFrame builders (one per "shape" expected by prompt_builder) ──

def build_users_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame indexed by user_id with `age` and `gender` columns."""
    rows = []
    for uid, demo in raw_df["demographics"].items():
        age = demo.get("age") if isinstance(demo, dict) else None
        gender = demo.get("gender") if isinstance(demo, dict) else None
        rows.append({"id": str(uid), "age": age, "gender": gender})
    df = pd.DataFrame(rows).set_index("id")
    return df


def build_household_df(raw_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Reconstruct survey-response DataFrame and derive structured household fields."""
    rows = []
    for uid, hh in raw_df["household"].items():
        if isinstance(hh, dict) and hh:
            rows.append({"id": str(uid), **hh})
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("id")
    try:
        return handle_household_survey_de(df, clean=False)
    except Exception as exc:
        print(f"  Warning: handle_household_survey_de failed ({exc}); skipping household section.")
        return None


def build_youtube_categories_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot list-of-{key, score} into a wide users x category DataFrame."""
    records: Dict[str, Dict[str, float]] = {}
    for uid, items in raw_df["youtube_categories"].items():
        items = _as_list(items)
        if not items:
            continue
        scores: Dict[str, float] = {}
        for it in items:
            if not isinstance(it, dict):
                continue
            key, score = it.get("key"), it.get("score")
            if key is not None and score is not None:
                try:
                    scores[str(key)] = float(score)
                except (TypeError, ValueError):
                    continue
        if scores:
            records[str(uid)] = scores
    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(records, orient="index").fillna(0.0)


def _list_col(raw_df: pd.DataFrame, source: str, target: str, transform=None) -> pd.DataFrame:
    """Build a single-column DataFrame indexed by user_id whose values are lists."""
    out: Dict[str, list] = {}
    if source not in raw_df.columns:
        for uid in raw_df.index:
            out[str(uid)] = []
        return pd.DataFrame({target: out})
    for uid, items in raw_df[source].items():
        items = _as_list(items)
        out[str(uid)] = transform(items) if transform else items
    return pd.DataFrame({target: out})


# ── Renderers for sections that prompt_builder.py doesn't render ───────────

def _format_date(d) -> str:
    dt = _to_naive_dt(d)
    return dt.strftime("%Y-%m-%d") if dt else ""


def _repair_instagram_text(text: str) -> str:
    """Undo the double encoding in Instagram's data exports."""
    if not any(0x80 <= ord(c) <= 0xFF for c in text):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def render_ig_comments(items) -> Optional[str]:
    items = _as_list(items)
    if not items:
        return None
    lines = [
        "### Ihre Instagram-Kommentare",
        "",
        "Sie haben kürzlich diese Kommentare auf Instagram hinterlassen:",
        "",
    ]
    n = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        comment = (it.get("comment") or it.get("text") or "").strip()
        if comment:
            n += 1
            lines.append(f"{n}. {_repair_instagram_text(comment)}")
    return "\n".join(lines) if n else None


def render_tiktok_shop_orders(items) -> Optional[str]:
    items = _as_list(items)
    if not items:
        return None
    lines = [
        "### Ihre TikTok-Shop-Bestellungen",
        "",
        "Sie haben kürzlich diese Produkte über TikTok Shop bestellt:",
        "",
    ]
    n = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        name = (it.get("product_name") or it.get("name") or "").strip()
        if not name:
            continue
        n += 1
        # total_price already carries its currency, e.g. '9.66 EUR'.
        lines.append(format_purchase_line(
            n,
            title=name,
            quantity=it.get("quantity"),
            amount=format_purchase_amount(it.get("total_price")),
            date_str=_format_date(it.get("order_date")),
        ))
    return "\n".join(lines) if n else None


def render_email_transactions(items) -> Optional[str]:
    items = _as_list(items)
    if not items:
        return None
    lines = [
        "### Ihre Transaktionen (aus E-Mail-Bestätigungen)",
        "",
        "Hier sind einige kürzliche Transaktionen, die in Ihrem E-Mail-Posteingang erkannt wurden:",
        "",
    ]
    n = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        # `name` is what was bought, `provider` who sold it. Quantity lives one
        # level down in `extra` and is absent for non-item receipts.
        title = (it.get("name") or "").strip()
        merchant = (it.get("provider") or "").strip()
        amount = format_purchase_amount(it.get("amount"), "EUR")
        if not title and not merchant and not amount:
            continue
        extra = it.get("extra")
        quantity = extra.get("quantity") if isinstance(extra, dict) else None
        n += 1
        lines.append(format_purchase_line(
            n,
            title=title or "unbekannt",
            merchant=merchant or "unbekannt",
            quantity=quantity,
            amount=amount,
            date_str=_format_date(it.get("date")),
        ))
    return "\n".join(lines) if n else None


# ── Main ────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=str, required=True,
                        help="Cohort(s) from cohorts.yaml, comma-separated. Each defines "
                             "both the users and the items per category rendered into a "
                             "profile. Several at once read the source file only once.")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--variants", type=str, default=None,
                       help="Comma-separated variant names, applied to every cohort "
                            "(default: all in variants.yaml)")
    which.add_argument("--auto-variant", action="store_true",
                       help="Take each cohort's variant from its name instead: "
                            "search_min1000_show10 -> search. Lets one invocation cover "
                            "cohorts of different categories.")
    parser.add_argument("--write-full", action="store_true",
                        help="Also write profiles_{cohort}.parquet with every section. "
                             "Large.")
    parser.add_argument("--from-variant", type=str, default=None,
                        help="Render nothing: build --variants from this variant's existing "
                             "profile file, so they hold the same records.")
    args = parser.parse_args()
    if args.from_variant and not args.variants:
        parser.error("--from-variant needs --variants: name the variants to build.")
    return args


def select_variants(cohort: str, args) -> Dict[str, dict]:
    """Which variants to write for this cohort."""
    variants = load_variants()

    if args.auto_variant:
        name = cohort.split("_min")[0]
        if name not in variants:
            raise ValueError(
                f"--auto-variant read '{name}' off cohort '{cohort}', which is not a "
                f"variant. Defined: {list(variants)}"
            )
        return {name: variants[name]}

    if args.variants:
        selected = [v.strip() for v in args.variants.split(",") if v.strip()]
        missing = [v for v in selected if v not in variants]
        if missing:
            print(f"\nWARNING: unknown variants ignored: {missing}")
        return {k: v for k, v in variants.items() if k in selected}

    return variants


def variant_columns(variant_def: dict, categories: Dict[str, List[str]]) -> List[str]:
    """Sections a variant keeps."""
    def expand(names: List[str]) -> set:
        resolved = set()
        for name in names:
            resolved.update(categories.get(name, [name]))
        return resolved

    include, exclude = get_variant_sections(variant_def)
    if include is not None:
        wanted = expand(include)
        return [c for c in SECTION_COLS if c in wanted]
    if exclude is not None:
        unwanted = expand(exclude)
        return [c for c in SECTION_COLS if c not in unwanted]
    return list(SECTION_COLS)


def write_variants(profiles_df: pd.DataFrame, cohort: str, variants: Dict[str, dict],
                   categories: Dict[str, List[str]]) -> None:
    """One file per variant, holding only that variant's sections."""
    print(f"\nWriting {len(variants)} variant file(s):")
    for variant_name, variant_def in variants.items():
        cols = [c for c in variant_columns(variant_def, categories) if c in profiles_df.columns]
        variant_path = profiles_path(cohort, variant_name)
        profiles_df[cols].to_parquet(variant_path)
        print(f"  {variant_name:36s} {len(cols):2d} sections -> {variant_path.name}")


def derive_variants(cohort: str, args, config: dict) -> None:
    """Build variants from an existing variant file instead of rendering them."""
    source = profiles_path(cohort, args.from_variant)
    if not source.exists():
        print(f"ERROR: {source} not found.")
        sys.exit(1)

    variants = select_variants(cohort, args)
    if not variants:
        print("ERROR: none of --variants is defined in variants.yaml.")
        sys.exit(1)
    if args.from_variant in variants:
        print(f"ERROR: {args.from_variant} cannot be built from itself.")
        sys.exit(1)

    profiles_df = pd.read_parquet(source)
    print(f"Loaded {source.name}: {len(profiles_df)} users x {len(profiles_df.columns)} sections")

    # write_variants() skips a section the file lacks, which is right for a fresh
    # rendering. Here it would write a variant without the data it is named for.
    categories = config["categories"]
    for name, variant_def in variants.items():
        lacking = [c for c in variant_columns(variant_def, categories)
                   if c not in profiles_df.columns]
        if lacking:
            print(f"ERROR: {name} needs {lacking}, which {source.name} does not hold.")
            sys.exit(1)

    write_variants(profiles_df, cohort, variants, categories)


def main() -> None:
    args = parse_args()

    cohort_names = [c.strip() for c in args.cohort.split(",") if c.strip()]
    if not cohort_names:
        print("ERROR: --cohort is empty.")
        sys.exit(1)

    config = load_config()

    if args.from_variant:
        for cohort in cohort_names:
            derive_variants(cohort, args, config)
        return

    raw_path = PROFILES_COMPLETE_PATH
    if not raw_path.exists():
        print(f"ERROR: {raw_path} not found.")
        sys.exit(1)

    # Reading the source is the expensive part — several GB, and identical for
    # every cohort. Do it once and let each cohort take its own slice.
    print(f"Loading {raw_path} ...")
    full_df = pd.read_parquet(raw_path)
    full_df.index = full_df.index.astype(str)
    print(f"  {len(full_df)} users x {len(full_df.columns)} columns")

    for cohort in cohort_names:
        print(f"\n{'=' * 60}")
        print(f"Cohort: {cohort}")
        print(f"{'=' * 60}")
        build_cohort_profiles(full_df, cohort, args, config)


def build_cohort_profiles(full_df: pd.DataFrame, cohort: str, args, config: dict) -> None:
    out_path = profiles_path(cohort)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    categories = config["categories"]
    limits = category_limits(cohort, config)
    window_days = config.get("window_days")
    cohort_ids = load_cohort(cohort)

    # Rendering caps each section separately; an uncapped category renders in full.
    section_caps = defaultdict(lambda: 10 ** 9, section_limits(cohort, config))

    raw_df = full_df.loc[full_df.index.intersection(cohort_ids)]
    print(f"  Cohort '{cohort}': {len(raw_df)} users")
    if raw_df.empty:
        print("ERROR: no cohort members found in profiles_complete.parquet.")
        sys.exit(1)

    cutoff = datetime.now() - timedelta(days=int(window_days)) if window_days else None
    window_label = f"last {int(window_days)} days" if window_days else "all-time"
    print(f"Subsampling ({window_label}, per-category budgets)...")
    sub_df = raw_df.copy()
    for category, sections in categories.items():
        present = [s for s in sections if s in sub_df.columns]
        if not present:
            continue
        budget = limits.get(category)
        if len(present) == 1:
            col = present[0]
            sub_df[col] = sub_df[col].apply(
                lambda v, c=col, n=budget: subsample(v, c, cutoff, n)
            )
        else:
            # One shared budget: pool the sections and keep the newest items.
            split = sub_df[present].apply(
                lambda row, s=present, n=budget: subsample_category(row, s, cutoff, n),
                axis=1,
            )
            for col in present:
                sub_df[col] = split.map(lambda d, c=col: d[c])
        print(f"  {category:9} <= {budget if budget is not None else 'all':>4} items "
              f"({', '.join(present)})")

    print("Building helper frames...")
    scaffolding = load_scaffolding(LANG)
    users_df = build_users_df(sub_df)
    household_df = build_household_df(sub_df) if "household" in sub_df.columns else None
    categories_df = build_youtube_categories_df(sub_df) if "youtube_categories" in sub_df.columns else pd.DataFrame()

    search_data = _list_col(
        sub_df, "search_activity", "queries",
        transform=lambda items: [it.get("query") for it in items if isinstance(it, dict) and it.get("query")],
    )
    likes_data = _list_col(
        sub_df, "youtube_likes", "videos",
        transform=lambda items: [
            {
                "video_title": (it.get("video_title") or it.get("channel_name") or "").strip(),
                "channel_name": (it.get("channel_name") or "").strip(),
            }
            for it in items
            if isinstance(it, dict) and (it.get("video_title") or it.get("channel_name"))
        ],
    )
    watches_data = _list_col(
        sub_df, "youtube_watches", "videos",
        transform=lambda items: [
            {
                "video_title": (it.get("video_title") or it.get("channel_name") or "").strip(),
                "channel_name": (it.get("channel_name") or "").strip(),
            }
            for it in items
            if isinstance(it, dict) and (it.get("video_title") or it.get("channel_name"))
        ],
    )
    channels_data = _list_col(
        sub_df, "top_youtube_channels", "channels",
        transform=lambda items: [
            {"channel_name": it.get("channel_name", ""), "watch_count": int(it.get("watch_count", 0) or 0)}
            for it in items
            if isinstance(it, dict) and it.get("channel_name")
        ],
    )
    tiktok_data = _list_col(
        sub_df, "tiktok_comments", "comments",
        transform=lambda items: [it.get("comment") for it in items if isinstance(it, dict) and it.get("comment")],
    )
    urls_data = _list_col(
        sub_df, "top_urls", "urls",
        transform=lambda items: [
            {"domain": it.get("domain", ""), "visit_count": int(it.get("visit_count", 0) or 0)}
            for it in items
            if isinstance(it, dict) and it.get("domain")
        ],
    )
    prodcat_data = _list_col(
        sub_df, "product_categories", "categories",
        transform=lambda items: [
            {"category_id": it.get("category_id", ""), "share": float(it.get("share", 0.0) or 0.0)}
            for it in items
            if isinstance(it, dict) and it.get("category_id")
        ],
    )
    orders_data = _list_col(
        sub_df, "amazon_orders", "orders",
        transform=lambda items: [
            {
                "product_name": it.get("product_name", "").strip(),
                "order_date": it.get("order_date"),
                "quantity": it.get("quantity", 1) or 1,
                "total_owed": it.get("total_owed"),
                "currency_code": it.get("currency_code"),
            }
            for it in items
            if isinstance(it, dict) and it.get("product_name")
        ],
    )
    apps_data = _list_col(
        sub_df, "top_apps", "apps",
        transform=lambda items: [
            {"app_name": it.get("app_name", ""), "use_count": int(it.get("use_count", 0) or 0)}
            for it in items
            if isinstance(it, dict) and it.get("app_name")
        ],
    )
    ios_data = _list_col(
        sub_df, "ios_apps", "apps",
        transform=lambda items: [
            {"app_name": it.get("app_name", ""), "app_bundle_id": it.get("app_bundle_id", "")}
            for it in items
            if isinstance(it, dict) and it.get("app_name")
        ],
    )

    print("Rendering text sections per user...")
    intro = scaffolding["persona_intro"]
    records: List[dict] = []

    for uid in tqdm(sub_df.index, desc="  Rendering"):
        try:
            prompt = intro
            prompt = add_user_demographics(prompt, uid, users_df, lang=LANG)
            if household_df is not None:
                prompt = add_household_info(prompt, uid, household_df, lang=LANG)
            if not categories_df.empty:
                prompt = add_youtube_categories(
                    prompt, uid, categories_df, top_n=section_caps["youtube_categories"], lang=LANG,
                )
            prompt = add_search_activity(
                prompt, uid, n=section_caps["search_activity"], lang=LANG, search_data=search_data,
            )
            prompt = add_youtube_likes(
                prompt, uid, n=section_caps["youtube_likes"], lang=LANG, likes_data=likes_data,
            )
            prompt = add_youtube_watches(
                prompt, uid, n=section_caps["youtube_watches"], lang=LANG, watches_data=watches_data,
            )
            prompt = add_top_youtube_channels(
                prompt, uid, n=section_caps["top_youtube_channels"], lang=LANG, channels_data=channels_data,
            )
            prompt = add_tiktok_comments(
                prompt, uid, n=section_caps["tiktok_comments"], lang=LANG, comments_data=tiktok_data,
            )
            prompt = add_top_urls(
                prompt, uid, n=section_caps["top_urls"], lang=LANG, urls_data=urls_data,
            )
            prompt = add_product_categories(
                prompt, uid, n=section_caps["product_categories"], lang=LANG, categories_data=prodcat_data,
            )
            prompt = add_amazon_orders(
                prompt, uid, n=section_caps["amazon_orders"], lang=LANG, orders_data=orders_data,
            )
            prompt = add_top_apps(
                prompt, uid, n=section_caps["top_apps"], lang=LANG, apps_data=apps_data,
            )
            prompt = add_ios_apps(
                prompt, uid, n=section_caps["ios_apps"], lang=LANG, apps_data=ios_data,
            )

            sections = parse_prompt_sections(prompt)
            sections["ig_comments"] = render_ig_comments(sub_df.at[uid, "ig_comments"] if "ig_comments" in sub_df.columns else [])
            sections["tiktok_shop_orders"] = render_tiktok_shop_orders(sub_df.at[uid, "tiktok_shop_orders"] if "tiktok_shop_orders" in sub_df.columns else [])
            sections["email_transactions"] = render_email_transactions(sub_df.at[uid, "email_transactions"] if "email_transactions" in sub_df.columns else [])
            sections["user_id"] = uid
            records.append(sections)
        except Exception as exc:
            print(f"  Error for {uid}: {exc}")
            records.append({"user_id": uid})

    profiles_df = pd.DataFrame(records).set_index("user_id")
    profiles_df.index.name = "user_id"
    cols_ordered = [c for c in SECTION_COLS if c in profiles_df.columns]
    extra = [c for c in profiles_df.columns if c not in cols_ordered]
    profiles_df = profiles_df[cols_ordered + extra]

    # The all-sections rendering is a byproduct, and a large one — it carries every data type,
    # including the ones no variant of this run will use.
    if args.write_full:
        profiles_df.to_parquet(out_path)
        print(f"\nSaved: {out_path} ({len(profiles_df)} users, all sections)")

    print("\nNon-null counts per section:")
    for col in SECTION_COLS:
        if col in profiles_df.columns:
            n = profiles_df[col].notna().sum()
            pct = 100 * n / len(profiles_df) if len(profiles_df) else 0
            print(f"  {col:30s} {n:5d} / {len(profiles_df)} ({pct:.0f}%)")

    # One file per variant, holding only that variant's sections.
    variants = select_variants(cohort, args)

    if not variants:
        print("\nNo variants selected — only the full rendering was written.")
        return

    write_variants(profiles_df, cohort, variants, categories)


if __name__ == "__main__":
    main()

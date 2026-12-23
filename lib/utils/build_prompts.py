"""Build behavioral system prompts for users."""

import os
import re
import sys
from pathlib import Path
from typing import List, Optional
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from tqdm import tqdm

# Resolve lib/utils/ directory for sibling imports
_lib_utils = str(Path(__file__).resolve().parent)
if _lib_utils not in sys.path:
    sys.path.insert(0, _lib_utils)

from clickhouse_query_utils import (
    get_clickhouse_client,
    get_searches_batch,
    get_youtube_activity_batch,
    get_top_youtube_channels_batch,
    get_tiktok_comments_batch,
    get_top_urls_batch,
    get_page_titles_for_urls_batch,
    get_product_categories_batch,
    get_amazon_orders_batch,
    get_top_apps_batch,
    get_ios_apps_batch,
    get_user_features_by_type,
)
from survey_utils import (
    get_survey_answers,
    handle_household_survey_de,
)
from prompt_builder import build_full_prompt


# ── Section columns (in prompt order) ───────────────────────────────────────

SECTION_COLS = [
    'intro',
    'demographics',
    'household',
    'youtube_categories',
    'search_activity',
    'youtube_likes',
    'youtube_watches',
    'top_youtube_channels',
    'tiktok_comments',
    'ig_comments',
    'top_urls',
    'product_categories',
    'amazon_orders',
    'tiktok_shop_orders',
    'email_transactions',
    'top_apps',
    'ios_apps',
]


# ── Prompt parsing & assembly ────────────────────────────────────────────────

def parse_prompt_sections(full_prompt: str) -> dict:
    """Parse a full prompt into its individual sections (without XML tags)."""
    sections = {col: None for col in SECTION_COLS}

    # Intro: everything before the first XML tag
    first_tag = re.search(r'<[a-z_]+>', full_prompt)
    if first_tag:
        intro = full_prompt[:first_tag.start()].strip()
    else:
        intro = full_prompt.strip()
    if intro:
        sections['intro'] = intro

    # Each XML-tagged section
    for match in re.finditer(r'<([a-z_]+)>\n?(.*?)</\1>', full_prompt, re.DOTALL):
        tag = match.group(1)
        content = match.group(2).strip()
        if tag in sections and content:
            sections[tag] = content

    return sections


def build_prompt(
    row: pd.Series,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
) -> str:
    """Assemble a system prompt on-the-fly from stored sections."""
    if include is not None:
        cols = [c for c in SECTION_COLS if c in include]
    elif exclude is not None:
        cols = [c for c in SECTION_COLS if c not in exclude]
    else:
        cols = SECTION_COLS

    parts = []
    for col in cols:
        val = row.get(col)
        if pd.notna(val) and val:
            parts.append(val)

    return "\n\n".join(parts)


# ── Data loading ────────────

def load_users() -> pd.DataFrame:
    """Return one row per participant with id, gender and birth year."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def load_base_data() -> tuple:
    """Load base data: users, household, YouTube categories/topics."""
    load_dotenv(override=True)  # Expects .env to already be on the search path or loaded by caller

    print("Loading base data...")

    # Users
    print("  - Loading users...")
    users = load_users()
    users['age'] = datetime.now().year - users['birth_year']
    users['gender'] = users['gender'].map({'male': 1, 'female': 0})
    users['id'] = users['id'].astype(str)
    users = users[['id', 'gender', 'age']].set_index('id')
    print(f"    Fetched {len(users)} users")

    # Household survey
    print("  - Loading household survey data...")
    household_survey_id = "b2914232-4dd8-4b41-b8f3-af235b5c4351"
    responses_hh = get_survey_answers(household_survey_id)
    responses_hh = handle_household_survey_de(responses_hh, clean=True)

    # YouTube categories
    print("  - Loading YouTube categories...")
    res = get_user_features_by_type('interest_youtube_categories')
    df = pd.DataFrame(res)
    interest_youtube_categories = df.pivot_table(
        index='user_id', columns='label', values='value_num',
        aggfunc='first', fill_value=0.0,
    )

    # YouTube topics
    print("  - Loading YouTube topics...")
    res = get_user_features_by_type('interest_youtube_topics')
    df = pd.DataFrame(res)
    interest_youtube_topics = df.pivot_table(
        index='user_id', columns='label', values='value_num',
        aggfunc='first', fill_value=0.0,
    )

    print(f"  Base data loaded: {len(users)} users, {len(responses_hh)} household records")
    return users, responses_hh, interest_youtube_categories, interest_youtube_topics


def fetch_activity_data(
    user_ids: List[str],
    client=None,
    days_back: int = 365,
) -> tuple:
    """Fetch all ClickHouse activity data for a batch of users."""
    print(f"  Fetching activity data for {len(user_ids)} users...")

    if client is None:
        client = get_clickhouse_client()

    search_df = get_searches_batch(user_ids=user_ids, n_per_user=50, days_back=days_back, client=client)
    likes_df = get_youtube_activity_batch(user_ids=user_ids, action='like', n_per_user=20, days_back=days_back, client=client)
    watches_df = get_youtube_activity_batch(user_ids=user_ids, action='watch', n_per_user=50, days_back=days_back, client=client)
    channels_df = get_top_youtube_channels_batch(user_ids=user_ids, n_per_user=15, days_back=days_back, client=client)
    tiktok_df = get_tiktok_comments_batch(user_ids=user_ids, n_per_user=15, days_back=days_back, client=client)
    urls_df = get_top_urls_batch(user_ids=user_ids, n_per_user=20, days_back=days_back, client=client)
    page_titles_df = pd.DataFrame({'page_titles': {uid: [] for uid in user_ids}})
    categories_df = get_product_categories_batch(user_ids=user_ids, n=15, client=client)
    orders_df = get_amazon_orders_batch(user_ids=user_ids, n_per_user=25, days_back=730, client=client)
    apps_df = get_top_apps_batch(user_ids=user_ids, n_per_user=25, days_back=days_back, client=client)
    ios_apps_df = get_ios_apps_batch(user_ids=user_ids, n_per_user=25, days_back=days_back, client=client)

    print(f"  Activity data fetched.")
    return (search_df, likes_df, watches_df, channels_df, tiktok_df,
            urls_df, page_titles_df, categories_df, orders_df, apps_df, ios_apps_df)


# ── Main ─────────────────────────────────────────────────────────────────────

def build_prompt_dataframe(user_ids: List[str], batch_size: int = 200) -> pd.DataFrame:
    """Build behavioral prompts for a list of users."""
    user_ids = [str(uid) for uid in user_ids]

    # Load base data from Supabase
    users, responses_hh, yt_categories, yt_topics = load_base_data()

    records = []
    ch_client = get_clickhouse_client()

    for i in range(0, len(user_ids), batch_size):
        batch = user_ids[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(user_ids) + batch_size - 1) // batch_size
        print(f"\nBatch {batch_num}/{total_batches} ({len(batch)} users)")

        # Fetch ClickHouse activity data for this batch
        (search_df, likes_df, watches_df, channels_df, tiktok_df,
         urls_df, page_titles_df, categories_df, orders_df, apps_df, ios_apps_df
        ) = fetch_activity_data(batch, client=ch_client)

        # Build prompts and parse into sections
        for uid in tqdm(batch, desc="  Building prompts"):
            try:
                full_prompt = build_full_prompt(
                    user_id=uid,
                    users=users,
                    interest_youtube_categories=yt_categories,
                    interest_youtube_topics=yt_topics,
                    household_data=responses_hh,
                    lang='de',
                    include_demographics=True,
                    include_household=True,
                    include_categories=True,
                    include_topics=False,
                    include_search_activity=True,
                    include_youtube_likes=True,
                    include_youtube_watches=True,
                    include_top_youtube_channels=True,
                    include_tiktok_comments=True,
                    include_top_urls=True,
                    include_page_titles_for_urls=False,
                    include_product_categories=True,
                    include_amazon_orders=True,
                    include_top_apps=True,
                    include_ios_apps=True,
                    search_data=search_df,
                    likes_data=likes_df,
                    watches_data=watches_df,
                    top_youtube_channels_data=channels_df,
                    tiktok_comments_data=tiktok_df,
                    top_urls_data=urls_df,
                    page_titles_data=page_titles_df,
                    product_categories_data=categories_df,
                    amazon_orders_data=orders_df,
                    top_apps_data=apps_df,
                    ios_apps_data=ios_apps_df,
                )
                sections = parse_prompt_sections(full_prompt)
                sections['user_id'] = uid
                records.append(sections)
            except Exception as e:
                print(f"  Error for {uid}: {e}")

    print(f"\nSuccessfully built {len(records)} prompts")

    prompts_df = pd.DataFrame(records).set_index('user_id')
    return prompts_df

"""Utility functions for building the text profiles."""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import os
from datetime import datetime, timedelta
import sys

# Add lib/utils to path for sibling imports
_lib_utils = str(Path(__file__).resolve().parent)
if _lib_utils not in sys.path:
    sys.path.insert(0, _lib_utils)

try:
    from clickhouse_query_utils import (
        get_clickhouse_client,
        get_recent_searches,
        get_youtube_activity,
    )
except ImportError:
    get_clickhouse_client = None
    get_recent_searches = None
    get_youtube_activity = None

try:
    from taxonomies.product_taxonomy import CategoryIndex
except ImportError:
    CategoryIndex = None


def _safe_get_user_data(data_df: pd.DataFrame, user_id: str, column_name: str, max_items: Optional[int] = None):
    """Safely retrieve user data from a DataFrame with error handling."""
    try:
        # Convert index to string for comparison
        index_str = data_df.index.astype(str)
        if user_id in index_str:
            idx_pos = index_str.get_loc(user_id)
            data = data_df.iloc[idx_pos][column_name]
            if isinstance(data, list):
                return data[:max_items] if max_items else data
            else:
                return []
        else:
            return []
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        print(f"⚠️ Error accessing {column_name} for user {user_id}: {e}")
        return []


def load_scaffolding(lang: str = 'en') -> Dict[str, str]:
    """Load scaffolding text for the specified language."""
    scaffolding_path = Path(__file__).parent.parent / 'prompts' / f'scaffolding/{lang}.json'
    
    with open(scaffolding_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_youtube_category_names(lang: str = 'en') -> Dict[str, str]:
    """Load YouTube category name mappings for the specified language."""
    categories_path = Path(__file__).parent.parent / 'prompts' / f'youtube_categories/{lang}.json'
    
    with open(categories_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_household_translations(lang: str = 'en') -> Dict[str, Dict[str, str]]:
    """Load household survey response translations for the specified language."""
    translations_path = Path(__file__).parent.parent / 'prompts' / f'household_translations/{lang}.json'
    
    with open(translations_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# Cache the product taxonomy index
_product_taxonomy_cache: Optional[Any] = None

def load_product_taxonomy():
    """Load the Shopify product taxonomy from file and create a CategoryIndex.
    Cached after first load."""
    global _product_taxonomy_cache
    
    if _product_taxonomy_cache is not None:
        return _product_taxonomy_cache
    
    if CategoryIndex is None:
        print("⚠️ CategoryIndex not available, cannot load product taxonomy")
        return None
    
    try:
        taxonomy_path = Path(__file__).resolve().parent / 'taxonomies' / 'taxonomy.txt'
        
        if not taxonomy_path.exists():
            print(f"⚠️ Product taxonomy file not found at {taxonomy_path}")
            return None
        
        with open(taxonomy_path, 'r', encoding='utf-8') as f:
            taxonomy_text = f.read()
        
        _product_taxonomy_cache = CategoryIndex.from_text(taxonomy_text)
        print(f"✅ Loaded product taxonomy with {len(list(_product_taxonomy_cache.iter_leaves()))} leaf categories")
        return _product_taxonomy_cache
        
    except Exception as e:
        print(f"⚠️ Error loading product taxonomy: {e}")
        return None


def add_user_demographics(
    prompt_base: str,
    user_id: str,
    users: pd.DataFrame,
    lang: str = 'en'
) -> str:
    """Add basic demographic information (age, gender) to the prompt base."""
    prompt = prompt_base
    
    # Check if user exists in the dataframe
    if user_id not in users.index:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    user_data = users.loc[user_id]
    
    # Build demographic content
    content = f"{scaffolding['profile_header']}\n\n"
    
    # Add age if available
    if pd.notna(user_data.get('age')):
        age = int(user_data['age'])
        content += f"{scaffolding['age_label']} {age} {scaffolding['age_unit']}\n\n"
    
    # Add gender if available
    if pd.notna(user_data.get('gender')):
        gender_code = user_data['gender']
        gender_label = scaffolding['gender_male'] if gender_code == 1 else scaffolding['gender_female']
        content += f"{scaffolding['gender_label']} {gender_label}\n\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<demographics>\n{content}</demographics>"
    
    return prompt


def add_household_info(
    prompt: str,
    user_id: str,
    household_data: pd.DataFrame,
    lang: str = 'en'
) -> str:
    """Add household and background information to the prompt."""
    # Ensure index is string type
    household_data = household_data.copy()
    household_data.index = household_data.index.astype(str)
    
    # Check if user exists in the dataframe
    if user_id not in household_data.index:
        return prompt
    
    # Load language-specific scaffolding and translations
    scaffolding = load_scaffolding(lang)
    translations = load_household_translations(lang)
    
    user_data = household_data.loc[user_id]
    
    # Build household content
    content = f"{scaffolding['household_header']}\n\n"
    
    # Education information
    if pd.notna(user_data.get('education_years')):
        education_years = int(user_data['education_years'])
        has_degree = user_data.get('academic_degree', 0) == 1
        degree_text = scaffolding['education_degree_yes'] if has_degree else scaffolding['education_degree_no']
        content += f"{scaffolding['education_label']} {education_years} {scaffolding['education_years_suffix']} ({degree_text})\n\n"
    
    # Household composition
    if pd.notna(user_data.get('hh_adults_amount')) and pd.notna(user_data.get('hh_children_amount')):
        adults = int(user_data['hh_adults_amount'])
        children = int(user_data['hh_children_amount'])
        
        if adults == 1 and children == 0:
            composition_text = scaffolding['household_composition_single']
        else:
            parts = []
            if adults > 0:
                adults_label = (scaffolding['household_composition_adults_only_plural'] 
                               if adults > 1 else scaffolding['household_composition_adults_only'])
                parts.append(f"{adults} {adults_label}")
            if children > 0:
                children_label = (scaffolding['household_composition_with_children_plural'] 
                                 if children > 1 else scaffolding['household_composition_with_children'])
                parts.append(f"{children} {children_label}")
            
            if lang == 'de':
                composition_text = f"Sie leben mit {' und '.join(parts)} zusammen"
            else:
                composition_text = f"You live with {' and '.join(parts)}"
        
        content += f"{scaffolding['household_composition_label']} {composition_text}\n\n"
    
    # Marital status
    if pd.notna(user_data.get('is_married')):
        is_married = user_data['is_married'] == 1
        marital_status = (scaffolding['marital_status_married'] if is_married 
                         else scaffolding['marital_status_not_married'])
        content += f"{scaffolding['marital_status_label']} {marital_status}\n\n"
    
    # Income level (categorized)
    if pd.notna(user_data.get('net_equiv_income')):
        income = user_data['net_equiv_income']
        
        if income < 1500:
            income_category = scaffolding['income_low']
        elif income < 2100:
            income_category = scaffolding['income_medium_low']
        elif income < 2900:
            income_category = scaffolding['income_medium_high']
        else:
            income_category = scaffolding['income_high']
        
        content += f"{scaffolding['income_label']} {income_category}\n\n"
    
    # Employment status (question ID: 11942d09-1468-4297-9d18-28cc36d235b3)
    employment_key = '11942d09-1468-4297-9d18-28cc36d235b3'
    if employment_key in user_data.index and pd.notna(user_data.get(employment_key)):
        employment = user_data[employment_key]
        if isinstance(employment, str) and employment and employment != "Möchte ich nicht angeben":
            # Translate if available, otherwise use original
            employment_text = translations['employment'].get(employment, employment)
            content += f"{scaffolding['employment_label']} {employment_text}\n\n"
    
    # Housing situation (question ID: 681532b5-2cac-47d4-a1e3-fbfcfde609d6)
    housing_key = '681532b5-2cac-47d4-a1e3-fbfcfde609d6'
    if housing_key in user_data.index and pd.notna(user_data.get(housing_key)):
        housing_answer = user_data[housing_key]
        if not isinstance(housing_answer, str):
            housing_answer = None

        housing_map = {
            'Ich besitze meine Wohnung / mein Haus (mit oder ohne Kredit)': 'housing_own',
            'Ich miete meine Wohnung / mein Haus': 'housing_rent',
            'Ich lebe bei Eltern oder Verwandten und zahle keine Miete': 'housing_family',
            'Studentenwohnheim oder WG / geteilte Unterkunft': 'housing_shared',
            'Etwas anderes': 'housing_other'
        }
        
        housing_key_mapped = housing_map.get(housing_answer)
        if housing_key_mapped:
            housing_text = scaffolding[housing_key_mapped]
            content += f"{scaffolding['housing_label']} {housing_text}\n\n"
    
    # Professional field (question ID: 4516f974-cc58-4e5c-a168-9bc2352e9f94)
    field_key = '4516f974-cc58-4e5c-a168-9bc2352e9f94'
    if field_key in user_data.index and pd.notna(user_data.get(field_key)):
        field = user_data[field_key]
        if isinstance(field, str) and field and field not in ["Möchte ich nicht angeben", "Etwas anderes"]:
            # Translate if available, otherwise use original
            field_text = translations['professional_field'].get(field, field)
            content += f"{scaffolding['field_label']} {field_text}\n\n"
    
    # Online shopping spending (question ID: 72b430f8-1a7b-456d-89eb-763591f59cfc)
    shopping_key = '72b430f8-1a7b-456d-89eb-763591f59cfc'
    if shopping_key in user_data.index and pd.notna(user_data.get(shopping_key)):
        shopping_answer = user_data[shopping_key]
        if not isinstance(shopping_answer, str):
            shopping_answer = None

        shopping_map = {
            'Weniger als 50 €': 'shopping_very_low',
            '50-99 €': 'shopping_low',
            '100-249 €': 'shopping_medium',
            '250-499 €': 'shopping_medium_high',
            '500-999 €': 'shopping_high',
            '1.000 € oder mehr': 'shopping_very_high'
        }
        
        shopping_key_mapped = shopping_map.get(shopping_answer)
        if shopping_key_mapped:
            shopping_text = scaffolding[shopping_key_mapped]
            content += f"{scaffolding['shopping_label']} {shopping_text}\n\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<household>\n{content}</household>"
    
    return prompt


def add_youtube_categories(
    prompt: str,
    user_id: str,
    interest_youtube_categories: pd.DataFrame,
    top_n: int = 10,
    lang: str = 'en'
) -> str:
    """Add top N YouTube categories based on normalized interest scores."""
    
    interest_youtube_categories.index = interest_youtube_categories.index.astype(str)
    
    # Check if user exists in the dataframe
    if user_id not in interest_youtube_categories.index.astype(str):
        return prompt
    
    # Load language-specific scaffolding and category names
    scaffolding = load_scaffolding(lang)
    category_names = load_youtube_category_names(lang)
    
    # Normalize by subtracting column means
    normalized = interest_youtube_categories - interest_youtube_categories.mean()
    
    # Get user's normalized scores
    user_scores = normalized.loc[user_id]
    
    # Sort and get top N
    top_categories = user_scores.nlargest(top_n)
    
    # Only add section if there are categories with positive scores
    if len(top_categories) > 0 and top_categories.iloc[0] > 0:
        content = f"{scaffolding['youtube_categories_header']}\n\n"
        content += f"{scaffolding['youtube_categories_intro']}\n\n"
        
        for i, (category_key, score) in enumerate(top_categories.items(), 1):
            if score > 0:  # Only include positive scores
                # Get the human-readable category name, fallback to key if not found
                category_name = category_names.get(category_key, category_key)
                content += f"{i}. {category_name}\n"
        
        content += "\n"
        
        # Wrap in XML tags
        prompt += f"\n\n<youtube_categories>\n{content}</youtube_categories>"
    
    return prompt


def add_youtube_topics(
    prompt: str,
    user_id: str,
    interest_youtube_topics: pd.DataFrame,
    top_n: int = 10,
    lang: str = 'en'
) -> str:
    """Add top N YouTube topics based on normalized interest scores."""
    
    interest_youtube_topics.index = interest_youtube_topics.index.astype(str)
    
    # Check if user exists in the dataframe
    if user_id not in interest_youtube_topics.index:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    # Normalize by subtracting column means
    normalized = interest_youtube_topics - interest_youtube_topics.mean()
    
    # Get user's normalized scores
    user_scores = normalized.loc[user_id]
    
    # Sort and get top N
    top_topics = user_scores.nlargest(top_n)
    
    # Only add section if there are topics with positive scores
    if len(top_topics) > 0 and top_topics.iloc[0] > 0:
        content = f"{scaffolding['youtube_topics_header']}\n\n"
        content += f"{scaffolding['youtube_topics_intro']}\n\n"
        
        for i, (topic, score) in enumerate(top_topics.items(), 1):
            if score > 0:  # Only include positive scores
                content += f"{i}. {topic}\n"
        
        content += "\n"
        
        # Wrap in XML tags
        prompt += f"\n\n<youtube_topics>\n{content}</youtube_topics>"
    
    return prompt


def add_search_activity(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    search_data: Optional[pd.DataFrame] = None
) -> str:
    """Add recent search activity to the prompt."""
    # Get searches from DataFrame or database
    if search_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        search_index_str = search_data.index.astype(str)
        
        if user_id in search_index_str:
            # Get the positional index
            idx_pos = search_index_str.get_loc(user_id)
            searches = search_data.iloc[idx_pos]['queries'][:n]
        else:
            searches = []
    elif get_recent_searches is not None:
        searches = get_recent_searches(user_id, n=n)
    else:
        return prompt
    
    if not searches or len(searches) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['search_activity_header']}\n\n"
    content += f"{scaffolding['search_activity_intro']}\n\n"
    
    for i, query in enumerate(searches, 1):
        content += f"{i}. {query}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<search_activity>\n{content}</search_activity>"
    
    return prompt


def add_youtube_likes(
    prompt: str,
    user_id: str,
    n: int = 10,
    lang: str = 'en',
    likes_data: Optional[pd.DataFrame] = None
) -> str:
    """Add YouTube liked videos to the prompt."""
    # Get likes from DataFrame or database
    if likes_data is not None:
        likes = _safe_get_user_data(likes_data, user_id, 'videos', n)
    elif get_youtube_activity is not None:
        likes = get_youtube_activity(user_id, action='like', n=n)
    else:
        return prompt
    
    if not likes or len(likes) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['youtube_likes_header']}\n\n"
    content += f"{scaffolding['youtube_likes_intro']}\n\n"
    
    for i, video in enumerate(likes, 1):
        video_title = video['video_title']
        channel_name = video['channel_name']
        if channel_name:
            content += f"{i}. {video_title} (by {channel_name})\n"
        else:
            content += f"{i}. {video_title}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<youtube_likes>\n{content}</youtube_likes>"
    
    return prompt


def add_youtube_watches(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    watches_data: Optional[pd.DataFrame] = None
) -> str:
    """Add YouTube watched videos to the prompt."""
    # Get watches from DataFrame or database
    if watches_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        watches_index_str = watches_data.index.astype(str)
        if user_id in watches_index_str:
            # Get the positional index
            idx_pos = watches_index_str.get_loc(user_id)
            watches = watches_data.iloc[idx_pos]['videos'][:n]
        else:
            watches = []
    elif get_youtube_activity is not None:
        watches = get_youtube_activity(user_id, action='watch', n=n)
    else:
        return prompt
    
    if not watches or len(watches) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['youtube_watches_header']}\n\n"
    content += f"{scaffolding['youtube_watches_intro']}\n\n"
    
    for i, video in enumerate(watches, 1):
        video_title = video['video_title']
        channel_name = video['channel_name']
        if channel_name:
            content += f"{i}. {video_title} (by {channel_name})\n"
        else:
            content += f"{i}. {video_title}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<youtube_watches>\n{content}</youtube_watches>"
    
    return prompt


def add_page_titles_for_urls(
    prompt: str,
    user_id: str,
    target_domains: List[str],
    n: int = 80,
    lang: str = 'en',
    page_titles_data: Optional[pd.DataFrame] = None
) -> str:
    """Add page titles from specific domains/URLs to the prompt."""
    # Get page titles from DataFrame
    if page_titles_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        page_titles_index_str = page_titles_data.index.astype(str)
        if user_id in page_titles_index_str:
            # Get the positional index
            idx_pos = page_titles_index_str.get_loc(user_id)
            page_titles = page_titles_data.iloc[idx_pos]['page_titles'][:n]
        else:
            page_titles = []
    else:
        # No database fallback yet
        return prompt
    
    if not page_titles or len(page_titles) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    # Format the domain list for the header
    domains_formatted = ", ".join(target_domains)
    
    content = f"{scaffolding['page_titles_header']}\n\n"
    content += f"{scaffolding['page_titles_intro']} ({domains_formatted})\n\n"
    
    for i, page_data in enumerate(page_titles, 1):
        title = page_data['title']
        domain = page_data['domain']
        content += f"{i}. [{domain}] {title}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<page_titles>\n{content}</page_titles>"
    
    return prompt


def add_top_youtube_channels(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    channels_data: Optional[pd.DataFrame] = None
) -> str:
    """Add top YouTube channels to the prompt."""
    # Get channels from DataFrame or database
    if channels_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        channels_index_str = channels_data.index.astype(str)
        if user_id in channels_index_str:
            # Get the positional index
            idx_pos = channels_index_str.get_loc(user_id)
            channels = channels_data.iloc[idx_pos]['channels'][:n]
        else:
            channels = []
    else:
        # No database fallback yet
        return prompt
    
    if not channels or len(channels) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['top_youtube_channels_header']}\n\n"
    content += f"{scaffolding['top_youtube_channels_intro']}\n\n"
    
    for i, channel_data in enumerate(channels, 1):
        channel_name = channel_data['channel_name']
        watch_count = channel_data['watch_count']
        content += f"{i}. {channel_name} ({watch_count} videos)\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<top_youtube_channels>\n{content}</top_youtube_channels>"
    
    return prompt


def add_tiktok_comments(
    prompt: str,
    user_id: str,
    n: int = 15,
    lang: str = 'en',
    comments_data: Optional[pd.DataFrame] = None
) -> str:
    """Add TikTok comments to the prompt."""
    # Get comments from DataFrame or database
    if comments_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        comments_index_str = comments_data.index.astype(str)
        if user_id in comments_index_str:
            # Get the positional index
            idx_pos = comments_index_str.get_loc(user_id)
            comments = comments_data.iloc[idx_pos]['comments'][:n]
        else:
            comments = []
    else:
        # No database fallback for TikTok comments yet
        return prompt
    
    if not comments or len(comments) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['tiktok_comments_header']}\n\n"
    content += f"{scaffolding['tiktok_comments_intro']}\n\n"
    
    for i, comment in enumerate(comments, 1):
        content += f"{i}. {comment}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<tiktok_comments>\n{content}</tiktok_comments>"
    
    return prompt


def add_top_urls(
    prompt: str,
    user_id: str,
    n: int = 20,
    lang: str = 'en',
    urls_data: Optional[pd.DataFrame] = None
) -> str:
    """Add top visited domains to the prompt."""
    # Get domains from DataFrame or database
    if urls_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        urls_index_str = urls_data.index.astype(str)
        if user_id in urls_index_str:
            # Get the positional index
            idx_pos = urls_index_str.get_loc(user_id)
            urls = urls_data.iloc[idx_pos]['urls'][:n]
        else:
            urls = []
    else:
        # No database fallback for browsing yet
        return prompt
    
    if not urls or len(urls) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['top_urls_header']}\n\n"
    content += f"{scaffolding['top_urls_intro']}\n\n"
    
    for i, url_data in enumerate(urls, 1):
        domain = url_data['domain']
        visit_count = url_data['visit_count']
        content += f"{i}. {domain} - {visit_count}x\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<top_urls>\n{content}</top_urls>"
    
    return prompt


def add_product_categories(
    prompt: str,
    user_id: str,
    n: int = 15,
    lang: str = 'en',
    categories_data: Optional[pd.DataFrame] = None
) -> str:
    """Add top product categories from browsing data to the prompt."""
    # Get categories from DataFrame
    if categories_data is not None:
        # Don't modify the original DataFrame - convert index for comparison only
        categories_index_str = categories_data.index.astype(str)
        if user_id in categories_index_str:
            # Get the positional index
            idx_pos = categories_index_str.get_loc(user_id)
            categories = categories_data.iloc[idx_pos]['categories'][:n]
        else:
            categories = []
    else:
        # No database fallback yet
        return prompt
    
    if not categories or len(categories) == 0:
        return prompt
    
    # Load product taxonomy
    taxonomy = load_product_taxonomy()
    if taxonomy is None:
        # Cannot decode category IDs without taxonomy
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['product_categories_header']}\n\n"
    content += f"{scaffolding['product_categories_intro']}\n\n"
    
    for i, cat_data in enumerate(categories, 1):
        category_id = cat_data['category_id']
        share = cat_data['share']
        
        # Look up the category name in the taxonomy
        node = taxonomy.get_by_id(category_id)
        if node:
            # Use the full path for better context
            category_name = node.path_str()
        else:
            # Fallback to ID if not found
            category_name = category_id
        
        # Format share as percentage
        share_pct = int(share * 100)
        content += f"{i}. {category_name} ({share_pct}%)\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<product_categories>\n{content}</product_categories>"
    
    return prompt


# ── Purchase formatting ──────────────────────────────────────────────────────
# Shared by every purchase section (Amazon here, TikTok Shop and email receipts in
# 02_build_profiles.py) so that all three show the same set of facts.

def format_purchase_amount(amount, currency=None) -> str:
    """'16.35 EUR'. Accepts floats, Decimals, and already-formatted strings."""
    if amount is None:
        return ""
    text = str(amount).strip()
    if not text:
        return ""
    try:
        value = f"{float(text):.2f}"
    except (TypeError, ValueError):
        return text  # e.g. TikTok Shop's total_price, already '9.66 EUR'
    currency = (currency or "").strip()
    return f"{value} {currency}".strip()


def format_purchase_quantity(quantity) -> str:
    """'1 Position' / '3 Positionen'. Empty when the source has no quantity."""
    try:
        count = int(quantity)
    except (TypeError, ValueError):
        return ""
    return "" if count < 1 else ("1 Position" if count == 1 else f"{count} Positionen")


def format_purchase_line(i, title, merchant="", quantity=None, amount="", date_str="") -> str:
    """One purchase as 'N. title — merchant, quantity, amount (date)'."""
    details = [p for p in (merchant, format_purchase_quantity(quantity), amount) if p]
    head = f"{title} — {', '.join(details)}" if details else str(title)
    return f"{i}. {head} ({date_str})" if date_str else f"{i}. {head}"


def add_amazon_orders(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    orders_data: Optional[pd.DataFrame] = None
) -> str:
    """Add recent Amazon physical orders to the prompt."""
    # Get orders from DataFrame
    if orders_data is not None:
        try:
            # Don't modify the original DataFrame - convert index for comparison only
            orders_index_str = orders_data.index.astype(str)
            if user_id in orders_index_str:
                # Get the positional index
                idx_pos = orders_index_str.get_loc(user_id)
                orders = orders_data.iloc[idx_pos]['orders']
                if isinstance(orders, list):
                    orders = orders[:n]
                else:
                    orders = []
            else:
                orders = []
        except (TypeError, KeyError, AttributeError) as e:
            print(f"⚠️ Error accessing Amazon orders for user {user_id}: {e}")
            return prompt
    else:
        # No database fallback yet
        return prompt
    
    if not orders or len(orders) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['amazon_orders_header']}\n\n"
    content += f"{scaffolding['amazon_orders_intro']}\n\n"
    
    for i, order in enumerate(orders, 1):
        # Format date nicely
        order_date = order['order_date']
        if hasattr(order_date, 'strftime'):
            date_str = order_date.strftime('%Y-%m-%d')
        else:
            date_str = str(order_date).split(' ')[0]  # Extract date part

        content += format_purchase_line(
            i,
            title=order['product_name'],
            quantity=order.get('quantity'),
            amount=format_purchase_amount(order.get('total_owed'), order.get('currency_code')),
            date_str=date_str,
        ) + "\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<amazon_orders>\n{content}</amazon_orders>"
    
    return prompt


def add_top_apps(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    apps_data: Optional[pd.DataFrame] = None
) -> str:
    """Add top used Android apps to the prompt."""
    # Get apps from DataFrame
    if apps_data is not None:
        try:
            # Don't modify the original DataFrame - convert index for comparison only
            apps_index_str = apps_data.index.astype(str)
            if user_id in apps_index_str:
                # Get the positional index
                idx_pos = apps_index_str.get_loc(user_id)
                apps = apps_data.iloc[idx_pos]['apps']
                if isinstance(apps, list):
                    apps = apps[:n]
                else:
                    apps = []
            else:
                apps = []
        except (TypeError, KeyError, AttributeError) as e:
            print(f"⚠️ Error accessing top apps for user {user_id}: {e}")
            return prompt
    else:
        # No database fallback yet
        return prompt
    
    if not apps or len(apps) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['top_apps_header']}\n\n"
    content += f"{scaffolding['top_apps_intro']}\n\n"
    
    for i, app in enumerate(apps, 1):
        app_name = app['app_name']
        use_count = app['use_count']
        content += f"{i}. {app_name} ({use_count}x)\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<top_apps>\n{content}</top_apps>"
    
    return prompt


def add_ios_apps(
    prompt: str,
    user_id: str,
    n: int = 25,
    lang: str = 'en',
    apps_data: Optional[pd.DataFrame] = None
) -> str:
    """Add iOS app installations to the prompt."""
    # Get apps from DataFrame
    if apps_data is not None:
        try:
            # Don't modify the original DataFrame - convert index for comparison only
            apps_index_str = apps_data.index.astype(str)
            if user_id in apps_index_str:
                # Get the positional index
                idx_pos = apps_index_str.get_loc(user_id)
                apps = apps_data.iloc[idx_pos]['apps']
                if isinstance(apps, list):
                    apps = apps[:n]
                else:
                    apps = []
            else:
                apps = []
        except (TypeError, KeyError, AttributeError) as e:
            print(f"⚠️ Error accessing iOS apps for user {user_id}: {e}")
            return prompt
    else:
        # No database fallback yet
        return prompt
    
    if not apps or len(apps) == 0:
        return prompt
    
    # Load language-specific scaffolding
    scaffolding = load_scaffolding(lang)
    
    content = f"{scaffolding['ios_apps_header']}\n\n"
    content += f"{scaffolding['ios_apps_intro']}\n\n"
    
    for i, app in enumerate(apps, 1):
        app_name = app['app_name']
        content += f"{i}. {app_name}\n"
    
    content += "\n"
    
    # Wrap in XML tags
    prompt += f"\n\n<ios_apps>\n{content}</ios_apps>"
    
    return prompt


def filter_prompt_sections(
    prompt: str,
    exclude_sections: Optional[List[str]] = None,
    include_sections: Optional[List[str]] = None
) -> str:
    """Filter out or include specific XML-tagged sections from a prompt."""
    import re
    
    if include_sections is not None:
        # Extract only the specified sections
        result_parts = []
        
        # First, extract any content before the first XML tag (the intro)
        first_tag_match = re.search(r'<\w+>', prompt)
        if first_tag_match:
            intro = prompt[:first_tag_match.start()].strip()
            if intro:
                result_parts.append(intro)
        
        # Then extract each included section (content only, without tags)
        for section in include_sections:
            pattern = f'<{section}>(.*?)</{section}>'
            match = re.search(pattern, prompt, re.DOTALL)
            if match:
                content = match.group(1).strip()
                if content:
                    result_parts.append(content)
        
        return '\n\n'.join(result_parts)
    
    elif exclude_sections is not None:
        # Remove the specified sections
        result = prompt
        for section in exclude_sections:
            pattern = f'<{section}>.*?</{section}>'
            result = re.sub(pattern, '', result, flags=re.DOTALL)
        
        # Remove any remaining XML tags (extract content)
        def replace_with_content(match):
            return match.group(1).strip()
        
        result = re.sub(r'<\w+>(.*?)</\w+>', replace_with_content, result, flags=re.DOTALL)
        
        # Clean up multiple consecutive newlines
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result.strip()
    
    else:
        # No filtering - remove all XML tags
        def replace_with_content(match):
            return match.group(1).strip()
        
        result = re.sub(r'<\w+>(.*?)</\w+>', replace_with_content, prompt, flags=re.DOTALL)
        
        # Clean up multiple consecutive newlines
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result.strip()


def build_full_prompt(
    user_id: str,
    users: pd.DataFrame,
    interest_youtube_categories: pd.DataFrame,
    interest_youtube_topics: pd.DataFrame,
    household_data: pd.DataFrame = None,
    top_n: int = 10,
    lang: str = 'en',
    include_demographics: bool = True,
    include_household: bool = True,
    include_categories: bool = True,
    include_topics: bool = True,
    include_search_activity: bool = False,
    include_youtube_likes: bool = False,
    include_youtube_watches: bool = False,
    include_top_youtube_channels: bool = True,
    include_tiktok_comments: bool = True,
    include_top_urls: bool = True,
    include_page_titles_for_urls: bool = True,
    include_product_categories: bool = True,
    include_amazon_orders: bool = True,
    include_top_apps: bool = True,
    include_ios_apps: bool = True,
    n_searches: int = 50,
    n_likes: int = 20,
    n_watches: int = 50,
    n_top_youtube_channels: int = 15,
    n_tiktok_comments: int = 15,
    n_top_urls: int = 20,
    n_page_titles_for_urls: int = 80,
    n_product_categories: int = 15,
    n_amazon_orders: int = 25,
    n_top_apps: int = 25,
    n_ios_apps: int = 25,
    page_titles_target_domains: Optional[List[str]] = None,
    search_data: Optional[pd.DataFrame] = None,
    likes_data: Optional[pd.DataFrame] = None,
    watches_data: Optional[pd.DataFrame] = None,
    top_youtube_channels_data: Optional[pd.DataFrame] = None,
    tiktok_comments_data: Optional[pd.DataFrame] = None,
    top_urls_data: Optional[pd.DataFrame] = None,
    page_titles_data: Optional[pd.DataFrame] = None,
    product_categories_data: Optional[pd.DataFrame] = None,
    amazon_orders_data: Optional[pd.DataFrame] = None,
    top_apps_data: Optional[pd.DataFrame] = None,
    ios_apps_data: Optional[pd.DataFrame] = None,
) -> str:
    """Build the full prompt by successively adding all available user information."""
    scaffolding = load_scaffolding(lang)
    prompt = f"{scaffolding['persona_intro']}\n\n"
    
    if include_demographics:
        prompt = add_user_demographics(prompt, user_id, users, lang)
    if include_household and household_data is not None:
        prompt = add_household_info(prompt, user_id, household_data, lang)
    if include_categories:
        prompt = add_youtube_categories(prompt, user_id, interest_youtube_categories, top_n, lang)
    if include_topics:
        prompt = add_youtube_topics(prompt, user_id, interest_youtube_topics, top_n, lang)
    if include_search_activity:
        prompt = add_search_activity(prompt, user_id, n=n_searches, lang=lang, search_data=search_data)
    if include_youtube_likes:
        prompt = add_youtube_likes(prompt, user_id, n=n_likes, lang=lang, likes_data=likes_data)
    if include_youtube_watches:
        prompt = add_youtube_watches(prompt, user_id, n=n_watches, lang=lang, watches_data=watches_data)
    if include_top_youtube_channels:
        prompt = add_top_youtube_channels(prompt, user_id, n=n_top_youtube_channels, lang=lang, channels_data=top_youtube_channels_data)
    if include_tiktok_comments:
        prompt = add_tiktok_comments(prompt, user_id, n=n_tiktok_comments, lang=lang, comments_data=tiktok_comments_data)
    if include_top_urls:
        prompt = add_top_urls(prompt, user_id, n=n_top_urls, lang=lang, urls_data=top_urls_data)
    if include_page_titles_for_urls and page_titles_target_domains:
        prompt = add_page_titles_for_urls(prompt, user_id, target_domains=page_titles_target_domains, n=n_page_titles_for_urls, lang=lang, page_titles_data=page_titles_data)
    if include_product_categories:
        prompt = add_product_categories(prompt, user_id, n=n_product_categories, lang=lang, categories_data=product_categories_data)
    if include_amazon_orders:
        prompt = add_amazon_orders(prompt, user_id, n=n_amazon_orders, lang=lang, orders_data=amazon_orders_data)
    if include_top_apps:
        prompt = add_top_apps(prompt, user_id, n=n_top_apps, lang=lang, apps_data=top_apps_data)
    if include_ios_apps:
        prompt = add_ios_apps(prompt, user_id, n=n_ios_apps, lang=lang, apps_data=ios_apps_data)
    
    return prompt


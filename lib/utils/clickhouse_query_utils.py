"""Data access layer (withheld)."""
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

Client = Any


def get_clickhouse_client() -> Client:
    """Create a ClickHouse client using environment variables."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def retry_on_connection_error(max_retries: int = 3, delay: float = 2.0):
    """Decorator to retry ClickHouse queries on connection errors."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_user_features_by_type(
    feature_type: str,
    client: Optional[Client] = None,
    user_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Query user features by type."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_user_features_by_label(
    label: str,
    use_numeric_value: bool = True,
    client: Optional[Client] = None,
    user_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Query all user features with a specified label."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_recent_searches(
    user_id: str,
    n: int = 25,
    days_back: int = 365,
    recency_weight: float = 2.0,
    client: Optional[Client] = None,
) -> List[str]:
    """Get recent search queries for a user, with weighted random sampling favoring recent searches."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_youtube_activity(
    user_id: str,
    action: str = 'watch',
    n: int = 25,
    days_back: int = 365,
    recency_weight: float = 2.0,
    client: Optional[Client] = None,
) -> List[Dict[str, str]]:
    """Get recent YouTube activity for a user, with weighted random sampling favoring recent activity."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_searches_batch(
    user_ids: List[str],
    n_per_user: int = 50,
    days_back: int = 365,
    recency_weight: float = 2.0,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get recent searches for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_tiktok_comments_batch(
    user_ids: List[str],
    n_per_user: int = 25,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get longest TikTok comments for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_top_urls_batch(
    user_ids: List[str],
    n_per_user: int = 25,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get top visited domains (not full URLs) for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_top_youtube_channels_batch(
    user_ids: List[str],
    n_per_user: int = 15,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get top YouTube channels by interaction count for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_page_titles_for_urls_batch(
    user_ids: List[str],
    target_domains: List[str],
    n_per_user: int = 80,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get the last N distinct page titles for specific domains/URLs for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_youtube_activity_batch(
    user_ids: List[str],
    action: str = 'watch',
    n_per_user: int = 25,
    days_back: int = 365,
    recency_weight: float = 2.0,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get recent YouTube activity for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_product_categories_batch(
    user_ids: List[str],
    n: int = 15,
    client: Optional[Client] = None
) -> pd.DataFrame:
    """Get top N product categories for multiple users."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_amazon_orders_batch(
    user_ids: List[str],
    n_per_user: int = 25,
    days_back: int = 730,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get recent Amazon physical orders for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_ios_apps_batch(
    user_ids: List[str],
    n_per_user: int = 25,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get randomly selected iOS app installs for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def get_top_apps_batch(
    user_ids: List[str],
    n_per_user: int = 25,
    days_back: int = 365,
    client: Optional[Client] = None,
) -> pd.DataFrame:
    """Get top used Android apps for multiple users in a single query."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")

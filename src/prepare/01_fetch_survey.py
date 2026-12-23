"""Step 1: Fetch Big5 ground truth survey scores."""

import pandas as pd

from config import B5_SURVEY_ID, B5_TRANSACTION_ID, DATA_DIR, SURVEY_PATH, TARGET_COLS, load_env
from survey_utils import get_survey_answers, handle_big5_survey

load_env()


def get_consented_user_ids(transaction_id: int) -> set:
    """Return the ids of the participants with a current consent for the study."""
    raise NotImplementedError("Data access is withheld: the queries show the schema of the panel's databases. See README.md.")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch consented users
    print(f"Fetching consented users for transaction {B5_TRANSACTION_ID}...")
    consented_ids = get_consented_user_ids(B5_TRANSACTION_ID)
    print(f"  Consented users: {len(consented_ids)}")

    # Fetch and score survey
    print("Fetching Big5 survey responses...")
    raw_df = get_survey_answers(B5_SURVEY_ID)
    print(f"  Raw responses: {len(raw_df)}")

    big5_df = handle_big5_survey(raw_df)
    big5_df.index = big5_df.index.astype(str)
    big5_df.index.name = "user_id"
    print(f"  After cleaning: {len(big5_df)} users")

    # Filter to consented users
    n_before = len(big5_df)
    big5_df = big5_df[big5_df.index.isin(consented_ids)]
    n_after = len(big5_df)
    pct = 100 * n_after / n_before if n_before else 0
    print(f"  After consent filter: {n_after} / {n_before} users ({pct:.1f}% opted in)")

    big5_df.to_parquet(SURVEY_PATH)
    print(f"\nSaved: {SURVEY_PATH} ({len(big5_df)} users)")

    # Summary
    print("\nScore distributions (domain averages):")
    for col in TARGET_COLS:
        if col in big5_df.columns:
            s = big5_df[col]
            print(f"  {col}: mean={s.mean():.2f}, std={s.std():.2f}, min={s.min():.2f}, max={s.max():.2f}")


if __name__ == "__main__":
    main()

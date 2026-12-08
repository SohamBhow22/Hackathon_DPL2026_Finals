
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/context_composition")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_concentration(
    df: pd.DataFrame,
    role: str,
    exposure_column: str,
) -> pd.DataFrame:
    """
    Calculate context composition and exposure concentration
    for each player, season and context type.
    """

    group_columns = [
        "season",
        "player_id",
        "player_name",
        "player_team",
        "context_type",
    ]

    records = []

    for keys, group in df.groupby(group_columns, dropna=False):

        opportunities = group[exposure_column].sum()

        if opportunities <= 0:
            continue

        shares = (
            group[exposure_column] / opportunities
        ).to_numpy()

        hhi = np.sum(shares ** 2)

        records.append({
            "role": role,
            "season": keys[0],
            "player_id": keys[1],
            "player_name": keys[2],
            "player_team": keys[3],
            "context_type": keys[4],
            "total_opportunities": opportunities,
            "number_of_contexts": group["context_value"].nunique(
                dropna=False
            ),
            "largest_context_share_pct": shares.max() * 100,
            "top_two_context_share_pct": (
                np.sort(shares)[-2:].sum() * 100
                if len(shares) >= 2
                else shares.sum() * 100
            ),
            "hhi_concentration": hhi,
            "effective_number_of_contexts": 1 / hhi,
            "exposure_share_sum_pct": shares.sum() * 100,
        })

    return pd.DataFrame(records)


def main():

    print("=" * 70)
    print("PLAYER CONTEXT COMPOSITION AND CONCENTRATION")
    print("=" * 70)

    con = duckdb.connect(DB_PATH, read_only=True)

    try:
        batter_df = con.execute("""
            SELECT *
            FROM BATTER_CONTEXT_EXPOSURE
        """).fetchdf()

        bowler_df = con.execute("""
            SELECT *
            FROM BOWLER_CONTEXT_EXPOSURE
        """).fetchdf()

    finally:
        con.close()

    print(f"\nBatter context records: {len(batter_df):,}")
    print(f"Bowler context records: {len(bowler_df):,}")

    # Calculate player-level composition metrics
    batter_composition = calculate_concentration(
        batter_df,
        role="Batter",
        exposure_column="balls_faced",
    )

    bowler_composition = calculate_concentration(
        bowler_df,
        role="Bowler",
        exposure_column="legal_balls",
    )

    composition = pd.concat(
        [batter_composition, bowler_composition],
        ignore_index=True,
    )

    # Validate that exposure shares sum to 100%
    invalid_shares = composition[
        ~np.isclose(
            composition["exposure_share_sum_pct"],
            100.0,
            atol=0.02,
        )
    ]

    print("\nEXPOSURE SHARE VALIDATION")
    print(f"Player-context groups: {len(composition):,}")
    print(f"Invalid exposure-share groups: {len(invalid_shares):,}")

    if not invalid_shares.empty:
        print(invalid_shares.to_string(index=False))
        raise ValueError("Exposure shares do not reconcile to 100%.")

    print("PASS: All player-season-context exposure shares reconcile.")

    # Summary across players
    summary = (
        composition
        .groupby(["role", "season", "context_type"])
        .agg(
            players=("player_id", "nunique"),
            median_contexts=("number_of_contexts", "median"),
            median_largest_share_pct=(
                "largest_context_share_pct", "median"
            ),
            median_top_two_share_pct=(
                "top_two_context_share_pct", "median"
            ),
            median_hhi=("hhi_concentration", "median"),
            median_effective_contexts=(
                "effective_number_of_contexts", "median"
            ),
            median_opportunities=("total_opportunities", "median"),
        )
        .reset_index()
    )

    # Export detailed and summary outputs
    composition.to_csv(
        OUTPUT_DIR / "player_context_composition.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "context_composition_summary.csv",
        index=False,
    )

    print("\nCONTEXT COMPOSITION SUMMARY")
    print(summary.round(2).to_string(index=False))

    print("\nEXPORTED FILES")
    print(OUTPUT_DIR / "player_context_composition.csv")
    print(OUTPUT_DIR / "context_composition_summary.csv")

    print("\nPASS: Context composition analysis completed.")


if __name__ == "__main__":
    main()

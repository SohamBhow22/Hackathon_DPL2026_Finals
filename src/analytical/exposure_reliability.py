
from pathlib import Path

import duckdb
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/exposure_reliability")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def summarise_exposure(df, role, exposure_column):

    results = []

    for (season, context_type), group in df.groupby(
        ["season", "context_type"]
    ):

        exposure = group[exposure_column]
        matches = group["matches"]

        results.append({
            "role": role,
            "season": season,
            "context_type": context_type,
            "player_context_records": len(group),

            "median_opportunities": exposure.median(),
            "p25_opportunities": exposure.quantile(0.25),
            "p75_opportunities": exposure.quantile(0.75),
            "p90_opportunities": exposure.quantile(0.90),

            "median_matches": matches.median(),

            "records_below_12": (exposure < 12).sum(),
            "pct_below_12": 100 * (exposure < 12).mean(),

            "records_below_30": (exposure < 30).sum(),
            "pct_below_30": 100 * (exposure < 30).mean(),

            "records_below_60": (exposure < 60).sum(),
            "pct_below_60": 100 * (exposure < 60).mean(),

            "records_below_3_matches": (matches < 3).sum(),
            "pct_below_3_matches": 100 * (matches < 3).mean(),
        })

    return pd.DataFrame(results)


def main():

    print("=" * 75)
    print("PLAYER EXPOSURE RELIABILITY ANALYSIS")
    print("=" * 75)

    con = duckdb.connect(DB_PATH, read_only=True)

    try:
        batter = con.execute("""
            SELECT
                season,
                player_id,
                context_type,
                context_value,
                matches,
                balls_faced
            FROM BATTER_CONTEXT_EXPOSURE
        """).fetchdf()

        bowler = con.execute("""
            SELECT
                season,
                player_id,
                context_type,
                context_value,
                matches,
                legal_balls
            FROM BOWLER_CONTEXT_EXPOSURE
        """).fetchdf()

    finally:
        con.close()

    batter_summary = summarise_exposure(
        batter,
        role="Batter",
        exposure_column="balls_faced",
    )

    bowler_summary = summarise_exposure(
        bowler,
        role="Bowler",
        exposure_column="legal_balls",
    )

    summary = pd.concat(
        [batter_summary, bowler_summary],
        ignore_index=True,
    )

    # Validate that exposure records are positive
    if (batter["balls_faced"] <= 0).any():
        raise ValueError("Non-positive batter exposure detected.")

    if (bowler["legal_balls"] <= 0).any():
        raise ValueError("Non-positive bowler exposure detected.")

    if summary.isna().any().any():
        raise ValueError("Unexpected missing values in exposure summary.")

    summary.to_csv(
        OUTPUT_DIR / "exposure_reliability_summary.csv",
        index=False,
    )

    print("\nEXPOSURE RELIABILITY SUMMARY")

    display_columns = [
        "role",
        "season",
        "context_type",
        "player_context_records",
        "median_opportunities",
        "p25_opportunities",
        "p75_opportunities",
        "median_matches",
        "pct_below_12",
        "pct_below_30",
        "pct_below_60",
        "pct_below_3_matches",
    ]

    print(
        summary[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nEXPORTED FILE")
    print(OUTPUT_DIR / "exposure_reliability_summary.csv")

    print("\nPASS: Exposure reliability analysis completed.")


if __name__ == "__main__":
    main()

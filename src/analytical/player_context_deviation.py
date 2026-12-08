
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/player_context_deviation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_batter_deviation(df):

    group_cols = ["season", "context_type", "context_value"]

    totals = (
        df.groupby(group_cols, dropna=False)
        .agg(
            population_players=("player_id", "nunique"),
            population_runs=("batting_runs", "sum"),
            population_balls=("balls_faced", "sum"),
            population_dismissals=("striker_dismissals", "sum"),
        )
        .reset_index()
    )

    result = df.merge(totals, on=group_cols, how="left")

    result["benchmark_players"] = (
        result["population_players"] - 1
    )

    result["benchmark_balls"] = (
        result["population_balls"] - result["balls_faced"]
    )

    result["benchmark_runs"] = (
        result["population_runs"] - result["batting_runs"]
    )

    result["benchmark_dismissals"] = (
        result["population_dismissals"]
        - result["striker_dismissals"]
    )

    result["player_runs_per_100_balls"] = (
        100 * result["batting_runs"]
        / result["balls_faced"].replace(0, np.nan)
    )

    result["benchmark_runs_per_100_balls"] = (
        100 * result["benchmark_runs"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["runs_per_100_balls_above_benchmark"] = (
        result["player_runs_per_100_balls"]
        - result["benchmark_runs_per_100_balls"]
    )

    result["player_dismissals_per_100_balls"] = (
        100 * result["striker_dismissals"]
        / result["balls_faced"].replace(0, np.nan)
    )

    result["benchmark_dismissals_per_100_balls"] = (
        100 * result["benchmark_dismissals"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["dismissal_rate_difference"] = (
        result["player_dismissals_per_100_balls"]
        - result["benchmark_dismissals_per_100_balls"]
    )

    return result


def calculate_bowler_deviation(df):

    group_cols = ["season", "context_type", "context_value"]

    totals = (
        df.groupby(group_cols, dropna=False)
        .agg(
            population_players=("player_id", "nunique"),
            population_balls=("legal_balls", "sum"),
            population_runs=("runs_conceded", "sum"),
            population_wickets=("credited_wickets", "sum"),
        )
        .reset_index()
    )

    result = df.merge(totals, on=group_cols, how="left")

    result["benchmark_players"] = (
        result["population_players"] - 1
    )

    result["benchmark_balls"] = (
        result["population_balls"] - result["legal_balls"]
    )

    result["benchmark_runs"] = (
        result["population_runs"] - result["runs_conceded"]
    )

    result["benchmark_wickets"] = (
        result["population_wickets"] - result["credited_wickets"]
    )

    result["player_economy_rate"] = (
        6 * result["runs_conceded"]
        / result["legal_balls"].replace(0, np.nan)
    )

    result["benchmark_economy_rate"] = (
        6 * result["benchmark_runs"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["economy_rate_advantage"] = (
        result["benchmark_economy_rate"]
        - result["player_economy_rate"]
    )

    result["player_wickets_per_100_balls"] = (
        100 * result["credited_wickets"]
        / result["legal_balls"].replace(0, np.nan)
    )

    result["benchmark_wickets_per_100_balls"] = (
        100 * result["benchmark_wickets"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["wicket_rate_advantage"] = (
        result["player_wickets_per_100_balls"]
        - result["benchmark_wickets_per_100_balls"]
    )

    return result


def main():

    print("=" * 75)
    print("PLAYER PERFORMANCE AGAINST CONTEXT BENCHMARKS")
    print("=" * 75)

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

    batter_result = calculate_batter_deviation(batter_df)
    bowler_result = calculate_bowler_deviation(bowler_df)

    # Validate that every benchmark excludes the player
    if (
        batter_result["benchmark_players"]
        != batter_result["population_players"] - 1
    ).any():
        raise ValueError("Batter benchmark exclusion failed.")

    if (
        bowler_result["benchmark_players"]
        != bowler_result["population_players"] - 1
    ).any():
        raise ValueError("Bowler benchmark exclusion failed.")

    # A context cannot be compared with an empty remaining population
    invalid_batter = batter_result[
        (batter_result["benchmark_balls"] <= 0)
        | (batter_result["benchmark_players"] < 1)
    ]

    invalid_bowler = bowler_result[
        (bowler_result["benchmark_balls"] <= 0)
        | (bowler_result["benchmark_players"] < 1)
    ]

    if not invalid_batter.empty or not invalid_bowler.empty:
        raise ValueError(
            "Insufficient population exposure for leave-one-out benchmark."
        )

    batter_result.to_csv(
        OUTPUT_DIR / "batter_context_deviation.csv",
        index=False,
    )

    bowler_result.to_csv(
        OUTPUT_DIR / "bowler_context_deviation.csv",
        index=False,
    )

    print("\nBATTER RESULTS")
    print(f"Records: {len(batter_result):,}")
    print(
        "Positive scoring-rate differences:",
        (
            batter_result[
                "runs_per_100_balls_above_benchmark"
            ] > 0
        ).sum(),
    )

    print("\nBOWLER RESULTS")
    print(f"Records: {len(bowler_result):,}")
    print(
        "Positive economy advantages:",
        (bowler_result["economy_rate_advantage"] > 0).sum(),
    )

    print(
        "Positive wicket-rate advantages:",
        (bowler_result["wicket_rate_advantage"] > 0).sum(),
    )

    print("\nEXPORTED FILES")
    print(OUTPUT_DIR / "batter_context_deviation.csv")
    print(OUTPUT_DIR / "bowler_context_deviation.csv")

    print("\nPASS: Leave-one-player-out comparisons completed.")


if __name__ == "__main__":
    main()

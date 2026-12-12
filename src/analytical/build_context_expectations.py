
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path.cwd()
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "context_expectations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_SEASON = 2025
HOLDOUT_SEASON = 2026

BATTER_SOURCE = "BATTER_PLAYER_CONTEXT_METRICS"
BOWLER_SOURCE = "BOWLER_PLAYER_CONTEXT_METRICS"

BATTER_OUTPUT = "BATTER_CONTEXT_EXPECTATIONS"
BOWLER_OUTPUT = "BOWLER_CONTEXT_EXPECTATIONS"


# ============================================================
# METRIC DEFINITIONS
# ============================================================

# Each metric is defined using its underlying numerator
# and denominator.
#
# The benchmark is calculated from pooled numerators and
# denominators, NOT from the average of player percentages.

BATTER_METRICS = {
    "scoring_rate": {
        "numerator": "batting_runs",
        "denominator": "balls_faced",
        "multiplier": 100.0,
        "direction": "higher",
    },
    "boundary_ball_pct": {
        "numerator": "boundary_balls",
        "denominator": "balls_faced",
        "multiplier": 100.0,
        "direction": "higher",
    },
    "non_dot_ball_pct": {
        "numerator": "non_dot_balls",
        "denominator": "balls_faced",
        "multiplier": 100.0,
        "direction": "higher",
    },
    "boundary_run_pct": {
        "numerator": "boundary_runs",
        "denominator": "batting_runs",
        "multiplier": 100.0,
        "direction": "higher",
    },
}


BOWLER_METRICS = {
    "economy_rate": {
        "numerator": "runs_conceded",
        "denominator": "legal_balls",
        "multiplier": 6.0,
        "direction": "lower",
    },
    "dot_ball_pct": {
        "numerator": "dot_balls",
        "denominator": "legal_balls",
        "multiplier": 100.0,
        "direction": "higher",
    },
    "wickets_per_100_balls": {
        "numerator": "credited_wickets",
        "denominator": "legal_balls",
        "multiplier": 100.0,
        "direction": "higher",
    },
}


# ============================================================
# GENERAL VALIDATION
# ============================================================

def validate_source(
    df: pd.DataFrame,
    role: str,
    metrics: dict,
) -> None:

    required_columns = {
        "season",
        "player_id",
        "player_team",
        "context_type",
        "context_value",
        "matches",
        "innings",
    }

    for definition in metrics.values():
        required_columns.add(definition["numerator"])
        required_columns.add(definition["denominator"])

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{role}: Missing required columns: {sorted(missing)}"
        )

    key_columns = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    if df[key_columns].isnull().any().any():
        raise ValueError(
            f"{role}: Null values found in player-context keys."
        )

    if df.duplicated(key_columns).any():
        raise ValueError(
            f"{role}: Duplicate player-context records found."
        )

    if not set(df["season"].unique()).issubset(
        {TRAINING_SEASON, HOLDOUT_SEASON}
    ):
        raise ValueError(
            f"{role}: Unexpected season found."
        )

    if set(df["season"].unique()) != {
        TRAINING_SEASON,
        HOLDOUT_SEASON,
    }:
        raise ValueError(
            f"{role}: Both training and holdout seasons are required."
        )

    numeric_columns = {"matches", "innings"}

    for definition in metrics.values():
        numeric_columns.add(definition["numerator"])
        numeric_columns.add(definition["denominator"])

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if df[column].isnull().any():
            raise ValueError(
                f"{role}: Null values found in {column}."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"{role}: Negative values found in {column}."
            )

    print(f"PASS: {role} source validation completed.")


# ============================================================
# BUILD 2025 POPULATION BENCHMARKS
# ============================================================

def build_training_benchmarks(
    df: pd.DataFrame,
    metrics: dict,
) -> pd.DataFrame:

    training = df[
        df["season"] == TRAINING_SEASON
    ].copy()

    if training.empty:
        raise ValueError("No 2025 training records found.")

    group_columns = [
        "context_type",
        "context_value",
    ]

    aggregations = {
        "benchmark_players": ("player_id", "nunique"),
        "benchmark_player_match_involvements": (
            "matches",
            "sum",
        ),
        "benchmark_player_innings_involvements": (
            "innings",
            "sum",
        ),
    }

    for metric, definition in metrics.items():

        numerator = definition["numerator"]
        denominator = definition["denominator"]

        aggregations[
            f"{metric}_population_numerator"
        ] = (numerator, "sum")

        aggregations[
            f"{metric}_population_denominator"
        ] = (denominator, "sum")

    benchmarks = (
        training
        .groupby(group_columns)
        .agg(**aggregations)
        .reset_index()
    )

    return benchmarks


# ============================================================
# CALCULATE PLAYER-CONTEXT EXPECTATIONS
# ============================================================

def calculate_expectations(
    df: pd.DataFrame,
    benchmarks: pd.DataFrame,
    metrics: dict,
    role: str,
) -> pd.DataFrame:

    result = df.copy()

    result = result.merge(
        benchmarks,
        on=["context_type", "context_value"],
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # Determine benchmark population
    # --------------------------------------------------------

    training_mask = (
        result["season"] == TRAINING_SEASON
    )

    holdout_mask = (
        result["season"] == HOLDOUT_SEASON
    )

    result["benchmark_population_season"] = (
        TRAINING_SEASON
    )

    result["benchmark_method"] = np.where(
        training_mask,
        "2025_leave_one_player_out",
        "frozen_2025_population",
    )

    # --------------------------------------------------------
    # Build benchmark metrics
    # --------------------------------------------------------

    for metric, definition in metrics.items():

        numerator_column = definition["numerator"]
        denominator_column = definition["denominator"]
        multiplier = definition["multiplier"]
        direction = definition["direction"]

        population_numerator = (
            f"{metric}_population_numerator"
        )

        population_denominator = (
            f"{metric}_population_denominator"
        )

        benchmark_numerator = (
            f"benchmark_{metric}_numerator"
        )

        benchmark_denominator = (
            f"benchmark_{metric}_denominator"
        )

        observed_column = f"observed_{metric}"
        benchmark_column = f"benchmark_{metric}"
        advantage_column = f"advantage_{metric}"

        # For 2025, remove the player's own contribution.
        # For 2026, retain the entire 2025 population.

        result[benchmark_numerator] = np.where(
            training_mask,
            (
                result[population_numerator]
                - result[numerator_column]
            ),
            result[population_numerator],
        )

        result[benchmark_denominator] = np.where(
            training_mask,
            (
                result[population_denominator]
                - result[denominator_column]
            ),
            result[population_denominator],
        )

        # ----------------------------------------------------
        # Observed player metric
        # ----------------------------------------------------

        result[observed_column] = np.where(
            result[denominator_column] > 0,
            (
                result[numerator_column]
                / result[denominator_column]
            ) * multiplier,
            np.nan,
        )

        # ----------------------------------------------------
        # Contextual benchmark metric
        # ----------------------------------------------------

        valid_benchmark = (
            result[benchmark_denominator] > 0
        )

        result[benchmark_column] = np.where(
            valid_benchmark,
            (
                result[benchmark_numerator]
                / result[benchmark_denominator]
            ) * multiplier,
            np.nan,
        )

        # ----------------------------------------------------
        # Calculate performance advantage
        # ----------------------------------------------------

        if direction == "higher":

            result[advantage_column] = (
                result[observed_column]
                - result[benchmark_column]
            )

        else:

            result[advantage_column] = (
                result[benchmark_column]
                - result[observed_column]
            )

    # --------------------------------------------------------
    # Benchmark population metadata
    # --------------------------------------------------------

    result["benchmark_player_count"] = np.where(
        training_mask,
        result["benchmark_players"] - 1,
        result["benchmark_players"],
    )

    result["benchmark_player_match_involvements"] = (
        np.where(
            training_mask,
            (
                result["benchmark_player_match_involvements"]
                - result["matches"]
            ),
            result["benchmark_player_match_involvements"],
        )
    )

    result["benchmark_player_innings_involvements"] = (
        np.where(
            training_mask,
            (
                result["benchmark_player_innings_involvements"]
                - result["innings"]
            ),
            result["benchmark_player_innings_involvements"],
        )
    )

    # --------------------------------------------------------
    # Benchmark status
    # --------------------------------------------------------

    has_benchmark = (
        result["benchmark_player_count"] > 0
    )

    result["benchmark_status"] = np.where(
        has_benchmark,
        "AVAILABLE",
        "NO_REFERENCE_POPULATION",
    )

    # --------------------------------------------------------
    # Remove internal aggregate columns
    # --------------------------------------------------------

    internal_columns = [
        column
        for column in result.columns
        if column.endswith("_population_numerator")
        or column.endswith("_population_denominator")
        or column == "benchmark_players"
    ]

    result.drop(
        columns=internal_columns,
        inplace=True,
    )

    return result


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_output(
    source: pd.DataFrame,
    output: pd.DataFrame,
    metrics: dict,
    role: str,
) -> None:

    key_columns = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    if len(source) != len(output):
        raise ValueError(
            f"{role}: Output row count differs from source."
        )

    if output.duplicated(key_columns).any():
        raise ValueError(
            f"{role}: Duplicate output keys found."
        )

    if output[key_columns].isnull().any().any():
        raise ValueError(
            f"{role}: Null output keys found."
        )

    if output["benchmark_population_season"].nunique() != 1:
        raise ValueError(
            f"{role}: Benchmark season is not consistent."
        )

    if (
        output["benchmark_population_season"]
        != TRAINING_SEASON
    ).any():
        raise ValueError(
            f"{role}: Benchmark contamination detected."
        )

    # --------------------------------------------------------
    # Verify that 2025 comparisons exclude the player
    # and 2026 comparisons use the frozen population.
    # --------------------------------------------------------

    training = output[
        output["season"] == TRAINING_SEASON
    ]

    holdout = output[
        output["season"] == HOLDOUT_SEASON
    ]

    if not (
        training["benchmark_method"]
        == "2025_leave_one_player_out"
    ).all():
        raise ValueError(
            f"{role}: Incorrect 2025 benchmark method."
        )

    if not (
        holdout["benchmark_method"]
        == "frozen_2025_population"
    ).all():
        raise ValueError(
            f"{role}: Incorrect 2026 benchmark method."
        )

    # --------------------------------------------------------
    # Verify all benchmark calculations
    # --------------------------------------------------------

    for metric, definition in metrics.items():

        numerator = definition["numerator"]
        denominator = definition["denominator"]
        multiplier = definition["multiplier"]
        direction = definition["direction"]

        observed = output[f"observed_{metric}"]
        benchmark = output[f"benchmark_{metric}"]
        advantage = output[f"advantage_{metric}"]

        benchmark_num = output[
            f"benchmark_{metric}_numerator"
        ]

        benchmark_den = output[
            f"benchmark_{metric}_denominator"
        ]

        expected_observed = (
            output[numerator]
            / output[denominator]
        ) * multiplier

        valid_observed = output[denominator] > 0

        if not np.allclose(
            observed[valid_observed],
            expected_observed[valid_observed],
            equal_nan=True,
        ):
            raise ValueError(
                f"{role}: Observed {metric} calculation failed."
            )

        valid_benchmark = benchmark_den > 0

        expected_benchmark = (
            benchmark_num[valid_benchmark]
            / benchmark_den[valid_benchmark]
        ) * multiplier

        if not np.allclose(
            benchmark[valid_benchmark],
            expected_benchmark,
            equal_nan=True,
        ):
            raise ValueError(
                f"{role}: Benchmark {metric} calculation failed."
            )

        if direction == "higher":
            expected_advantage = observed - benchmark
        else:
            expected_advantage = benchmark - observed

        valid_advantage = (
            observed.notna()
            & benchmark.notna()
        )

        if not np.allclose(
            advantage[valid_advantage],
            expected_advantage[valid_advantage],
            equal_nan=True,
        ):
            raise ValueError(
                f"{role}: {metric} advantage calculation failed."
            )

    # --------------------------------------------------------
    # Ensure 2025 leave-one-out population is non-negative
    # --------------------------------------------------------

    for metric in metrics:

        numerator = output[
            f"benchmark_{metric}_numerator"
        ]

        denominator = output[
            f"benchmark_{metric}_denominator"
        ]

        if (numerator < -1e-9).any():
            raise ValueError(
                f"{role}: Negative benchmark numerator."
            )

        if (denominator < -1e-9).any():
            raise ValueError(
                f"{role}: Negative benchmark denominator."
            )

    print(f"PASS: {role} output validation completed.")


# ============================================================
# SUMMARY REPORT
# ============================================================

def print_summary(
    output: pd.DataFrame,
    metrics: dict,
    role: str,
) -> None:

    print("\n" + "=" * 75)
    print(f"{role.upper()} CONTEXT EXPECTATIONS")
    print("=" * 75)

    summary = (
        output
        .groupby(
            ["season", "context_type", "context_value"],
            dropna=False,
        )
        .agg(
            players=("player_id", "nunique"),
            benchmark_players=(
                "benchmark_player_count",
                "median",
            ),
            median_matches=("matches", "median"),
            available_benchmarks=(
                "benchmark_status",
                lambda x: (x == "AVAILABLE").sum(),
            ),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    print("\nMEDIAN PLAYER ADVANTAGES")
    print("-" * 75)

    advantage_columns = [
        f"advantage_{metric}"
        for metric in metrics
    ]

    advantage_summary = (
        output
        .groupby("season")[advantage_columns]
        .median()
        .round(3)
    )

    print(advantage_summary.to_string())


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_output(
    connection: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    table_name: str,
    file_name: str,
) -> None:

    connection.register("output_dataframe", df)

    connection.execute(
        f"""
        CREATE OR REPLACE TABLE {table_name} AS
        SELECT *
        FROM output_dataframe
        """
    )

    connection.unregister("output_dataframe")

    output_path = OUTPUT_DIR / file_name

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"Table created: {table_name}")
    print(f"CSV exported: {output_path}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 75)
    print("FROZEN CONTEXTUAL EXPECTATIONS PIPELINE")
    print("=" * 75)

    connection = duckdb.connect(
        str(DB_PATH)
    )

    try:

        # ----------------------------------------------------
        # LOAD SOURCES
        # ----------------------------------------------------

        print("\nLOADING SOURCE TABLES")
        print("-" * 75)

        batter_source = connection.execute(
            f"SELECT * FROM {BATTER_SOURCE}"
        ).df()

        bowler_source = connection.execute(
            f"SELECT * FROM {BOWLER_SOURCE}"
        ).df()

        print(f"Batter records: {len(batter_source):,}")
        print(f"Bowler records: {len(bowler_source):,}")

        # ----------------------------------------------------
        # VALIDATE SOURCES
        # ----------------------------------------------------

        print("\nVALIDATING SOURCE DATA")
        print("-" * 75)

        validate_source(
            batter_source,
            "BATTER",
            BATTER_METRICS,
        )

        validate_source(
            bowler_source,
            "BOWLER",
            BOWLER_METRICS,
        )

        # ----------------------------------------------------
        # BUILD TRAINING BENCHMARKS
        # ----------------------------------------------------

        print("\nBUILDING FROZEN 2025 BENCHMARK POPULATIONS")
        print("-" * 75)

        batter_benchmarks = build_training_benchmarks(
            batter_source,
            BATTER_METRICS,
        )

        bowler_benchmarks = build_training_benchmarks(
            bowler_source,
            BOWLER_METRICS,
        )

        print(
            "Batter benchmark contexts:",
            len(batter_benchmarks),
        )

        print(
            "Bowler benchmark contexts:",
            len(bowler_benchmarks),
        )

        # ----------------------------------------------------
        # CALCULATE EXPECTATIONS
        # ----------------------------------------------------

        print("\nCALCULATING BATTER EXPECTATIONS")
        print("-" * 75)

        batter_output = calculate_expectations(
            batter_source,
            batter_benchmarks,
            BATTER_METRICS,
            "BATTER",
        )

        print(
            "Batter expectation records:",
            len(batter_output),
        )

        print("\nCALCULATING BOWLER EXPECTATIONS")
        print("-" * 75)

        bowler_output = calculate_expectations(
            bowler_source,
            bowler_benchmarks,
            BOWLER_METRICS,
            "BOWLER",
        )

        print(
            "Bowler expectation records:",
            len(bowler_output),
        )

        # ----------------------------------------------------
        # VALIDATE OUTPUTS
        # ----------------------------------------------------

        print("\nVALIDATING EXPECTATIONS")
        print("=" * 75)

        validate_output(
            batter_source,
            batter_output,
            BATTER_METRICS,
            "BATTER",
        )

        validate_output(
            bowler_source,
            bowler_output,
            BOWLER_METRICS,
            "BOWLER",
        )

        # ----------------------------------------------------
        # REPORT SUMMARIES
        # ----------------------------------------------------

        print_summary(
            batter_output,
            BATTER_METRICS,
            "BATTER",
        )

        print_summary(
            bowler_output,
            BOWLER_METRICS,
            "BOWLER",
        )

        # ----------------------------------------------------
        # SAVE OUTPUTS
        # ----------------------------------------------------

        print("\nSAVING OUTPUTS")
        print("=" * 75)

        save_output(
            connection,
            batter_output,
            "BATTER_CONTEXT_EXPECTATIONS",
            "batter_context_expectations.csv",
        )

        save_output(
            connection,
            bowler_output,
            "BOWLER_CONTEXT_EXPECTATIONS",
            "bowler_context_expectations.csv",
        )

        print("\n" + "=" * 75)
        print("PASS: FROZEN CONTEXTUAL EXPECTATIONS COMPLETED.")
        print("=" * 75)

    finally:
        connection.close()


if __name__ == "__main__":
    main()

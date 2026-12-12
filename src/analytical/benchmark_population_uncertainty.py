
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

BOOTSTRAP_REPS = 5000
RANDOM_SEED = 42
MIN_PLAYERS_FOR_RELIABLE_INTERVAL = 10

OUTPUT_TABLE = "BENCHMARK_POPULATION_UNCERTAINTY"

METRIC_CONFIGS = [
    {
        "discipline": "Batter",
        "source_table": "BATTER_PLAYER_CONTEXT_METRICS",
        "expectation_table": "BATTER_CONTEXT_EXPECTATIONS",
        "metrics": [
            {
                "metric_name": "Scoring Rate",
                "numerator": "batting_runs",
                "denominator": "balls_faced",
                "scale": 100.0,
                "benchmark_column": "benchmark_scoring_rate",
            },
            {
                "metric_name": "Boundary Ball Percentage",
                "numerator": "boundary_balls",
                "denominator": "balls_faced",
                "scale": 100.0,
                "benchmark_column": "benchmark_boundary_ball_pct",
            },
            {
                "metric_name": "Non-Dot Ball Percentage",
                "numerator": "non_dot_balls",
                "denominator": "balls_faced",
                "scale": 100.0,
                "benchmark_column": "benchmark_non_dot_ball_pct",
            },
            {
                "metric_name": "Boundary Run Percentage",
                "numerator": "boundary_runs",
                "denominator": "batting_runs",
                "scale": 100.0,
                "benchmark_column": "benchmark_boundary_run_pct",
            },
        ],
    },
    {
        "discipline": "Bowler",
        "source_table": "BOWLER_PLAYER_CONTEXT_METRICS",
        "expectation_table": "BOWLER_CONTEXT_EXPECTATIONS",
        "metrics": [
            {
                "metric_name": "Economy Rate",
                "numerator": "runs_conceded",
                "denominator": "legal_balls",
                "scale": 6.0,
                "benchmark_column": "benchmark_economy_rate",
            },
            {
                "metric_name": "Dot Ball Percentage",
                "numerator": "dot_balls",
                "denominator": "legal_balls",
                "scale": 100.0,
                "benchmark_column": "benchmark_dot_ball_pct",
            },
            {
                "metric_name": "Wickets Per 100 Balls",
                "numerator": "credited_wickets",
                "denominator": "legal_balls",
                "scale": 100.0,
                "benchmark_column": "benchmark_wickets_per_100_balls",
            },
        ],
    },
]


def table_exists(con, table_name):
    return con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = 'main'
          AND table_name = ?
        """,
        [table_name],
    ).fetchone()[0] > 0


def validate_columns(con, table_name, required_columns):
    if not table_exists(con, table_name):
        raise RuntimeError(f"Required table not found: {table_name}")

    schema = con.execute(
        f'DESCRIBE SELECT * FROM "{table_name}"'
    ).fetchdf()

    available = set(schema["column_name"])
    missing = set(required_columns) - available

    if missing:
        raise RuntimeError(
            f"{table_name} is missing columns: {sorted(missing)}"
        )


def load_2025_player_context_data(con, config):
    table = config["source_table"]

    required = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    for metric in config["metrics"]:
        required.extend(
            [metric["numerator"], metric["denominator"]]
        )

    validate_columns(con, table, required)

    columns = ", ".join(f'"{column}"' for column in required)

    df = con.execute(
        f"""
        SELECT {columns}
        FROM "{table}"
        WHERE season = 2025
        """
    ).fetchdf()

    if df.empty:
        raise RuntimeError(
            f"No 2025 records found in {table}"
        )

    if df["player_id"].isna().any():
        raise RuntimeError(
            f"Null player IDs found in {table}"
        )

    if df[["context_type", "context_value"]].isna().any().any():
        raise RuntimeError(
            f"Null context keys found in {table}"
        )

    return df


def load_frozen_benchmarks(con, config):
    table = config["expectation_table"]

    required = [
        "season",
        "context_type",
        "context_value",
        "benchmark_population_season",
        "benchmark_method",
    ] + [
        metric["benchmark_column"]
        for metric in config["metrics"]
    ]

    validate_columns(con, table, required)

    columns = ", ".join(f'"{column}"' for column in required)

    df = con.execute(
        f"""
        SELECT {columns}
        FROM "{table}"
        WHERE season = 2026
          AND benchmark_population_season = 2025
        """
    ).fetchdf()

    return df


def bootstrap_context(
    player_data,
    numerator_column,
    denominator_column,
    scale,
    rng,
):
    player_data = player_data.copy()

    player_data[numerator_column] = pd.to_numeric(
        player_data[numerator_column],
        errors="coerce",
    )

    player_data[denominator_column] = pd.to_numeric(
        player_data[denominator_column],
        errors="coerce",
    )

    player_data = player_data.dropna(
        subset=[numerator_column, denominator_column]
    )

    player_data = player_data[
        player_data[denominator_column] > 0
    ]

    if player_data.empty:
        return None

    # Ensure each player contributes one pooled numerator
    # and denominator to the resampling population.
    player_data = (
        player_data.groupby("player_id", as_index=False)
        .agg(
            numerator=(numerator_column, "sum"),
            denominator=(denominator_column, "sum"),
        )
    )

    player_data = player_data[
        player_data["denominator"] > 0
    ]

    n_players = len(player_data)

    if n_players == 0:
        return None

    numerators = player_data["numerator"].to_numpy(dtype=float)
    denominators = player_data["denominator"].to_numpy(dtype=float)

    original_benchmark = (
        numerators.sum() / denominators.sum()
    ) * scale

    bootstrap_values = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    for iteration in range(BOOTSTRAP_REPS):
        sampled_indices = rng.integers(
            0,
            n_players,
            size=n_players,
        )

        sampled_numerator = numerators[sampled_indices].sum()
        sampled_denominator = denominators[sampled_indices].sum()

        bootstrap_values[iteration] = (
            sampled_numerator / sampled_denominator
        ) * scale

    return {
        "contributing_players": n_players,
        "contributing_numerator": float(numerators.sum()),
        "contributing_denominator": float(denominators.sum()),
        "reconstructed_benchmark": float(original_benchmark),
        "bootstrap_mean": float(np.mean(bootstrap_values)),
        "bootstrap_std": float(np.std(bootstrap_values, ddof=1)),
        "ci_lower": float(np.quantile(bootstrap_values, 0.025)),
        "ci_upper": float(np.quantile(bootstrap_values, 0.975)),
        "bootstrap_repetitions": BOOTSTRAP_REPS,
        "reliable_population_size": (
            n_players >= MIN_PLAYERS_FOR_RELIABLE_INTERVAL
        ),
    }


def get_frozen_benchmark(
    frozen_data,
    metric_column,
    context_type,
    context_value,
):
    matched = frozen_data[
        (frozen_data["context_type"] == context_type)
        & (frozen_data["context_value"] == context_value)
    ]

    values = (
        matched[metric_column]
        .dropna()
        .astype(float)
        .unique()
    )

    if len(values) == 0:
        return None, 0, None

    return (
        float(np.median(values)),
        len(values),
        float(np.max(values) - np.min(values)),
    )


def build_metric_results(con, config, rng):
    player_data = load_2025_player_context_data(
        con,
        config,
    )

    frozen_data = load_frozen_benchmarks(
        con,
        config,
    )

    records = []

    for metric in config["metrics"]:
        numerator = metric["numerator"]
        denominator = metric["denominator"]
        scale = metric["scale"]
        benchmark_column = metric["benchmark_column"]

        valid = player_data.dropna(
            subset=[numerator, denominator]
        )

        valid = valid[valid[denominator] > 0]

        for (context_type, context_value), group in valid.groupby(
            ["context_type", "context_value"],
            dropna=False,
        ):
            result = bootstrap_context(
                group,
                numerator,
                denominator,
                scale,
                rng,
            )

            if result is None:
                continue

            frozen_value, frozen_value_count, frozen_range = (
                get_frozen_benchmark(
                    frozen_data,
                    benchmark_column,
                    context_type,
                    context_value,
                )
            )

            reconstructed = result["reconstructed_benchmark"]

            difference = (
                reconstructed - frozen_value
                if frozen_value is not None
                else None
            )

            interval_width = (
                result["ci_upper"] - result["ci_lower"]
            )

            relative_width = (
                interval_width / abs(reconstructed) * 100
                if reconstructed != 0
                else None
            )

            records.append(
                {
                    "discipline": config["discipline"],
                    "metric_name": metric["metric_name"],
                    "context_type": context_type,
                    "context_value": context_value,
                    **result,
                    "frozen_2026_benchmark": frozen_value,
                    "frozen_benchmark_distinct_values": (
                        frozen_value_count
                    ),
                    "frozen_benchmark_range": frozen_range,
                    "reconstructed_minus_frozen": difference,
                    "interval_width": interval_width,
                    "relative_interval_width_pct": relative_width,
                    "frozen_benchmark_inside_interval": (
                        frozen_value is not None
                        and result["ci_lower"] <= frozen_value
                        <= result["ci_upper"]
                    ),
                    "population_status": (
                        "SMALL PLAYER POPULATION"
                        if not result["reliable_population_size"]
                        else "SUFFICIENT PLAYER COUNT"
                    ),
                }
            )

    return records


def validate_output(df):
    if df.empty:
        raise RuntimeError("No benchmark uncertainty records produced.")

    if df.duplicated(
        subset=[
            "discipline",
            "metric_name",
            "context_type",
            "context_value",
        ]
    ).any():
        raise RuntimeError("Duplicate benchmark context records found.")

    numeric_columns = [
        "reconstructed_benchmark",
        "bootstrap_mean",
        "bootstrap_std",
        "ci_lower",
        "ci_upper",
        "interval_width",
    ]

    if df[numeric_columns].isna().any().any():
        raise RuntimeError(
            "Unexpected null values in bootstrap results."
        )

    if (df["ci_lower"] > df["ci_upper"]).any():
        raise RuntimeError("Invalid confidence interval boundaries.")

    if (df["contributing_players"] <= 0).any():
        raise RuntimeError("Invalid contributing player count.")

    if (df["contributing_denominator"] <= 0).any():
        raise RuntimeError("Invalid benchmark denominator.")


def main():
    print("=" * 90)
    print("BENCHMARK POPULATION UNCERTAINTY ANALYSIS")
    print("=" * 90)

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH))
    rng = np.random.default_rng(RANDOM_SEED)

    try:
        records = []

        for config in METRIC_CONFIGS:
            print(
                f"\nProcessing {config['discipline']} benchmarks..."
            )

            metric_records = build_metric_results(
                con,
                config,
                rng,
            )

            records.extend(metric_records)

            print(
                f"  Context-metric combinations: "
                f"{len(metric_records)}"
            )

        results = pd.DataFrame(records)

        validate_output(results)

        con.execute(f"DROP TABLE IF EXISTS {OUTPUT_TABLE}")
        con.register("benchmark_results_import", results)

        con.execute(
            f"""
            CREATE TABLE {OUTPUT_TABLE} AS
            SELECT *
            FROM benchmark_results_import
            """
        )

        con.unregister("benchmark_results_import")

        print("\n" + "=" * 115)
        print("BENCHMARK POPULATION UNCERTAINTY RESULTS")
        print("=" * 115)

        display_columns = [
            "discipline",
            "metric_name",
            "context_type",
            "context_value",
            "contributing_players",
            "reconstructed_benchmark",
            "bootstrap_std",
            "ci_lower",
            "ci_upper",
            "frozen_2026_benchmark",
            "reconstructed_minus_frozen",
            "frozen_benchmark_inside_interval",
            "population_status",
        ]

        print(
            results[display_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\n" + "=" * 90)
        print("VALIDATION SUMMARY")
        print("=" * 90)

        print(f"Output records: {len(results)}")
        print(
            "Small populations: "
            f"{int((~results['reliable_population_size']).sum())}"
        )
        print(
            "Frozen benchmarks inside intervals: "
            f"{int(results['frozen_benchmark_inside_interval'].sum())}"
        )
        print(
            "Frozen benchmarks available: "
            f"{int(results['frozen_2026_benchmark'].notna().sum())}"
        )

        print(f"Bootstrap repetitions: {BOOTSTRAP_REPS}")
        print(f"Random seed: {RANDOM_SEED}")
        print("Validation checks: PASSED")

        print(f"\nOutput table: {OUTPUT_TABLE}")
        print("\nBENCHMARK POPULATION UNCERTAINTY ANALYSIS COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()

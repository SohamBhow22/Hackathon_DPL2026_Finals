
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

BOOTSTRAP_REPS = 5000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

METHODS = {
    "Conventional": "conventional",
    "Context Benchmark": "context_benchmark",
    "Adjusted": "adjusted",
}

METRICS = [
    {
        "discipline": "Batter",
        "metric_name": "Scoring Rate",
        "source_table": "BATTER_TEMPORAL_PREDICTIONS",
        "player_col": "player_id",
        "actual_col": "actual_2026",
        "exposure_col": "test_exposure",
        "prediction_cols": {
            "Conventional": "conventional_prediction",
            "Context Benchmark": "context_benchmark_prediction",
            "Adjusted": "adjusted_prediction",
        },
    },
    {
        "discipline": "Bowler",
        "metric_name": "Economy Rate",
        "source_table": "BOWLER_TEMPORAL_PREDICTIONS",
        "player_col": "player_id",
        "actual_col": "actual_2026_economy",
        "exposure_col": "test_exposure",
        "prediction_cols": {
            "Conventional": "conventional_economy",
            "Context Benchmark": "context_benchmark_economy",
            "Adjusted": "adjusted_economy",
        },
    },
    {
        "discipline": "Bowler",
        "metric_name": "Wicket Rate",
        "source_table": "BOWLER_TEMPORAL_PREDICTIONS",
        "player_col": "player_id",
        "actual_col": "actual_2026_wickets",
        "exposure_col": "test_exposure",
        "prediction_cols": {
            "Conventional": "conventional_wickets",
            "Context Benchmark": "context_benchmark_wickets",
            "Adjusted": "adjusted_wickets",
        },
    },
]


def table_exists(con, table_name):
    result = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """,
        [table_name],
    ).fetchone()[0]

    return result > 0


def load_metric_data(con, config):
    table = config["source_table"]

    if not table_exists(con, table):
        raise RuntimeError(f"Required table not found: {table}")

    columns = [
        config["player_col"],
        "context_value",
        config["actual_col"],
        config["exposure_col"],
        *config["prediction_cols"].values(),
    ]

    schema = con.execute(
        f"DESCRIBE SELECT * FROM {table}"
    ).fetchdf()

    available_columns = set(schema["column_name"])
    missing_columns = set(columns) - available_columns

    if missing_columns:
        raise RuntimeError(
            f"{table} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    selected_columns = ", ".join(
        f'"{column}"' for column in columns
    )

    df = con.execute(
        f"""
        SELECT {selected_columns}
        FROM {table}
        """
    ).fetchdf()

    df = df.rename(
        columns={
            config["player_col"]: "player_id",
            config["actual_col"]: "actual",
            config["exposure_col"]: "exposure",
            **{
                source: f"prediction_{method.lower().replace(' ', '_')}"
                for method, source in config["prediction_cols"].items()
            },
        }
    )

    prediction_columns = [
        f"prediction_{method.lower().replace(' ', '_')}"
        for method in METHODS
    ]

    required = [
        "player_id",
        "context_value",
        "actual",
        "exposure",
        *prediction_columns,
    ]

    df = df.dropna(subset=required)
    df = df[df["exposure"] > 0].copy()

    if df.empty:
        raise RuntimeError(
            f"No valid observations for "
            f"{config['discipline']} - {config['metric_name']}"
        )

    if df["player_id"].nunique() < 2:
        raise RuntimeError(
            "At least two players are required for player-level validation."
        )

    return df


def calculate_player_errors(df):
    prediction_columns = {
        method: f"prediction_{method.lower().replace(' ', '_')}"
        for method in METHODS
    }

    records = []

    for player_id, player_df in df.groupby("player_id"):
        record = {
            "player_id": int(player_id),
            "observation_count": len(player_df),
            "mean_exposure": float(player_df["exposure"].mean()),
        }

        actual = player_df["actual"].to_numpy(dtype=float)

        for method, column in prediction_columns.items():
            prediction = player_df[column].to_numpy(dtype=float)
            errors = prediction - actual

            record[f"{method.lower().replace(' ', '_')}_mae"] = (
                float(np.mean(np.abs(errors)))
            )
            record[f"{method.lower().replace(' ', '_')}_mse"] = (
                float(np.mean(errors ** 2))
            )
            record[f"{method.lower().replace(' ', '_')}_bias"] = (
                float(np.mean(errors))
            )

        records.append(record)

    return pd.DataFrame(records)


def calculate_summary(player_errors, config, observation_count):
    records = []

    for method in METHODS:
        prefix = method.lower().replace(" ", "_")

        player_mae = player_errors[f"{prefix}_mae"]
        player_mse = player_errors[f"{prefix}_mse"]
        player_bias = player_errors[f"{prefix}_bias"]

        records.append(
            {
                "discipline": config["discipline"],
                "metric_name": config["metric_name"],
                "method": method,
                "unique_players": len(player_errors),
                "observation_count": observation_count,
                "mean_player_mae": float(player_mae.mean()),
                "player_balanced_rmse": float(
                    np.sqrt(player_mse.mean())
                ),
                "mean_player_bias": float(player_bias.mean()),
                "median_player_mae": float(player_mae.median()),
            }
        )

    return records


def bootstrap_comparisons(player_errors, config, rng):
    comparisons = [
        ("Adjusted", "Conventional"),
        ("Adjusted", "Context Benchmark"),
    ]

    n_players = len(player_errors)
    alpha = 1 - CONFIDENCE_LEVEL

    records = []

    for metric_type in ["mae", "rmse"]:
        for candidate, comparator in comparisons:
            candidate_prefix = candidate.lower().replace(" ", "_")
            comparator_prefix = comparator.lower().replace(" ", "_")

            if metric_type == "mae":
                candidate_values = player_errors[
                    f"{candidate_prefix}_mae"
                ].to_numpy(dtype=float)

                comparator_values = player_errors[
                    f"{comparator_prefix}_mae"
                ].to_numpy(dtype=float)

                point_difference = float(
                    np.mean(candidate_values - comparator_values)
                )

            else:
                candidate_values = player_errors[
                    f"{candidate_prefix}_mse"
                ].to_numpy(dtype=float)

                comparator_values = player_errors[
                    f"{comparator_prefix}_mse"
                ].to_numpy(dtype=float)

                point_difference = float(
                    np.sqrt(candidate_values.mean())
                    - np.sqrt(comparator_values.mean())
                )

            bootstrap_differences = np.empty(
                BOOTSTRAP_REPS,
                dtype=float,
            )

            for iteration in range(BOOTSTRAP_REPS):
                sampled_indices = rng.integers(
                    0,
                    n_players,
                    size=n_players,
                )

                sampled_candidate = candidate_values[sampled_indices]
                sampled_comparator = comparator_values[sampled_indices]

                if metric_type == "mae":
                    difference = np.mean(
                        sampled_candidate - sampled_comparator
                    )
                else:
                    difference = (
                        np.sqrt(sampled_candidate.mean())
                        - np.sqrt(sampled_comparator.mean())
                    )

                bootstrap_differences[iteration] = difference

            lower = float(
                np.quantile(bootstrap_differences, alpha / 2)
            )
            upper = float(
                np.quantile(bootstrap_differences, 1 - alpha / 2)
            )

            records.append(
                {
                    "discipline": config["discipline"],
                    "metric_name": config["metric_name"],
                    "error_metric": metric_type.upper(),
                    "candidate_method": candidate,
                    "comparator_method": comparator,
                    "unique_players": n_players,
                    "bootstrap_repetitions": BOOTSTRAP_REPS,
                    "observed_difference": point_difference,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "probability_difference_below_zero": float(
                        np.mean(bootstrap_differences < 0)
                    ),
                    "interpretation": (
                        "Adjusted has lower error"
                        if upper < 0
                        else (
                            "Comparator has lower error"
                            if lower > 0
                            else "Difference is uncertain"
                        )
                    ),
                }
            )

    return records


def validate_results(summary_df, bootstrap_df):
    if summary_df.empty or bootstrap_df.empty:
        raise RuntimeError("Validation outputs cannot be empty.")

    if summary_df.isna().any().any():
        raise RuntimeError("Null values found in validation summary.")

    if bootstrap_df.isna().any().any():
        raise RuntimeError("Null values found in bootstrap output.")

    if not (
        bootstrap_df["ci_lower"] <= bootstrap_df["ci_upper"]
    ).all():
        raise RuntimeError("Invalid bootstrap confidence interval.")

    if (summary_df["unique_players"] < 2).any():
        raise RuntimeError("Insufficient players in a validation group.")

    expected_summary_rows = len(METRICS) * len(METHODS)
    expected_bootstrap_rows = len(METRICS) * 4

    if len(summary_df) != expected_summary_rows:
        raise RuntimeError("Unexpected number of summary records.")

    if len(bootstrap_df) != expected_bootstrap_rows:
        raise RuntimeError("Unexpected number of bootstrap records.")


def main():
    print("=" * 75)
    print("PLAYER-BALANCED TEMPORAL VALIDATION")
    print("=" * 75)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))
    rng = np.random.default_rng(RANDOM_SEED)

    summary_records = []
    bootstrap_records = []

    try:
        for config in METRICS:
            print(
                f"\nProcessing: {config['discipline']} - "
                f"{config['metric_name']}"
            )

            df = load_metric_data(con, config)
            player_errors = calculate_player_errors(df)

            summary_records.extend(
                calculate_summary(
                    player_errors,
                    config,
                    len(df),
                )
            )

            bootstrap_records.extend(
                bootstrap_comparisons(
                    player_errors,
                    config,
                    rng,
                )
            )

            print(f"  Observations: {len(df)}")
            print(f"  Unique players: {len(player_errors)}")

        summary_df = pd.DataFrame(summary_records)
        bootstrap_df = pd.DataFrame(bootstrap_records)

        validate_results(summary_df, bootstrap_df)

        con.execute("DROP TABLE IF EXISTS PLAYER_BALANCED_VALIDATION")
        con.register("summary_import", summary_df)
        con.execute(
            """
            CREATE TABLE PLAYER_BALANCED_VALIDATION AS
            SELECT * FROM summary_import
            """
        )
        con.unregister("summary_import")

        con.execute("DROP TABLE IF EXISTS PLAYER_BALANCED_BOOTSTRAP")
        con.register("bootstrap_import", bootstrap_df)
        con.execute(
            """
            CREATE TABLE PLAYER_BALANCED_BOOTSTRAP AS
            SELECT * FROM bootstrap_import
            """
        )
        con.unregister("bootstrap_import")

        print("\n" + "=" * 100)
        print("PLAYER-BALANCED MODEL PERFORMANCE")
        print("=" * 100)

        print(
            summary_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\n" + "=" * 110)
        print("PAIRED PLAYER-LEVEL BOOTSTRAP RESULTS")
        print("=" * 110)

        print(
            bootstrap_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\nVALIDATION CHECKS")
        print("-" * 75)
        print(f"Summary records: {len(summary_df)}")
        print(f"Bootstrap records: {len(bootstrap_df)}")
        print(f"Bootstrap repetitions: {BOOTSTRAP_REPS}")
        print(f"Random seed: {RANDOM_SEED}")
        print("All validation checks passed.")

        print("\nOutput tables:")
        print("  PLAYER_BALANCED_VALIDATION")
        print("  PLAYER_BALANCED_BOOTSTRAP")

        print("\nPLAYER-BALANCED VALIDATION COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()

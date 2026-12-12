
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

ORIGINAL_TABLE = "PLAYER_BENCHMARK_ROBUSTNESS"
LOO_TABLE = "PLAYER_BENCHMARK_ROBUSTNESS_LOO"

OUTPUT_TABLE = "PLAYER_BENCHMARK_ROBUSTNESS_COMPARISON"
TRANSITIONS_TABLE = "PLAYER_BENCHMARK_CLASSIFICATION_TRANSITIONS"

KEY_COLUMNS = [
    "discipline",
    "metric_name",
    "player_id",
    "context_type",
    "context_value",
    "season",
]

COMPARISON_COLUMNS = [
    "observed_performance",
    "benchmark_value",
    "benchmark_player_count",
    "bootstrap_std",
    "benchmark_ci_lower",
    "benchmark_ci_upper",
    "median_advantage",
    "advantage_ci_lower",
    "advantage_ci_upper",
    "probability_better_than_benchmark",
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


def validate_table(con, table_name):
    if not table_exists(con, table_name):
        raise RuntimeError(f"Required table not found: {table_name}")

    schema = con.execute(
        f'DESCRIBE SELECT * FROM "{table_name}"'
    ).fetchdf()

    available = set(schema["column_name"])

    required = set(KEY_COLUMNS + COMPARISON_COLUMNS)

    missing = required - available

    if missing:
        raise RuntimeError(
            f"{table_name} is missing columns: {sorted(missing)}"
        )


def load_results(con, table_name, suffix):
    df = con.execute(
        f'SELECT * FROM "{table_name}"'
    ).fetchdf()

    rename = {
        column: f"{column}_{suffix}"
        for column in COMPARISON_COLUMNS
    }

    rename["robustness_classification"] = (
        f"robustness_classification_{suffix}"
    )

    return df.rename(columns=rename)


def build_comparison(original, loo):
    original = load_results(
        con,
        ORIGINAL_TABLE,
        "original",
    )

    loo = load_results(
        con,
        LOO_TABLE,
        "loo",
    )

    comparison = original.merge(
        loo,
        on=KEY_COLUMNS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    unmatched = comparison[comparison["_merge"] != "both"]

    if not unmatched.empty:
        raise RuntimeError(
            f"{len(unmatched)} records could not be matched "
            "between original and LOO results."
        )

    comparison = comparison.drop(columns="_merge")

    for column in COMPARISON_COLUMNS:
        original_column = f"{column}_original"
        loo_column = f"{column}_loo"

        comparison[f"change_{column}"] = (
            comparison[loo_column] - comparison[original_column]
        )

    comparison["classification_changed"] = (
        comparison["robustness_classification_original"]
        != comparison["robustness_classification_loo"]
    )

    comparison["classification_transition"] = (
        comparison["robustness_classification_original"]
        + " -> "
        + comparison["robustness_classification_loo"]
    )

    comparison["probability_change_percentage_points"] = (
        comparison["change_probability_better_than_benchmark"] * 100
    )

    return comparison


def validate_comparison(comparison):
    if comparison.empty:
        raise RuntimeError("Comparison output is empty.")

    if comparison.duplicated(KEY_COLUMNS).any():
        raise RuntimeError("Duplicate comparison keys found.")

    numeric_columns = [
        f"change_{column}"
        for column in COMPARISON_COLUMNS
    ]

    if comparison[numeric_columns].isna().any().any():
        raise RuntimeError("Null numeric differences found.")

    if not comparison["season"].eq(2026).all():
        raise RuntimeError("Unexpected season in comparison output.")


def save_table(con, table_name, df):
    con.execute(f'DROP TABLE IF EXISTS "{table_name}"')

    con.register("comparison_import", df)

    try:
        con.execute(
            f"""
            CREATE TABLE "{table_name}" AS
            SELECT *
            FROM comparison_import
            """
        )
    finally:
        con.unregister("comparison_import")


def print_classification_transitions(comparison):
    print("\n" + "=" * 110)
    print("CLASSIFICATION TRANSITION SUMMARY")
    print("=" * 110)

    transitions = (
        comparison.groupby(
            [
                "discipline",
                "metric_name",
                "classification_transition",
            ],
            as_index=False,
        )
        .agg(
            player_context_records=("player_id", "size"),
            unique_players=("player_id", "nunique"),
        )
        .sort_values(
            [
                "discipline",
                "metric_name",
                "player_context_records",
            ],
            ascending=[True, True, False],
        )
    )

    print(transitions.to_string(index=False))

    return transitions


def print_metric_changes(comparison):
    print("\n" + "=" * 110)
    print("AVERAGE EFFECT OF LEAVE-ONE-PLAYER-OUT")
    print("=" * 110)

    summary = (
        comparison.groupby(
            ["discipline", "metric_name"],
            as_index=False,
        )
        .agg(
            records=("player_id", "size"),
            players=("player_id", "nunique"),
            mean_benchmark_change=(
                "change_benchmark_value",
                "mean",
            ),
            mean_advantage_change=(
                "change_median_advantage",
                "mean",
            ),
            mean_probability_change_pp=(
                "probability_change_percentage_points",
                "mean",
            ),
            max_abs_probability_change_pp=(
                "probability_change_percentage_points",
                lambda x: x.abs().max(),
            ),
            classification_changes=(
                "classification_changed",
                "sum",
            ),
        )
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    return summary



def print_changed_players(comparison):
    changed = comparison[
        comparison["classification_changed"]
    ].copy()

    print("\n" + "=" * 110)
    print("PLAYER-CONTEXT CLASSIFICATION CHANGES")
    print("=" * 110)

    if changed.empty:
        print("No player-context classifications changed.")
        return

    # Use player names if available; otherwise rely on player_id.
    name_column = None

    for candidate in [
        "player_name_original",
        "player_name_loo",
        "player_name",
    ]:
        if candidate in changed.columns:
            name_column = candidate
            break

    display_columns = [
        "discipline",
        "metric_name",
        "player_id",
    ]

    if name_column:
        display_columns.append(name_column)

    display_columns += [
        "context_value",
        "robustness_classification_original",
        "robustness_classification_loo",
        "benchmark_value_original",
        "benchmark_value_loo",
        "median_advantage_original",
        "median_advantage_loo",
        "probability_better_than_benchmark_original",
        "probability_better_than_benchmark_loo",
        "probability_change_percentage_points",
    ]

    changed = changed.sort_values(
        "probability_change_percentage_points",
        key=lambda x: x.abs(),
        ascending=False,
    )

    print(
        changed[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )



def print_validation(comparison):
    print("\n" + "=" * 90)
    print("COMPARISON VALIDATION")
    print("=" * 90)

    print(f"Matched records: {len(comparison)}")
    print(f"Unique players: {comparison['player_id'].nunique()}")
    print(
        "Classification changes: "
        f"{comparison['classification_changed'].sum()}"
    )

    print(
        "Unchanged classifications: "
        f"{(~comparison['classification_changed']).sum()}"
    )

    print(
        "Maximum absolute probability change: "
        f"{comparison['probability_change_percentage_points'].abs().max():.4f} pp"
    )

    print("Validation checks: PASSED")


def main():
    global con

    print("=" * 90)
    print("ORIGINAL VS LEAVE-ONE-PLAYER-OUT COMPARISON")
    print("=" * 90)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        validate_table(con, ORIGINAL_TABLE)
        validate_table(con, LOO_TABLE)

        original = load_results(
            con,
            ORIGINAL_TABLE,
            "original",
        )

        loo = load_results(
            con,
            LOO_TABLE,
            "loo",
        )

        comparison = original.merge(
            loo,
            on=KEY_COLUMNS,
            how="outer",
            indicator=True,
            validate="one_to_one",
        )

        unmatched = comparison[comparison["_merge"] != "both"]

        if not unmatched.empty:
            raise RuntimeError(
                f"Unmatched records: {len(unmatched)}"
            )

        comparison = comparison.drop(columns="_merge")

        for column in COMPARISON_COLUMNS:
            comparison[f"change_{column}"] = (
                comparison[f"{column}_loo"]
                - comparison[f"{column}_original"]
            )

        comparison["classification_changed"] = (
            comparison["robustness_classification_original"]
            != comparison["robustness_classification_loo"]
        )

        comparison["classification_transition"] = (
            comparison["robustness_classification_original"]
            + " -> "
            + comparison["robustness_classification_loo"]
        )

        comparison["probability_change_percentage_points"] = (
            comparison["change_probability_better_than_benchmark"] * 100
        )

        validate_comparison(comparison)

        transitions = print_classification_transitions(comparison)
        save_table(con, OUTPUT_TABLE, comparison)
        save_table(con, TRANSITIONS_TABLE, transitions)

        print_metric_changes(comparison)
        print_changed_players(comparison)
        print_validation(comparison)

        print(f"\nOutput table: {OUTPUT_TABLE}")
        print(f"Transitions table: {TRANSITIONS_TABLE}")
        print("\nCOMPARISON COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()


from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

BOOTSTRAP_REPS = 5000
RANDOM_SEED = 42

SOURCE_OUTPUT_TABLE = "PLAYER_BENCHMARK_ROBUSTNESS"
OUTPUT_TABLE = "PLAYER_BENCHMARK_ROBUSTNESS_LOO"

IDENTITY_COLUMNS = [
    "season",
    "player_id",
    "context_type",
    "context_value",
]

METRIC_CONFIGS = [
    {
        "discipline": "Batter",
        "source_table": "BATTER_PLAYER_CONTEXT_METRICS",
        "metrics": [
            {
                "metric_name": "Scoring Rate",
                "numerator": "batting_runs",
                "denominator": "balls_faced",
                "scale": 100.0,
                "direction": "higher",
            },
            {
                "metric_name": "Boundary Ball Percentage",
                "numerator": "boundary_balls",
                "denominator": "balls_faced",
                "scale": 100.0,
                "direction": "higher",
            },
            {
                "metric_name": "Non-Dot Ball Percentage",
                "numerator": "non_dot_balls",
                "denominator": "balls_faced",
                "scale": 100.0,
                "direction": "higher",
            },
            {
                "metric_name": "Boundary Run Percentage",
                "numerator": "boundary_runs",
                "denominator": "batting_runs",
                "scale": 100.0,
                "direction": "higher",
            },
        ],
    },
    {
        "discipline": "Bowler",
        "source_table": "BOWLER_PLAYER_CONTEXT_METRICS",
        "metrics": [
            {
                "metric_name": "Economy Rate",
                "numerator": "runs_conceded",
                "denominator": "legal_balls",
                "scale": 6.0,
                "direction": "lower",
            },
            {
                "metric_name": "Dot Ball Percentage",
                "numerator": "dot_balls",
                "denominator": "legal_balls",
                "scale": 100.0,
                "direction": "higher",
            },
            {
                "metric_name": "Wickets Per 100 Balls",
                "numerator": "credited_wickets",
                "denominator": "legal_balls",
                "scale": 100.0,
                "direction": "higher",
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

    return available


def load_metric_data(con, config, metric):
    table = config["source_table"]

    required = [
        *IDENTITY_COLUMNS,
        metric["numerator"],
        metric["denominator"],
    ]

    available = validate_columns(con, table, required)

    optional_name = "player_name" if "player_name" in available else None

    select_columns = list(required)
    if optional_name:
        select_columns.append(optional_name)

    columns_sql = ", ".join(f'"{column}"' for column in select_columns)

    df = con.execute(
        f"""
        SELECT {columns_sql}
        FROM "{table}"
        WHERE season IN (2025, 2026)
        """
    ).fetchdf()

    if df.empty:
        raise RuntimeError(
            f"No records found for {config['discipline']} "
            f"- {metric['metric_name']}"
        )

    for column in [metric["numerator"], metric["denominator"]]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(
        subset=[
            *IDENTITY_COLUMNS,
            metric["numerator"],
            metric["denominator"],
        ]
    )

    df = df[df[metric["denominator"]] > 0].copy()

    if optional_name is None:
        df["player_name"] = None

    return df


def aggregate_player_contributions(df, metric):
    numerator = metric["numerator"]
    denominator = metric["denominator"]

    return (
        df.groupby(
            ["player_id", "context_type", "context_value"],
            as_index=False,
        )
        .agg(
            numerator=(numerator, "sum"),
            denominator=(denominator, "sum"),
        )
    )


def build_context_populations(training):
    """Build one row per 2025 player within each context."""
    populations = {}

    for context, group in training.groupby(
        ["context_type", "context_value"],
        dropna=False,
    ):
        players = (
            group.groupby("player_id", as_index=False)
            .agg(
                numerator=("numerator", "sum"),
                denominator=("denominator", "sum"),
            )
        )

        players = players[players["denominator"] > 0].copy()

        if not players.empty:
            populations[context] = players

    return populations


def bootstrap_population(players, rng, scale):
    """Bootstrap a pooled, exposure-weighted benchmark."""
    numerators = players["numerator"].to_numpy(dtype=float)
    denominators = players["denominator"].to_numpy(dtype=float)

    n_players = len(players)

    if n_players == 0:
        return None

    benchmark_value = (
        numerators.sum() / denominators.sum()
    ) * scale

    indices = rng.integers(
        0,
        n_players,
        size=(BOOTSTRAP_REPS, n_players),
    )

    sampled_numerators = numerators[indices].sum(axis=1)
    sampled_denominators = denominators[indices].sum(axis=1)

    distributions = (
        sampled_numerators / sampled_denominators
    ) * scale

    metadata = {
        "benchmark_player_count": n_players,
        "benchmark_numerator": float(numerators.sum()),
        "benchmark_denominator": float(denominators.sum()),
        "benchmark_value": float(benchmark_value),
        "bootstrap_std": float(np.std(distributions, ddof=1)),
        "benchmark_ci_lower": float(
            np.quantile(distributions, 0.025)
        ),
        "benchmark_ci_upper": float(
            np.quantile(distributions, 0.975)
        ),
    }

    return distributions, metadata


def classify_robustness(probability):
    if probability >= 0.95:
        return "ROBUSTLY ABOVE EXPECTATION"

    if probability <= 0.05:
        return "ROBUSTLY BELOW EXPECTATION"

    return "UNCERTAIN RELATIVE TO BENCHMARK"


def evaluate_2026_players(
    testing,
    populations,
    metric,
    discipline,
    rng,
):
    records = []
    bootstrap_cache = {}

    scale = metric["scale"]
    direction = metric["direction"]

    for row in testing.itertuples(index=False):
        context = (row.context_type, row.context_value)

        if context not in populations:
            continue

        population = populations[context]

        # Returning players are excluded from their own benchmark.
        is_returning_player = bool(
            population["player_id"].eq(row.player_id).any()
        )

        cache_key = (
            context,
            int(row.player_id) if is_returning_player else None,
        )

        if cache_key not in bootstrap_cache:
            benchmark_population = population

            if is_returning_player:
                benchmark_population = population[
                    population["player_id"] != row.player_id
                ].copy()

            # A context with no remaining reference players cannot
            # support a leave-one-player-out comparison.
            if benchmark_population.empty:
                bootstrap_cache[cache_key] = None
            else:
                bootstrap_cache[cache_key] = bootstrap_population(
                    benchmark_population,
                    rng,
                    scale,
                )

        benchmark_result = bootstrap_cache[cache_key]

        if benchmark_result is None:
            continue

        benchmark_samples, metadata = benchmark_result

        observed = (
            getattr(row, metric["numerator"])
            / getattr(row, metric["denominator"])
        ) * scale

        if direction == "higher":
            advantage_samples = observed - benchmark_samples
        else:
            advantage_samples = benchmark_samples - observed

        probability_better = float(
            np.mean(advantage_samples > 0)
        )

        records.append(
            {
                "discipline": discipline,
                "metric_name": metric["metric_name"],
                "player_id": int(row.player_id),
                "player_name": getattr(row, "player_name", None),
                "context_type": row.context_type,
                "context_value": row.context_value,
                "season": int(row.season),
                "observed_performance": float(observed),
                **metadata,
                "median_advantage": float(
                    np.median(advantage_samples)
                ),
                "advantage_ci_lower": float(
                    np.quantile(advantage_samples, 0.025)
                ),
                "advantage_ci_upper": float(
                    np.quantile(advantage_samples, 0.975)
                ),
                "probability_better_than_benchmark": (
                    probability_better
                ),
                "robustness_classification": classify_robustness(
                    probability_better
                ),
                "metric_direction": direction,
                "benchmark_method": "LEAVE_ONE_PLAYER_OUT",
                "excluded_player_from_benchmark": (
                    is_returning_player
                ),
                "bootstrap_repetitions": BOOTSTRAP_REPS,
            }
        )

    return records


def validate_results(results):
    if results.empty:
        raise RuntimeError(
            "No player benchmark robustness records were generated."
        )

    key_columns = [
        "discipline",
        "metric_name",
        "player_id",
        "context_type",
        "context_value",
        "season",
    ]

    if results.duplicated(subset=key_columns).any():
        raise RuntimeError("Duplicate player-context-metric records found.")

    numeric_columns = [
        "observed_performance",
        "benchmark_value",
        "bootstrap_std",
        "benchmark_ci_lower",
        "benchmark_ci_upper",
        "median_advantage",
        "advantage_ci_lower",
        "advantage_ci_upper",
        "probability_better_than_benchmark",
    ]

    if results[numeric_columns].isna().any().any():
        raise RuntimeError("Unexpected null values in robustness results.")

    probability = results["probability_better_than_benchmark"]

    if ((probability < 0) | (probability > 1)).any():
        raise RuntimeError("Invalid probability values found.")

    if (
        results["advantage_ci_lower"]
        > results["advantage_ci_upper"]
    ).any():
        raise RuntimeError("Invalid advantage confidence intervals.")

    if (results["season"] != 2026).any():
        raise RuntimeError(
            "Output contains records outside the 2026 holdout season."
        )

    returning = results["excluded_player_from_benchmark"]

    if results.loc[returning, "benchmark_player_count"].lt(1).any():
        raise RuntimeError(
            "Returning player has an empty leave-one-out benchmark."
        )


def save_results(con, results):
    con.execute(f"DROP TABLE IF EXISTS {OUTPUT_TABLE}")

    con.register("robustness_results_import", results)

    try:
        con.execute(
            f"""
            CREATE TABLE {OUTPUT_TABLE} AS
            SELECT *
            FROM robustness_results_import
            """
        )
    finally:
        con.unregister("robustness_results_import")


def print_summary(results):
    print("\n" + "=" * 110)
    print("LEAVE-ONE-PLAYER-OUT ROBUSTNESS SUMMARY")
    print("=" * 110)

    summary = (
        results.groupby(
            [
                "discipline",
                "metric_name",
                "robustness_classification",
            ],
            as_index=False,
        )
        .agg(
            player_context_records=("player_id", "size"),
            unique_players=("player_id", "nunique"),
            mean_probability_better=(
                "probability_better_than_benchmark",
                "mean",
            ),
        )
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 110)
    print("BENCHMARK EXCLUSION SUMMARY")
    print("=" * 110)

    print(
        results.groupby(
            ["discipline", "metric_name", "excluded_player_from_benchmark"],
            as_index=False,
        )
        .agg(
            records=("player_id", "size"),
            unique_players=("player_id", "nunique"),
            mean_benchmark_players=("benchmark_player_count", "mean"),
        )
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\n" + "=" * 110)
    print("MOST ROBUST POSITIVE PLAYER-CONTEXT ADVANTAGES")
    print("=" * 110)

    positive = results[
        results["robustness_classification"]
        == "ROBUSTLY ABOVE EXPECTATION"
    ].sort_values(
        "probability_better_than_benchmark",
        ascending=False,
    )

    display_columns = [
        "discipline",
        "metric_name",
        "player_id",
        "player_name",
        "context_value",
        "observed_performance",
        "benchmark_value",
        "median_advantage",
        "advantage_ci_lower",
        "advantage_ci_upper",
        "probability_better_than_benchmark",
        "excluded_player_from_benchmark",
    ]

    if positive.empty:
        print("No robustly positive records.")
    else:
        print(
            positive[display_columns]
            .head(25)
            .to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )


def main():
    print("=" * 90)
    print("PLAYER BENCHMARK ROBUSTNESS - LEAVE-ONE-PLAYER-OUT")
    print("=" * 90)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))
    rng = np.random.default_rng(RANDOM_SEED)

    try:
        all_records = []

        for config in METRIC_CONFIGS:
            print(f"\nProcessing {config['discipline']} metrics...")

            for metric in config["metrics"]:
                print(f"  {metric['metric_name']}")

                data = load_metric_data(con, config, metric)

                training = data[data["season"] == 2025].copy()
                testing = data[data["season"] == 2026].copy()

                if training.empty or testing.empty:
                    print("    Skipped: missing training or holdout records.")
                    continue

                training = aggregate_player_contributions(
                    training,
                    metric,
                )

                populations = build_context_populations(training)

                records = evaluate_2026_players(
                    testing,
                    populations,
                    metric,
                    config["discipline"],
                    rng,
                )

                all_records.extend(records)

                print(
                    f"    2026 player-context records: {len(records)}"
                )

        results = pd.DataFrame(all_records)

        validate_results(results)
        save_results(con, results)
        print_summary(results)

        print("\n" + "=" * 90)
        print("VALIDATION SUMMARY")
        print("=" * 90)
        print(f"Output records: {len(results)}")
        print(f"Unique players: {results['player_id'].nunique()}")
        print(
            "Returning-player records: "
            f"{results['excluded_player_from_benchmark'].sum()}"
        )
        print(
            "New-player records: "
            f"{(~results['excluded_player_from_benchmark']).sum()}"
        )
        print(f"Bootstrap repetitions: {BOOTSTRAP_REPS}")
        print(f"Random seed: {RANDOM_SEED}")
        print("Validation checks: PASSED")
        print(f"\nOutput table: {OUTPUT_TABLE}")
        print("\nANALYSIS COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "replacement_pool"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_SEASON = 2025
EVALUATION_SEASON = 2026

EXPOSURE_THRESHOLDS = [30, 60, 90]
REPLACEMENT_PERCENTILES = [20, 25, 30]

# Minimum number of eligible players for a context to be
# considered adequately populated for initial review.
MIN_CONTEXT_POPULATION = 10

ROLE_TABLE = "PLAYER_SEASON_ROLE_CLASSIFICATION"

# Scale factors convert raw numerator / denominator ratios
# into the units used by the source analytical metrics.
#
# Batting scoring rate:
#   runs / balls * 100 = runs per 100 balls
#
# Bowling economy:
#   runs conceded / legal balls * 6 = runs per 6 legal balls
#
# Bowling wicket rate:
#   credited wickets / legal balls * 100
#
SOURCES = {
    "Batting": {
        "table": "BATTER_PLAYER_CONTEXT_METRICS",
        "exposure": "balls_faced",
        "metrics": {
            "scoring_rate": {
                "numerator": "batting_runs",
                "denominator": "balls_faced",
                "direction": "lower",
                "scale": 100.0,
            },
        },
    },
    "Bowling": {
        "table": "BOWLER_PLAYER_CONTEXT_METRICS",
        "exposure": "legal_balls",
        "metrics": {
            "economy_rate": {
                "numerator": "runs_conceded",
                "denominator": "legal_balls",
                "direction": "higher",
                "scale": 6.0,
            },
            "wickets_per_100_balls": {
                "numerator": "credited_wickets",
                "denominator": "legal_balls",
                "direction": "lower",
                "scale": 100.0,
            },
        },
    },
}

OUTPUT_TABLES = {
    "diagnostics": "REPLACEMENT_POOL_DIAGNOSTICS",
    "sensitivity": "REPLACEMENT_BENCHMARK_SENSITIVITY",
    "stability": "REPLACEMENT_BENCHMARK_STABILITY",
    "loo": "REPLACEMENT_BENCHMARK_LOO",
    "recommendation": "REPLACEMENT_BENCHMARK_RECOMMENDATION",
}


# ============================================================
# DATABASE HELPERS
# ============================================================

def connect_database():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB not found: {DB_PATH}"
        )

    return duckdb.connect(str(DB_PATH))


def table_exists(con, table_name):
    return (
        con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE lower(table_name) = lower(?)
            """,
            [table_name],
        ).fetchone()[0]
        > 0
    )


def get_columns(con, table_name):
    if not table_exists(con, table_name):
        raise ValueError(
            f"Required table does not exist: {table_name}"
        )

    return con.execute(
        f'DESCRIBE SELECT * FROM "{table_name}"'
    ).fetchdf()["column_name"].tolist()


def validate_sources(con):
    required_role = {
        "season",
        "player_id",
        "player_role",
    }

    role_columns = set(get_columns(con, ROLE_TABLE))
    missing = required_role - role_columns

    if missing:
        raise ValueError(
            f"{ROLE_TABLE} missing columns: {sorted(missing)}"
        )

    # A player must have exactly one role classification
    # per season for the merge to be valid.
    duplicate_roles = con.execute(
        f"""
        SELECT
            season,
            player_id,
            COUNT(*) AS record_count
        FROM "{ROLE_TABLE}"
        WHERE season IN (?, ?)
        GROUP BY season, player_id
        HAVING COUNT(*) > 1
        LIMIT 10
        """,
        [REFERENCE_SEASON, EVALUATION_SEASON],
    ).fetchdf()

    if not duplicate_roles.empty:
        raise ValueError(
            "Duplicate player-season role classifications found. "
            "Resolve these before running the replacement analysis.\n"
            f"{duplicate_roles.to_string(index=False)}"
        )

    for discipline, config in SOURCES.items():
        table = config["table"]

        required = {
            "season",
            "player_id",
            "context_type",
            "context_value",
            "matches",
            config["exposure"],
        }

        for metric_config in config["metrics"].values():
            required.add(metric_config["numerator"])
            required.add(metric_config["denominator"])

        available = set(get_columns(con, table))
        missing = required - available

        if missing:
            raise ValueError(
                f"{table} missing columns: {sorted(missing)}"
            )

        count = con.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        ).fetchone()[0]

        print(
            f"{discipline}: {table}: {count:,} records"
        )


# ============================================================
# LOAD AND NORMALISE SOURCE DATA
# ============================================================

def load_source(con, discipline, config):
    table = config["table"]

    df = con.execute(
        f"""
        SELECT *
        FROM "{table}"
        WHERE season IN (?, ?)
        """,
        [REFERENCE_SEASON, EVALUATION_SEASON],
    ).fetchdf()

    role = con.execute(
        f"""
        SELECT
            season,
            player_id,
            player_role
        FROM "{ROLE_TABLE}"
        WHERE season IN (?, ?)
        """,
        [REFERENCE_SEASON, EVALUATION_SEASON],
    ).fetchdf()

    df = df.merge(
        role,
        on=["season", "player_id"],
        how="left",
        validate="many_to_one",
    )

    # Limited-evidence players are excluded from the
    # replacement pool. They remain part of the wider
    # analytical dataset.
    df = df[
        df["player_role"].notna()
        & (df["player_role"] != "Limited evidence")
    ].copy()

    numeric_columns = {
        "season",
        "player_id",
        "matches",
        config["exposure"],
    }

    for metric_config in config["metrics"].values():
        numeric_columns.add(metric_config["numerator"])
        numeric_columns.add(metric_config["denominator"])

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(
        subset=[
            "season",
            "player_id",
            "context_type",
            "context_value",
            config["exposure"],
        ]
    )

    # Reject invalid negative exposure or denominators.
    df = df[df[config["exposure"]] >= 0].copy()

    for metric_config in config["metrics"].values():
        denominator = metric_config["denominator"]
        numerator = metric_config["numerator"]

        df = df[
            (df[denominator] >= 0)
            & (df[numerator] >= 0)
        ].copy()

    return df


# ============================================================
# BUILD PLAYER-LEVEL CONTEXT POPULATIONS
# ============================================================

def build_population_records(df, discipline, config):
    records = []

    exposure_column = config["exposure"]

    # Deliberately exclude player_team from the grouping key.
    # A player should contribute one observation per season
    # and context, not one observation per team record.
    group_columns = [
        "season",
        "player_id",
        "player_role",
        "context_type",
        "context_value",
    ]

    for metric, metric_config in config["metrics"].items():
        numerator_column = metric_config["numerator"]
        denominator_column = metric_config["denominator"]
        scale = metric_config["scale"]

        grouped = (
            df.groupby(
                group_columns,
                dropna=False,
                as_index=False,
            )
            .agg(
                matches=("matches", "max"),
                exposure=(exposure_column, "sum"),
                numerator=(numerator_column, "sum"),
                denominator=(denominator_column, "sum"),
            )
        )

        # Convert the raw ratio into the metric's proper unit.
        grouped["metric_value"] = np.where(
            grouped["denominator"] > 0,
            (
                grouped["numerator"]
                / grouped["denominator"]
            ) * scale,
            np.nan,
        )

        grouped["discipline"] = discipline
        grouped["metric"] = metric
        grouped["metric_scale"] = scale

        grouped["replacement_direction"] = (
            metric_config["direction"]
        )

        grouped = grouped.dropna(
            subset=["metric_value"]
        )

        records.append(grouped)

    if not records:
        return pd.DataFrame()

    result = pd.concat(
        records,
        ignore_index=True,
    )

    # Each player must appear at most once per season,
    # discipline, metric and context.
    uniqueness_columns = [
        "season",
        "player_id",
        "discipline",
        "metric",
        "context_type",
        "context_value",
    ]

    duplicates = result[
        result.duplicated(
            subset=uniqueness_columns,
            keep=False,
        )
    ]

    if not duplicates.empty:
        raise ValueError(
            "Duplicate player-context records remain after "
            "population aggregation:\n"
            f"{duplicates.head(20).to_string(index=False)}"
        )

    return result


# ============================================================
# PERCENTILE DEFINITIONS
# ============================================================

def replacement_percentile(direction, percentile):
    """
    Return the actual distribution percentile representing
    the replacement tail.

    For metrics where lower is worse:
        replacement percentile 20 -> 20th percentile

    For metrics where higher is worse:
        replacement percentile 20 -> 80th percentile
    """
    if direction == "higher":
        return 100 - percentile

    return percentile


def select_percentile(values, direction, percentile):
    values = pd.Series(values).dropna()

    if values.empty:
        return np.nan

    quantile = replacement_percentile(
        direction,
        percentile,
    )

    return float(
        values.quantile(
            quantile / 100,
            interpolation="linear",
        )
    )


# ============================================================
# BENCHMARK CALCULATIONS
# ============================================================

def calculate_group_benchmarks(population):
    diagnostics = []
    sensitivity = []
    loo = []

    group_keys = [
        "discipline",
        "metric",
        "replacement_direction",
        "context_type",
        "context_value",
        "season",
    ]

    for keys, group in population.groupby(
        group_keys,
        dropna=False,
    ):
        (
            discipline,
            metric,
            direction,
            context_type,
            context_value,
            season,
        ) = keys

        season = int(season)

        # All records in a metric group have the same scale.
        scales = group["metric_scale"].dropna().unique()

        if len(scales) != 1:
            raise ValueError(
                f"Inconsistent metric scales for {metric}: {scales}"
            )

        scale = float(scales[0])

        for threshold in EXPOSURE_THRESHOLDS:
            eligible = group[
                group["exposure"] >= threshold
            ].copy()

            n = len(eligible)
            players = eligible["player_id"].nunique()

            total_exposure = eligible["exposure"].sum()
            total_denominator = eligible["denominator"].sum()

            pooled_rate = np.nan

            if (
                total_denominator > 0
                and total_exposure > 0
            ):
                pooled_rate = (
                    eligible["numerator"].sum()
                    / total_denominator
                ) * scale

            diagnostics.append({
                "discipline": discipline,
                "metric": metric,
                "season": season,
                "context_type": context_type,
                "context_value": context_value,
                "minimum_exposure": threshold,
                "eligible_player_contexts": n,
                "unique_players": players,
                "total_exposure": float(total_exposure),
                "pooled_rate": float(pooled_rate),
                "median_player_rate": (
                    float(eligible["metric_value"].median())
                    if n else np.nan
                ),
                "minimum_player_rate": (
                    float(eligible["metric_value"].min())
                    if n else np.nan
                ),
                "maximum_player_rate": (
                    float(eligible["metric_value"].max())
                    if n else np.nan
                ),
            })

            # ------------------------------------------------
            # POOLED CONTEXT-LEVEL BENCHMARK
            # ------------------------------------------------

            sensitivity.append({
                "discipline": discipline,
                "metric": metric,
                "season": season,
                "context_type": context_type,
                "context_value": context_value,
                "minimum_exposure": threshold,
                "benchmark_method": "Pooled rate",
                "replacement_percentile": np.nan,
                "actual_rate_percentile": np.nan,
                "benchmark_value": pooled_rate,
                "eligible_player_contexts": n,
                "unique_players": players,
                "total_exposure": float(total_exposure),
            })

            # ------------------------------------------------
            # PLAYER-LEVEL PERCENTILE BENCHMARKS
            # ------------------------------------------------

            for percentile in REPLACEMENT_PERCENTILES:
                value = select_percentile(
                    eligible["metric_value"],
                    direction,
                    percentile,
                )

                tail = replacement_percentile(
                    direction,
                    percentile,
                )

                sensitivity.append({
                    "discipline": discipline,
                    "metric": metric,
                    "season": season,
                    "context_type": context_type,
                    "context_value": context_value,
                    "minimum_exposure": threshold,
                    "benchmark_method": "Player percentile",
                    "replacement_percentile": percentile,
                    "actual_rate_percentile": tail,
                    "benchmark_value": value,
                    "eligible_player_contexts": n,
                    "unique_players": players,
                    "total_exposure": float(total_exposure),
                })

                # --------------------------------------------
                # LEAVE-ONE-PLAYER-OUT BENCHMARK
                # Only calculated for the reference season.
                # --------------------------------------------

                if season != REFERENCE_SEASON:
                    continue

                for _, player in eligible.iterrows():
                    remaining = eligible[
                        eligible["player_id"]
                        != player["player_id"]
                    ]

                    if remaining.empty:
                        continue

                    remaining_denominator = (
                        remaining["denominator"].sum()
                    )

                    if remaining_denominator > 0:
                        loo_pooled = (
                            remaining["numerator"].sum()
                            / remaining_denominator
                        ) * scale
                    else:
                        loo_pooled = np.nan

                    loo_percentile = select_percentile(
                        remaining["metric_value"],
                        direction,
                        percentile,
                    )

                    loo.append({
                        "discipline": discipline,
                        "metric": metric,
                        "context_type": context_type,
                        "context_value": context_value,
                        "season": season,
                        "player_id": int(player["player_id"]),
                        "minimum_exposure": threshold,
                        "replacement_percentile": percentile,
                        "actual_rate_percentile": tail,
                        "player_metric_value": float(
                            player["metric_value"]
                        ),
                        "pooled_benchmark_inclusive": pooled_rate,
                        "pooled_benchmark_loo": loo_pooled,
                        "percentile_benchmark_inclusive": value,
                        "percentile_benchmark_loo": loo_percentile,
                        "loo_population": len(remaining),
                    })

    return (
        pd.DataFrame(diagnostics),
        pd.DataFrame(sensitivity),
        pd.DataFrame(loo),
    )


# ============================================================
# BENCHMARK STABILITY: 2025 VS 2026
# ============================================================

def calculate_stability(sensitivity):
    reference = sensitivity[
        sensitivity["season"] == REFERENCE_SEASON
    ].copy()

    evaluation = sensitivity[
        sensitivity["season"] == EVALUATION_SEASON
    ].copy()

    keys = [
        "discipline",
        "metric",
        "context_type",
        "context_value",
        "minimum_exposure",
        "benchmark_method",
        "replacement_percentile",
    ]

    # Keep only the fields needed for the comparison.
    reference = reference[
        keys
        + [
            "benchmark_value",
            "eligible_player_contexts",
            "unique_players",
            "total_exposure",
        ]
    ].rename(
        columns={
            "benchmark_value": "benchmark_2025",
            "eligible_player_contexts": "eligible_2025",
            "unique_players": "players_2025",
            "total_exposure": "exposure_2025",
        }
    )

    evaluation = evaluation[
        keys
        + [
            "benchmark_value",
            "eligible_player_contexts",
            "unique_players",
            "total_exposure",
        ]
    ].rename(
        columns={
            "benchmark_value": "benchmark_2026",
            "eligible_player_contexts": "eligible_2026",
            "unique_players": "players_2026",
            "total_exposure": "exposure_2026",
        }
    )

    merged = reference.merge(
        evaluation,
        on=keys,
        how="outer",
        validate="one_to_one",
    )

    merged["benchmark_change"] = (
        merged["benchmark_2026"]
        - merged["benchmark_2025"]
    )

    merged["absolute_benchmark_change"] = (
        merged["benchmark_change"].abs()
    )

    merged["relative_benchmark_change_pct"] = np.where(
        merged["benchmark_2025"].abs() > 1e-12,
        (
            merged["benchmark_change"]
            / merged["benchmark_2025"].abs()
        ) * 100,
        np.nan,
    )

    merged["comparison_status"] = np.select(
        [
            merged["benchmark_2025"].isna(),
            merged["benchmark_2026"].isna(),
        ],
        [
            "Missing 2025 benchmark",
            "Missing 2026 benchmark",
        ],
        default="Comparable",
    )

    return merged


# ============================================================
# RECOMMENDATION DIAGNOSTICS
# ============================================================

def build_recommendation_diagnostics(diagnostics):
    rows = []

    metric_definitions = [
        ("Batting", "scoring_rate"),
        ("Bowling", "economy_rate"),
        ("Bowling", "wickets_per_100_balls"),
    ]

    for discipline, metric in metric_definitions:
        subset = diagnostics[
            (diagnostics["discipline"] == discipline)
            & (diagnostics["metric"] == metric)
            & (diagnostics["season"] == REFERENCE_SEASON)
        ]

        for threshold in EXPOSURE_THRESHOLDS:
            threshold_df = subset[
                subset["minimum_exposure"] == threshold
            ]

            context_count = len(threshold_df)

            thin_contexts = (
                threshold_df["unique_players"]
                < MIN_CONTEXT_POPULATION
            ).sum()

            minimum_population = (
                threshold_df["unique_players"].min()
                if context_count else np.nan
            )

            median_population = (
                threshold_df["unique_players"].median()
                if context_count else np.nan
            )

            adequate_contexts = (
                context_count - thin_contexts
            )

            context_coverage = (
                adequate_contexts / context_count * 100
                if context_count else np.nan
            )

            if thin_contexts:
                interpretation = "Review thin contexts"
            else:
                interpretation = (
                    "Population size acceptable for further review"
                )

            rows.append({
                "discipline": discipline,
                "metric": metric,
                "reference_season": REFERENCE_SEASON,
                "minimum_exposure": threshold,
                "contexts": context_count,
                "contexts_below_10_players": int(thin_contexts),
                "minimum_context_population": minimum_population,
                "median_context_population": median_population,
                "population_coverage_pct": context_coverage,
                "interpretation": interpretation,
            })

    return pd.DataFrame(rows)


# ============================================================
# PERSIST OUTPUTS
# ============================================================

def persist_table(con, table_name, df):
    con.register("output_df", df)

    try:
        con.execute(
            f'DROP TABLE IF EXISTS "{table_name}"'
        )

        con.execute(
            f"""
            CREATE TABLE "{table_name}" AS
            SELECT * FROM output_df
            """
        )
    finally:
        con.unregister("output_df")

    print(
        f"Created {table_name}: {len(df):,} rows"
    )


def export_csv(name, df):
    output_path = OUTPUT_DIR / f"{name}.csv"

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"Exported: {output_path}")


# ============================================================
# REPORTING
# ============================================================

def print_report(
    recommendation,
    sensitivity,
    stability,
    loo,
):
    print("\n" + "=" * 85)
    print("REPLACEMENT-POOL ANALYSIS REPORT")
    print("=" * 85)

    print("\n1. POPULATION DIAGNOSTICS")
    print("-" * 85)

    print(
        recommendation.to_string(index=False)
    )

    print("\n2. BENCHMARK SENSITIVITY SAMPLE")
    print("-" * 85)

    reference_sample = sensitivity[
        sensitivity["season"] == REFERENCE_SEASON
    ].head(30)

    print(
        reference_sample.to_string(index=False)
    )

    print("\n3. BENCHMARK STABILITY")
    print("-" * 85)

    comparable = stability[
        stability["comparison_status"] == "Comparable"
    ]

    print(
        f"Comparable benchmark rows: {len(comparable):,}"
    )

    if not comparable.empty:
        stability_summary = (
            comparable.groupby(
                [
                    "discipline",
                    "metric",
                    "benchmark_method",
                ],
                dropna=False,
            )["relative_benchmark_change_pct"]
            .agg(
                [
                    "count",
                    "median",
                    "mean",
                    "max",
                ]
            )
        )

        print(
            stability_summary.round(4).to_string()
        )

    print("\n4. LEAVE-ONE-PLAYER-OUT")
    print("-" * 85)

    print(f"LOO records: {len(loo):,}")

    if not loo.empty:
        loo = loo.copy()

        loo["percentile_difference"] = (
            loo["percentile_benchmark_loo"]
            - loo["percentile_benchmark_inclusive"]
        )

        loo_summary = (
            loo.groupby(
                ["discipline", "metric"],
                dropna=False,
            )["percentile_difference"]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                    "min",
                    "max",
                ]
            )
        )

        print(
            loo_summary.round(4).to_string()
        )

    print("\n5. OUTPUT TABLES")
    print("-" * 85)

    for table_name in OUTPUT_TABLES.values():
        print(table_name)


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():
    print("=" * 85)
    print("REPLACEMENT-POOL SENSITIVITY ANALYSIS")
    print("=" * 85)

    print(f"DuckDB: {DB_PATH}")
    print(f"Reference season: {REFERENCE_SEASON}")
    print(f"Evaluation season: {EVALUATION_SEASON}")
    print(f"Exposure thresholds: {EXPOSURE_THRESHOLDS}")
    print(f"Replacement percentiles: {REPLACEMENT_PERCENTILES}")

    con = connect_database()

    try:
        print("\nVALIDATING SOURCE TABLES")
        print("-" * 85)

        validate_sources(con)

        population_frames = []

        for discipline, config in SOURCES.items():
            print(
                f"\nLoading {discipline.lower()} population..."
            )

            source = load_source(
                con,
                discipline,
                config,
            )

            population = build_population_records(
                source,
                discipline,
                config,
            )

            print(
                f"Player-context metric records: "
                f"{len(population):,}"
            )

            population_frames.append(population)

        if not population_frames:
            raise ValueError(
                "No population records were created."
            )

        population = pd.concat(
            population_frames,
            ignore_index=True,
        )

        if population.empty:
            raise ValueError(
                "The combined player-context population is empty."
            )

        print("\nVALIDATING METRIC SCALES")
        print("-" * 85)

        print(
            population[
                [
                    "discipline",
                    "metric",
                    "metric_scale",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                ["discipline", "metric"]
            )
            .to_string(index=False)
        )

        print("\nCALCULATING BENCHMARKS")
        print("-" * 85)

        diagnostics, sensitivity, loo = (
            calculate_group_benchmarks(population)
        )

        stability = calculate_stability(sensitivity)

        recommendation = build_recommendation_diagnostics(
            diagnostics
        )

        outputs = {
            OUTPUT_TABLES["diagnostics"]: diagnostics,
            OUTPUT_TABLES["sensitivity"]: sensitivity,
            OUTPUT_TABLES["stability"]: stability,
            OUTPUT_TABLES["loo"]: loo,
            OUTPUT_TABLES["recommendation"]: recommendation,
        }

        print("\nPERSISTING OUTPUTS")
        print("-" * 85)

        for table_name, df in outputs.items():
            persist_table(
                con,
                table_name,
                df,
            )

        export_csv(
            "replacement_pool_diagnostics",
            diagnostics,
        )

        export_csv(
            "replacement_benchmark_sensitivity",
            sensitivity,
        )

        export_csv(
            "replacement_benchmark_stability",
            stability,
        )

        export_csv(
            "replacement_benchmark_loo",
            loo,
        )

        export_csv(
            "replacement_benchmark_recommendation",
            recommendation,
        )

        print_report(
            recommendation,
            sensitivity,
            stability,
            loo,
        )

        print("\n" + "=" * 85)
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 85)

    finally:
        con.close()


if __name__ == "__main__":
    main()
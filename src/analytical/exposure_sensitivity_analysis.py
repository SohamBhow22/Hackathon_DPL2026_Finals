
from pathlib import Path

import duckdb


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_TABLE = "EXPOSURE_SENSITIVITY_DIAGNOSTICS"


# =========================================================
# BUILD EXPOSURE SENSITIVITY DIAGNOSTICS
# =========================================================

def build_exposure_diagnostics(con):

    con.execute(f"""
        CREATE OR REPLACE TABLE {OUTPUT_TABLE} AS

        WITH prediction_data AS (

            -- ---------------------------------------------
            -- BATTER SCORING RATE
            -- ---------------------------------------------

            SELECT
                'Batter' AS discipline,
                'Scoring Rate' AS metric_name,

                player_id,
                context_value,
                test_exposure,
                test_matches,

                scoring_shrinkage_weight AS shrinkage_weight,

                conventional_prediction,
                context_benchmark_prediction,
                adjusted_prediction,

                actual_2026 AS actual_value

            FROM BATTER_TEMPORAL_PREDICTIONS

            UNION ALL

            -- ---------------------------------------------
            -- BOWLER ECONOMY RATE
            -- ---------------------------------------------

            SELECT
                'Bowler' AS discipline,
                'Economy Rate' AS metric_name,

                player_id,
                context_value,
                test_exposure,
                test_matches,

                economy_shrinkage_weight AS shrinkage_weight,

                conventional_economy,
                context_benchmark_economy,
                adjusted_economy,

                actual_2026_economy AS actual_value

            FROM BOWLER_TEMPORAL_PREDICTIONS

            UNION ALL

            -- ---------------------------------------------
            -- BOWLER WICKET RATE
            -- ---------------------------------------------

            SELECT
                'Bowler' AS discipline,
                'Wicket Rate' AS metric_name,

                player_id,
                context_value,
                test_exposure,
                test_matches,

                wicket_shrinkage_weight AS shrinkage_weight,

                conventional_wickets,
                context_benchmark_wickets,
                adjusted_wickets,

                actual_2026_wickets AS actual_value

            FROM BOWLER_TEMPORAL_PREDICTIONS
        ),

        valid_predictions AS (

            SELECT *

            FROM prediction_data

            WHERE
                test_exposure > 0
                AND actual_value IS NOT NULL
                AND conventional_prediction IS NOT NULL
                AND context_benchmark_prediction IS NOT NULL
                AND adjusted_prediction IS NOT NULL
        ),

        ranked_predictions AS (

            SELECT
                *,

                NTILE(4) OVER (
                    PARTITION BY discipline, metric_name
                    ORDER BY
                        test_exposure,
                        player_id,
                        context_value
                ) AS exposure_quartile

            FROM valid_predictions
        ),

        analysis_groups AS (

            -- Phase-specific observations
            SELECT
                *,
                context_value AS context_scope

            FROM ranked_predictions

            UNION ALL

            -- All phases combined
            SELECT
                *,
                'ALL_PHASES' AS context_scope

            FROM ranked_predictions
        )

        SELECT

            discipline,
            metric_name,
            exposure_quartile,
            context_scope,

            COUNT(*) AS observation_count,

            COUNT(DISTINCT player_id) AS unique_players,

            ROUND(AVG(test_exposure), 2)
                AS mean_test_exposure,

            ROUND(AVG(test_matches), 2)
                AS mean_test_matches,

            ROUND(AVG(shrinkage_weight), 4)
                AS mean_shrinkage_weight,

            ROUND(MEDIAN(shrinkage_weight), 4)
                AS median_shrinkage_weight,

            -- ---------------------------------------------
            -- MEAN ABSOLUTE ERROR
            -- ---------------------------------------------

            ROUND(
                AVG(ABS(actual_value - conventional_prediction)),
                4
            ) AS conventional_mae,

            ROUND(
                AVG(ABS(actual_value - context_benchmark_prediction)),
                4
            ) AS context_benchmark_mae,

            ROUND(
                AVG(ABS(actual_value - adjusted_prediction)),
                4
            ) AS adjusted_mae,

            -- ---------------------------------------------
            -- ROOT MEAN SQUARED ERROR
            -- ---------------------------------------------

            ROUND(
                SQRT(
                    AVG(
                        POWER(
                            actual_value - conventional_prediction,
                            2
                        )
                    )
                ),
                4
            ) AS conventional_rmse,

            ROUND(
                SQRT(
                    AVG(
                        POWER(
                            actual_value - context_benchmark_prediction,
                            2
                        )
                    )
                ),
                4
            ) AS context_benchmark_rmse,

            ROUND(
                SQRT(
                    AVG(
                        POWER(
                            actual_value - adjusted_prediction,
                            2
                        )
                    )
                ),
                4
            ) AS adjusted_rmse,

            -- ---------------------------------------------
            -- SIGNED PREDICTION BIAS
            -- Positive = overprediction
            -- Negative = underprediction
            -- ---------------------------------------------

            ROUND(
                AVG(conventional_prediction - actual_value),
                4
            ) AS conventional_bias,

            ROUND(
                AVG(context_benchmark_prediction - actual_value),
                4
            ) AS context_benchmark_bias,

            ROUND(
                AVG(adjusted_prediction - actual_value),
                4
            ) AS adjusted_bias

        FROM analysis_groups

        GROUP BY
            discipline,
            metric_name,
            exposure_quartile,
            context_scope

        ORDER BY
            discipline,
            metric_name,
            exposure_quartile,
            context_scope

    """)


# =========================================================
# VALIDATE OUTPUT
# =========================================================

def validate_output(con):

    row_count = con.execute(f"""
        SELECT COUNT(*)
        FROM {OUTPUT_TABLE}
    """).fetchone()[0]

    if row_count == 0:
        raise ValueError(
            "Exposure sensitivity diagnostics produced no records."
        )

    invalid_rows = con.execute(f"""
        SELECT COUNT(*)

        FROM {OUTPUT_TABLE}

        WHERE
            observation_count <= 0
            OR unique_players <= 0
            OR mean_test_exposure <= 0
    """).fetchone()[0]

    if invalid_rows:
        raise ValueError(
            f"Found {invalid_rows} invalid diagnostic groups."
        )

    duplicate_groups = con.execute(f"""
        SELECT COUNT(*)

        FROM (
            SELECT
                discipline,
                metric_name,
                exposure_quartile,
                context_scope

            FROM {OUTPUT_TABLE}

            GROUP BY
                discipline,
                metric_name,
                exposure_quartile,
                context_scope

            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicate_groups:
        raise ValueError(
            f"Found {duplicate_groups} duplicate diagnostic groups."
        )

    print("\nVALIDATION CHECKS")
    print("-" * 75)
    print(f"Output records: {row_count:,}")
    print(f"Invalid groups: {invalid_rows}")
    print(f"Duplicate groups: {duplicate_groups}")

    return row_count


# =========================================================
# DISPLAY RESULTS
# =========================================================

def display_results(con):

    print("\n" + "=" * 90)
    print("EXPOSURE SENSITIVITY RESULTS")
    print("=" * 90)

    results = con.execute(f"""
        SELECT
            discipline,
            metric_name,
            exposure_quartile,
            context_scope,
            observation_count,
            unique_players,
            mean_test_exposure,
            mean_shrinkage_weight,
            conventional_mae,
            context_benchmark_mae,
            adjusted_mae,
            conventional_rmse,
            context_benchmark_rmse,
            adjusted_rmse

        FROM {OUTPUT_TABLE}

        WHERE context_scope = 'ALL_PHASES'

        ORDER BY
            discipline,
            metric_name,
            exposure_quartile

    """).fetchdf()

    print(results.to_string(index=False))

    print("\n" + "=" * 90)
    print("PHASE-LEVEL RESULTS")
    print("=" * 90)

    phase_results = con.execute(f"""
        SELECT
            discipline,
            metric_name,
            exposure_quartile,
            context_scope,
            observation_count,
            mean_test_exposure,
            mean_shrinkage_weight,
            conventional_mae,
            context_benchmark_mae,
            adjusted_mae

        FROM {OUTPUT_TABLE}

        WHERE context_scope <> 'ALL_PHASES'

        ORDER BY
            discipline,
            metric_name,
            exposure_quartile,
            context_scope

    """).fetchdf()

    print(phase_results.to_string(index=False))


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("EXPOSURE SENSITIVITY ANALYSIS")
    print("=" * 75)

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH))

    try:

        # Check required input tables.
        required_tables = [
            "BATTER_TEMPORAL_PREDICTIONS",
            "BOWLER_TEMPORAL_PREDICTIONS"
        ]

        for table_name in required_tables:

            exists = con.execute("""
                SELECT COUNT(*)

                FROM information_schema.tables

                WHERE table_name = ?
            """, [table_name]).fetchone()[0]

            if not exists:
                raise ValueError(
                    f"Required table missing: {table_name}"
                )

        print("\nBuilding exposure sensitivity diagnostics...")

        build_exposure_diagnostics(con)

        validate_output(con)

        display_results(con)

        print("\n" + "=" * 75)
        print("EXPOSURE SENSITIVITY ANALYSIS COMPLETE")
        print("=" * 75)

        print(f"Output table: {OUTPUT_TABLE}")

    finally:
        con.close()


if __name__ == "__main__":
    main()

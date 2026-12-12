
from pathlib import Path

import duckdb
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
    / "player_context_metrics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_TABLE = "IPL_ANALYTICAL_DELIVERIES"

BATTER_OUTPUT_TABLE = "BATTER_PLAYER_CONTEXT_METRICS"
BOWLER_OUTPUT_TABLE = "BOWLER_PLAYER_CONTEXT_METRICS"

PHASE_CONTEXT = "Match phase"
POSITION_CONTEXT = "Batting position"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def connect_database():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    return duckdb.connect(str(DB_PATH))


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_source(con):

    result = con.execute(
        f"""
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = '{SOURCE_TABLE}'
        """
    ).fetchone()[0]

    if result == 0:
        raise ValueError(
            f"Required source table not found: {SOURCE_TABLE}"
        )

    required_columns = [
        "p_match",
        "inns",
        "p_bat",
        "p_bowl",
        "team_bat",
        "team_bowl",
        "year",
        "match_phase",
        "batruns",
        "ballfaced",
        "calculated_delivery_runs",
        "calculated_bowler_runs",
        "is_legal_delivery",
        "is_bowler_credited_wicket",
        "ball_id",
    ]

    source_columns = con.execute(
        f"DESCRIBE SELECT * FROM {SOURCE_TABLE}"
    ).df()["column_name"].tolist()

    missing_columns = [
        column
        for column in required_columns
        if column not in source_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required source columns: {missing_columns}"
        )

    row_count = con.execute(
        f"SELECT COUNT(*) FROM {SOURCE_TABLE}"
    ).fetchone()[0]

    print(f"Source records: {row_count:,}")
    print("PASS: Source table and required columns validated.")

    return row_count


# ============================================================
# BUILD BATTER POSITION MAPPING
# ============================================================

def build_batter_position_mapping(con):

    print("\nBUILDING OBSERVED BATTING POSITION MAPPING")
    print("-" * 70)

    query = f"""
    WITH first_striker_appearance AS (

        SELECT
            year AS season,
            p_match,
            inns,
            p_bat AS player_id,
            team_bat AS player_team,
            MIN(ball_id) AS first_ball_id

        FROM {SOURCE_TABLE}

        WHERE p_bat IS NOT NULL
          AND ball_id IS NOT NULL

        GROUP BY
            year,
            p_match,
            inns,
            p_bat,
            team_bat
    ),

    ranked_batters AS (

        SELECT
            season,
            p_match,
            inns,
            player_id,
            player_team,
            first_ball_id,

            ROW_NUMBER() OVER (
                PARTITION BY
                    season,
                    p_match,
                    inns
                ORDER BY
                    first_ball_id,
                    player_id
            ) AS observed_batting_order

        FROM first_striker_appearance
    )

    SELECT
        season,
        p_match,
        inns,
        player_id,
        player_team,
        observed_batting_order,

        CASE
            WHEN observed_batting_order <= 3
                THEN 'Top order'

            WHEN observed_batting_order <= 6
                THEN 'Middle order'

            ELSE 'Lower order'
        END AS batting_position

    FROM ranked_batters
    """

    positions = con.execute(query).df()

    key = [
        "season",
        "p_match",
        "inns",
        "player_id",
    ]

    if positions.duplicated(subset=key).any():
        raise AssertionError(
            "Duplicate player-innings position records."
        )

    print(
        f"Player-innings position records: {len(positions):,}"
    )

    print("\nObserved batting position distribution:")

    print(
        positions["batting_position"]
        .value_counts()
        .to_string()
    )

    print(
        "\nNOTE: Position is inferred from first striker "
        "appearance, not an official scorecard position."
    )

    return positions


# ============================================================
# BUILD BATTER METRICS
# ============================================================

def build_batter_metrics(con, positions):

    print("\nBUILDING BATTER CONTEXT METRICS")
    print("-" * 70)

    con.register(
        "batter_positions_df",
        positions,
    )

    try:

        query = f"""

        WITH delivery_data AS (

            SELECT
                d.year AS season,
                d.p_match,
                d.inns,

                d.p_bat AS player_id,
                d.team_bat AS player_team,

                d.match_phase,

                d.batruns,
                d.ballfaced,

                -- Only batter-scored fours and sixes
                -- count as boundary balls.
                CASE
                    WHEN d.ballfaced = 1
                     AND d.batruns IN (4, 6)
                    THEN 1
                    ELSE 0
                END AS is_boundary_ball,

                CASE
                    WHEN d.ballfaced = 1
                     AND d.batruns > 0
                    THEN 1
                    ELSE 0
                END AS is_non_dot_ball,

                CASE
                    WHEN d.ballfaced = 1
                     AND d.batruns = 0
                    THEN 1
                    ELSE 0
                END AS is_batting_dot_ball,

                -- Boundary runs include only fours and sixes.
                CASE
                    WHEN d.ballfaced = 1
                     AND d.batruns IN (4, 6)
                    THEN d.batruns
                    ELSE 0
                END AS boundary_runs,

                p.batting_position

            FROM {SOURCE_TABLE} d

            LEFT JOIN batter_positions_df p

                ON d.year = p.season
               AND d.p_match = p.p_match
               AND d.inns = p.inns
               AND d.p_bat = p.player_id
               AND d.team_bat = p.player_team

            WHERE d.p_bat IS NOT NULL
        ),

        contextual_data AS (

            SELECT
                season,
                player_id,
                player_team,

                '{PHASE_CONTEXT}' AS context_type,
                match_phase AS context_value,

                p_match,
                inns,

                batruns,
                ballfaced,

                is_boundary_ball,
                is_non_dot_ball,
                is_batting_dot_ball,

                boundary_runs

            FROM delivery_data

            WHERE match_phase IS NOT NULL

            UNION ALL

            SELECT
                season,
                player_id,
                player_team,

                '{POSITION_CONTEXT}' AS context_type,
                batting_position AS context_value,

                p_match,
                inns,

                batruns,
                ballfaced,

                is_boundary_ball,
                is_non_dot_ball,
                is_batting_dot_ball,

                boundary_runs

            FROM delivery_data

            WHERE batting_position IS NOT NULL
        ),

        aggregated AS (

            SELECT

                season,
                player_id,
                player_team,
                context_type,
                context_value,

                COUNT(DISTINCT p_match) AS matches,

                COUNT(DISTINCT
                    CAST(p_match AS VARCHAR)
                    || '|'
                    || CAST(inns AS VARCHAR)
                ) AS innings,

                SUM(batruns) AS batting_runs,

                SUM(ballfaced) AS balls_faced,

                SUM(is_boundary_ball) AS boundary_balls,

                SUM(is_non_dot_ball) AS non_dot_balls,

                SUM(is_batting_dot_ball) AS batting_dot_balls,

                SUM(boundary_runs) AS boundary_runs,

                COUNT(DISTINCT CASE
                    WHEN ballfaced = 1
                    THEN p_match
                END) AS batting_matches_with_balls

            FROM contextual_data

            GROUP BY
                season,
                player_id,
                player_team,
                context_type,
                context_value
        )

        SELECT

            *,

            batting_runs * 100.0
                / NULLIF(balls_faced, 0)
                AS scoring_rate,

            boundary_balls * 100.0
                / NULLIF(balls_faced, 0)
                AS boundary_ball_pct,

            non_dot_balls * 100.0
                / NULLIF(balls_faced, 0)
                AS non_dot_ball_pct,

            batting_dot_balls * 100.0
                / NULLIF(balls_faced, 0)
                AS batting_dot_ball_pct,

            boundary_runs * 100.0
                / NULLIF(batting_runs, 0)
                AS boundary_run_pct

        FROM aggregated

        """

        result = con.execute(query).df()

    finally:

        con.unregister("batter_positions_df")

    validate_batter_metrics(result)

    print(
        f"Batter context records: {len(result):,}"
    )

    return result


# ============================================================
# BUILD BOWLER METRICS
# ============================================================

def build_bowler_metrics(con):

    print("\nBUILDING BOWLER CONTEXT METRICS")
    print("-" * 70)

    query = f"""

    WITH delivery_data AS (

        SELECT

            year AS season,

            p_match,

            inns,

            p_bowl AS player_id,

            team_bowl AS player_team,

            match_phase,

            calculated_bowler_runs AS runs_conceded,

            calculated_delivery_runs,

            is_legal_delivery,

            is_bowler_credited_wicket,

            CASE
                WHEN is_legal_delivery
                 AND calculated_delivery_runs = 0
                THEN 1
                ELSE 0
            END AS is_bowling_dot_ball

        FROM {SOURCE_TABLE}

        WHERE p_bowl IS NOT NULL
    ),

    aggregated AS (

        SELECT

            season,

            player_id,

            player_team,

            '{PHASE_CONTEXT}' AS context_type,

            match_phase AS context_value,

            COUNT(DISTINCT p_match) AS matches,

            COUNT(DISTINCT
                CAST(p_match AS VARCHAR)
                || '|'
                || CAST(inns AS VARCHAR)
            ) AS innings,

            SUM(
                CASE
                    WHEN is_legal_delivery
                    THEN 1
                    ELSE 0
                END
            ) AS legal_balls,

            SUM(runs_conceded) AS runs_conceded,

            SUM(
                CASE
                    WHEN is_legal_delivery
                    THEN is_bowling_dot_ball
                    ELSE 0
                END
            ) AS dot_balls,

            -- Wicket credit is independent of delivery legality.
            -- For example, a stumping off a wide is credited
            -- to the bowler even though the delivery is illegal.
            SUM(
                CASE
                    WHEN is_bowler_credited_wicket
                    THEN 1
                    ELSE 0
                END
            ) AS credited_wickets

        FROM delivery_data

        WHERE match_phase IS NOT NULL

        GROUP BY
            season,
            player_id,
            player_team,
            match_phase
    )

    SELECT

        *,

        runs_conceded * 6.0
            / NULLIF(legal_balls, 0)
            AS economy_rate,

        dot_balls * 100.0
            / NULLIF(legal_balls, 0)
            AS dot_ball_pct,

        credited_wickets * 100.0
            / NULLIF(legal_balls, 0)
            AS wickets_per_100_balls,

        legal_balls * 1.0
            / NULLIF(credited_wickets, 0)
            AS bowling_strike_rate,

        runs_conceded * 1.0
            / NULLIF(credited_wickets, 0)
            AS bowling_average

    FROM aggregated

    """

    result = con.execute(query).df()

    validate_bowler_metrics(result)

    print(
        f"Bowler context records: {len(result):,}"
    )

    return result


# ============================================================
# BATTER VALIDATION
# ============================================================

def validate_batter_metrics(batters):

    print("\nVALIDATING BATTER METRICS")
    print("-" * 70)

    key = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    if batters.duplicated(subset=key).any():
        raise AssertionError(
            "Duplicate batter-context keys."
        )

    count_columns = [
        "batting_runs",
        "balls_faced",
        "boundary_balls",
        "non_dot_balls",
        "batting_dot_balls",
        "boundary_runs",
    ]

    if batters[count_columns].isna().any().any():
        raise AssertionError(
            "Missing batter metric counts."
        )

    if (batters["balls_faced"] <= 0).any():
        raise AssertionError(
            "Non-positive batter exposure."
        )

    if not (
        batters["boundary_balls"]
        <= batters["non_dot_balls"]
    ).all():

        raise AssertionError(
            "Boundary balls exceed non-dot balls."
        )

    if not (
        batters["non_dot_balls"]
        + batters["batting_dot_balls"]
        == batters["balls_faced"]
    ).all():

        raise AssertionError(
            "Batting dot/non-dot balls do not reconcile."
        )

    if not (
        batters["boundary_runs"]
        <= batters["batting_runs"]
    ).all():

        raise AssertionError(
            "Boundary runs exceed total batting runs."
        )

    if (
        batters["boundary_ball_pct"].dropna() > 100
    ).any():

        raise AssertionError(
            "Invalid boundary-ball percentage."
        )

    if (
        batters["non_dot_ball_pct"].dropna() > 100
    ).any():

        raise AssertionError(
            "Invalid non-dot-ball percentage."
        )

    if (
        batters["boundary_run_pct"].dropna() > 100
    ).any():

        raise AssertionError(
            "Invalid boundary-run percentage."
        )

    print("PASS: Batter metric keys are unique.")
    print("PASS: Batting exposure reconciles.")
    print("PASS: Dot and non-dot balls reconcile.")
    print("PASS: Boundary metrics are internally consistent.")


# ============================================================
# BOWLER VALIDATION
# ============================================================

def validate_bowler_metrics(bowlers):

    print("\nVALIDATING BOWLER METRICS")
    print("-" * 70)

    key = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    if bowlers.duplicated(subset=key).any():
        raise AssertionError(
            "Duplicate bowler-context keys."
        )

    count_columns = [
        "legal_balls",
        "runs_conceded",
        "dot_balls",
        "credited_wickets",
    ]

    if bowlers[count_columns].isna().any().any():
        raise AssertionError(
            "Missing bowler metric counts."
        )

    if (bowlers["legal_balls"] <= 0).any():
        raise AssertionError(
            "Non-positive bowling exposure."
        )

    if not (
        bowlers["dot_balls"]
        <= bowlers["legal_balls"]
    ).all():

        raise AssertionError(
            "Bowling dot balls exceed legal balls."
        )

    if (
        bowlers["dot_ball_pct"].dropna() > 100
    ).any():

        raise AssertionError(
            "Invalid bowling dot-ball percentage."
        )

    print("PASS: Bowler metric keys are unique.")
    print("PASS: Legal-ball exposure is positive.")
    print("PASS: Dot-ball counts are within legal-ball exposure.")


# ============================================================
# SOURCE RECONCILIATION
# ============================================================

def validate_source_reconciliation(con, batters, bowlers):

    print("\nSOURCE RECONCILIATION")
    print("=" * 70)

    # --------------------------------------------------------
    # BATTER RECONCILIATION
    # --------------------------------------------------------

    source_batting = con.execute(
        f"""
        SELECT

            year AS season,

            SUM(batruns) AS batting_runs,

            SUM(ballfaced) AS balls_faced,

            SUM(
                CASE
                    WHEN ballfaced = 1
                     AND batruns IN (4, 6)
                    THEN 1
                    ELSE 0
                END
            ) AS boundary_balls,

            SUM(
                CASE
                    WHEN ballfaced = 1
                     AND batruns > 0
                    THEN 1
                    ELSE 0
                END
            ) AS non_dot_balls,

            SUM(
                CASE
                    WHEN ballfaced = 1
                     AND batruns = 0
                    THEN 1
                    ELSE 0
                END
            ) AS batting_dot_balls,

            SUM(
                CASE
                    WHEN ballfaced = 1
                     AND batruns IN (4, 6)
                    THEN batruns
                    ELSE 0
                END
            ) AS boundary_runs

        FROM {SOURCE_TABLE}

        WHERE p_bat IS NOT NULL

        GROUP BY year

        ORDER BY year
        """
    ).df()

    batter_reconciliation = (
        batters.loc[
            batters["context_type"] == PHASE_CONTEXT
        ]
        .groupby("season", as_index=False)
        .agg(
            batting_runs=("batting_runs", "sum"),
            balls_faced=("balls_faced", "sum"),
            boundary_balls=("boundary_balls", "sum"),
            non_dot_balls=("non_dot_balls", "sum"),
            batting_dot_balls=("batting_dot_balls", "sum"),
            boundary_runs=("boundary_runs", "sum"),
        )
    )

    pd.testing.assert_frame_equal(
        source_batting.sort_values("season").reset_index(drop=True),
        batter_reconciliation.sort_values("season").reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    print("PASS: Batter metrics reconcile to source deliveries.")

    # --------------------------------------------------------
    # BOWLER RECONCILIATION
    # --------------------------------------------------------

    source_bowling = con.execute(
        f"""
        SELECT

            year AS season,

            SUM(
                CASE
                    WHEN is_legal_delivery
                    THEN 1
                    ELSE 0
                END
            ) AS legal_balls,

            SUM(calculated_bowler_runs) AS runs_conceded,

            SUM(
                CASE
                    WHEN is_legal_delivery
                     AND calculated_delivery_runs = 0
                    THEN 1
                    ELSE 0
                END
            ) AS dot_balls,

            SUM(
                CASE
                    WHEN is_bowler_credited_wicket
                    THEN 1
                    ELSE 0
                END
            ) AS credited_wickets

        FROM {SOURCE_TABLE}

        WHERE p_bowl IS NOT NULL

        GROUP BY year

        ORDER BY year
        """
    ).df()

    bowler_reconciliation = (
        bowlers.groupby("season", as_index=False)
        .agg(
            legal_balls=("legal_balls", "sum"),
            runs_conceded=("runs_conceded", "sum"),
            dot_balls=("dot_balls", "sum"),
            credited_wickets=("credited_wickets", "sum"),
        )
    )

    pd.testing.assert_frame_equal(
        source_bowling.sort_values("season").reset_index(drop=True),
        bowler_reconciliation.sort_values("season").reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    print("PASS: Bowler metrics reconcile to source deliveries.")


# ============================================================
# EXPORT OUTPUTS
# ============================================================

def export_outputs(con, batters, bowlers):

    con.register(
        "batter_metrics_df",
        batters,
    )

    try:

        con.execute(
            f"""
            CREATE OR REPLACE TABLE {BATTER_OUTPUT_TABLE} AS
            SELECT *
            FROM batter_metrics_df
            """
        )

    finally:

        con.unregister("batter_metrics_df")

    con.register(
        "bowler_metrics_df",
        bowlers,
    )

    try:

        con.execute(
            f"""
            CREATE OR REPLACE TABLE {BOWLER_OUTPUT_TABLE} AS
            SELECT *
            FROM bowler_metrics_df
            """
        )

    finally:

        con.unregister("bowler_metrics_df")

    batters.to_csv(
        OUTPUT_DIR / "batter_player_context_metrics.csv",
        index=False,
    )

    bowlers.to_csv(
        OUTPUT_DIR / "bowler_player_context_metrics.csv",
        index=False,
    )

    print("\nOUTPUT TABLES")
    print("-" * 70)

    print(BATTER_OUTPUT_TABLE)
    print(BOWLER_OUTPUT_TABLE)

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_DIR)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(batters, bowlers):

    print("\nBATTER CONTEXT SUMMARY")
    print("=" * 70)

    batter_summary = (
        batters.groupby(
            [
                "season",
                "context_type",
                "context_value",
            ]
        )
        .agg(
            players=("player_id", "nunique"),
            runs=("batting_runs", "sum"),
            balls=("balls_faced", "sum"),
            boundary_ball_pct=("boundary_ball_pct", "median"),
            non_dot_ball_pct=("non_dot_ball_pct", "median"),
            batting_dot_ball_pct=("batting_dot_ball_pct", "median"),
        )
        .round(2)
    )

    print(batter_summary.to_string())

    print("\nBOWLER CONTEXT SUMMARY")
    print("=" * 70)

    bowler_summary = (
        bowlers.groupby(
            [
                "season",
                "context_value",
            ]
        )
        .agg(
            players=("player_id", "nunique"),
            legal_balls=("legal_balls", "sum"),
            runs_conceded=("runs_conceded", "sum"),
            dot_ball_pct=("dot_ball_pct", "median"),
            wickets=("credited_wickets", "sum"),
        )
    )

    bowler_summary["economy_rate"] = (
        bowler_summary["runs_conceded"]
        * 6.0
        / bowler_summary["legal_balls"]
    )

    bowler_summary = bowler_summary[
        [
            "players",
            "legal_balls",
            "runs_conceded",
            "economy_rate",
            "dot_ball_pct",
            "wickets",
        ]
    ].round(2)

    print(bowler_summary.to_string())


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("EXPANDED PLAYER CONTEXT METRICS")
    print("=" * 75)

    con = connect_database()

    try:

        validate_source(con)

        positions = build_batter_position_mapping(con)

        batters = build_batter_metrics(
            con,
            positions,
        )

        bowlers = build_bowler_metrics(con)

        validate_source_reconciliation(
            con,
            batters,
            bowlers,
        )

        print_summary(
            batters,
            bowlers,
        )

        export_outputs(
            con,
            batters,
            bowlers,
        )

        print("\n" + "=" * 75)
        print("PASS: EXPANDED PLAYER CONTEXT METRICS COMPLETED.")
        print("=" * 75)

    finally:

        con.close()


if __name__ == "__main__":
    main()

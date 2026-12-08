from pathlib import Path

import duckdb
import pandas as pd


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "confounding_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_TABLE = "IPL_ANALYTICAL_DELIVERIES"


# ---------------------------------------------------------------------
# 2. Batter context exposure
# ---------------------------------------------------------------------

BATTER_QUERY = """
CREATE OR REPLACE TABLE BATTER_CONTEXT_EXPOSURE AS

WITH striker_first_appearance AS (

    SELECT
        year AS season,
        p_match,
        inns,
        p_bat AS player_id,
        MIN(ball_id) AS first_striker_ball_id

    FROM IPL_ANALYTICAL_DELIVERIES

    WHERE p_bat IS NOT NULL

    GROUP BY
        year,
        p_match,
        inns,
        p_bat
),

batting_positions AS (

    SELECT
        season,
        p_match,
        inns,
        player_id,

        ROW_NUMBER() OVER (
            PARTITION BY season, p_match, inns
            ORDER BY first_striker_ball_id, player_id
        ) AS observed_striker_order

    FROM striker_first_appearance
),

batting_delivery_context AS (

    SELECT
        d.year AS season,
        d.p_match,
        d.inns,
        d.p_bat AS player_id,
        d.bat AS player_name,
        d.team_bat AS player_team,
        d.team_bowl AS opposition,
        d.ground,
        d.match_phase,

        CASE
            WHEN bp.observed_striker_order <= 3
                THEN 'Top order'
            WHEN bp.observed_striker_order <= 6
                THEN 'Middle order'
            ELSE 'Lower order'
        END AS batting_position_group,

        COALESCE(d.batruns, 0) AS batting_runs,
        COALESCE(d.ballfaced, 0) AS balls_faced,

        CASE
            WHEN d.dismissed_player_id = d.p_bat
                THEN 1
            ELSE 0
        END AS striker_dismissal

    FROM IPL_ANALYTICAL_DELIVERIES d

    LEFT JOIN batting_positions bp
        ON d.year = bp.season
        AND d.p_match = bp.p_match
        AND d.inns = bp.inns
        AND d.p_bat = bp.player_id

    WHERE d.p_bat IS NOT NULL
),

context_rows AS (

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Batting position' AS context_type,
        batting_position_group AS context_value,
        p_match,
        inns,
        batting_runs,
        balls_faced,
        striker_dismissal

    FROM batting_delivery_context

    UNION ALL

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Match phase' AS context_type,
        match_phase AS context_value,
        p_match,
        inns,
        batting_runs,
        balls_faced,
        striker_dismissal

    FROM batting_delivery_context

    UNION ALL

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Venue' AS context_type,
        ground AS context_value,
        p_match,
        inns,
        batting_runs,
        balls_faced,
        striker_dismissal

    FROM batting_delivery_context

    UNION ALL

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Opposition' AS context_type,
        opposition AS context_value,
        p_match,
        inns,
        batting_runs,
        balls_faced,
        striker_dismissal

    FROM batting_delivery_context
),

aggregated AS (

    SELECT
        season,
        player_id,
        MAX(player_name) AS player_name,
        MAX(player_team) AS player_team,
        context_type,
        context_value,

        COUNT(
            DISTINCT p_match
        ) AS matches,

        COUNT(
            DISTINCT (
                CAST(p_match AS VARCHAR)
                || '|'
                || CAST(inns AS VARCHAR)
            )
        ) AS innings,

        SUM(batting_runs) AS batting_runs,
        SUM(balls_faced) AS balls_faced,
        SUM(striker_dismissal) AS striker_dismissals

    FROM context_rows

    GROUP BY
        season,
        player_id,
        context_type,
        context_value
)

SELECT
    *,

    ROUND(
        100.0 * balls_faced
        / NULLIF(
            SUM(balls_faced) OVER (
                PARTITION BY
                    season,
                    player_id,
                    context_type
            ),
            0
        ),
        2
    ) AS exposure_pct,

    ROUND(
        100.0 * batting_runs
        / NULLIF(balls_faced, 0),
        2
    ) AS strike_rate,

    ROUND(
        batting_runs * 1.0
        / NULLIF(striker_dismissals, 0),
        2
    ) AS striker_based_batting_average

FROM aggregated
"""


# ---------------------------------------------------------------------
# 3. Bowler context exposure
# ---------------------------------------------------------------------

BOWLER_QUERY = """
CREATE OR REPLACE TABLE BOWLER_CONTEXT_EXPOSURE AS

WITH bowling_delivery_context AS (

    SELECT
        year AS season,
        p_match,
        inns,
        p_bowl AS player_id,
        bowl AS player_name,
        team_bowl AS player_team,
        team_bat AS opposition,
        ground,
        match_phase,

        COALESCE(
            CAST(is_legal_delivery AS INTEGER),
            0
        ) AS legal_balls,

        COALESCE(
            calculated_bowler_runs,
            0
        ) AS runs_conceded,

        COALESCE(
            CAST(is_bowler_credited_wicket AS INTEGER),
            0
        ) AS credited_wickets

    FROM IPL_ANALYTICAL_DELIVERIES

    WHERE p_bowl IS NOT NULL
),

context_rows AS (

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Match phase' AS context_type,
        match_phase AS context_value,
        p_match,
        inns,
        legal_balls,
        runs_conceded,
        credited_wickets

    FROM bowling_delivery_context

    UNION ALL

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Venue' AS context_type,
        ground AS context_value,
        p_match,
        inns,
        legal_balls,
        runs_conceded,
        credited_wickets

    FROM bowling_delivery_context

    UNION ALL

    SELECT
        season,
        player_id,
        player_name,
        player_team,
        'Opposition' AS context_type,
        opposition AS context_value,
        p_match,
        inns,
        legal_balls,
        runs_conceded,
        credited_wickets

    FROM bowling_delivery_context
),

aggregated AS (

    SELECT
        season,
        player_id,
        MAX(player_name) AS player_name,
        MAX(player_team) AS player_team,
        context_type,
        context_value,

        COUNT(
            DISTINCT p_match
        ) AS matches,

        COUNT(
            DISTINCT (
                CAST(p_match AS VARCHAR)
                || '|'
                || CAST(inns AS VARCHAR)
            )
        ) AS innings,

        SUM(legal_balls) AS legal_balls,
        SUM(runs_conceded) AS runs_conceded,
        SUM(credited_wickets) AS credited_wickets

    FROM context_rows

    GROUP BY
        season,
        player_id,
        context_type,
        context_value
)

SELECT
    *,

    ROUND(
        100.0 * legal_balls
        / NULLIF(
            SUM(legal_balls) OVER (
                PARTITION BY
                    season,
                    player_id,
                    context_type
            ),
            0
        ),
        2
    ) AS exposure_pct,

    ROUND(
        6.0 * runs_conceded
        / NULLIF(legal_balls, 0),
        2
    ) AS economy_rate,

    ROUND(
        legal_balls * 1.0
        / NULLIF(credited_wickets, 0),
        2
    ) AS bowling_strike_rate,

    ROUND(
        100.0 * credited_wickets
        / NULLIF(legal_balls, 0),
        2
    ) AS wickets_per_100_balls

FROM aggregated
"""


# ---------------------------------------------------------------------
# 4. Reconciliation checks
# ---------------------------------------------------------------------

def validate_batter_context(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """
    Confirm that contextual aggregations reconcile to the
    season-level batting profile for runs and balls faced.

    Dismissals are deliberately not reconciled here because
    the context table uses striker dismissals, while the
    season profile counts actual dismissed players.
    """

    result = con.execute("""
        SELECT
            c.season,
            c.player_id,
            c.context_type,

            SUM(c.batting_runs) AS contextual_runs,
            SUM(c.balls_faced) AS contextual_balls,

            p.batting_runs AS profile_runs,
            p.balls_faced AS profile_balls

        FROM BATTER_CONTEXT_EXPOSURE c

        INNER JOIN PLAYER_SEASON_BATTING_PROFILE p
            ON c.season = p.season
            AND c.player_id = p.player_id

        GROUP BY
            c.season,
            c.player_id,
            c.context_type,
            p.batting_runs,
            p.balls_faced

        HAVING
            SUM(c.batting_runs) <> p.batting_runs
            OR SUM(c.balls_faced) <> p.balls_faced
    """).fetchdf()

    if not result.empty:
        print("\nBatter reconciliation failures:")
        print(result.to_string(index=False))

        raise AssertionError(
            "Batter contextual totals do not reconcile."
        )

    print(
        "PASS: Batter contextual runs and balls reconcile."
    )


def validate_bowler_context(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """
    Confirm that contextual bowling aggregations reconcile
    to the season-level bowling profile.
    """

    result = con.execute("""
        SELECT
            c.season,
            c.player_id,
            c.context_type,

            SUM(c.legal_balls) AS contextual_balls,
            SUM(c.runs_conceded) AS contextual_runs,
            SUM(c.credited_wickets) AS contextual_wickets,

            p.legal_balls_bowled AS profile_balls,
            p.bowling_runs_conceded AS profile_runs,
            p.credited_wickets AS profile_wickets

        FROM BOWLER_CONTEXT_EXPOSURE c

        INNER JOIN PLAYER_SEASON_BOWLING_PROFILE p
            ON c.season = p.season
            AND c.player_id = p.player_id

        GROUP BY
            c.season,
            c.player_id,
            c.context_type,
            p.legal_balls_bowled,
            p.bowling_runs_conceded,
            p.credited_wickets

        HAVING
            SUM(c.legal_balls) <> p.legal_balls_bowled
            OR SUM(c.runs_conceded)
                <> p.bowling_runs_conceded
            OR SUM(c.credited_wickets)
                <> p.credited_wickets
    """).fetchdf()

    if not result.empty:
        print("\nBowler reconciliation failures:")
        print(result.to_string(index=False))

        raise AssertionError(
            "Bowler contextual totals do not reconcile."
        )

    print(
        "PASS: Bowler contextual totals reconcile."
    )


# ---------------------------------------------------------------------
# 5. Output summaries
# ---------------------------------------------------------------------

def print_context_summary(
    con: duckdb.DuckDBPyConnection,
) -> None:

    print("\nBATTER CONTEXT EXPOSURE")

    print(
        con.execute("""
            SELECT
                context_type,
                COUNT(*) AS player_context_records,
                COUNT(DISTINCT player_id) AS players,
                SUM(batting_runs) AS total_runs,
                SUM(balls_faced) AS total_balls
            FROM BATTER_CONTEXT_EXPOSURE
            GROUP BY context_type
            ORDER BY context_type
        """).fetchdf().to_string(index=False)
    )

    print("\nBOWLER CONTEXT EXPOSURE")

    print(
        con.execute("""
            SELECT
                context_type,
                COUNT(*) AS player_context_records,
                COUNT(DISTINCT player_id) AS players,
                SUM(legal_balls) AS total_legal_balls,
                SUM(runs_conceded) AS total_runs_conceded,
                SUM(credited_wickets) AS total_wickets
            FROM BOWLER_CONTEXT_EXPOSURE
            GROUP BY context_type
            ORDER BY context_type
        """).fetchdf().to_string(index=False)
    )


# ---------------------------------------------------------------------
# 6. Export results
# ---------------------------------------------------------------------

def export_results(
    con: duckdb.DuckDBPyConnection,
) -> None:

    tables = {
        "BATTER_CONTEXT_EXPOSURE":
            "batter_context_exposure.csv",

        "BOWLER_CONTEXT_EXPOSURE":
            "bowler_context_exposure.csv",
    }

    for table_name, filename in tables.items():

        df = con.execute(
            f"SELECT * FROM {table_name}"
        ).fetchdf()

        output_path = OUTPUT_DIR / filename

        df.to_csv(
            output_path,
            index=False,
        )

        print(
            f"Exported: "
            f"{output_path.relative_to(PROJECT_ROOT)}"
        )


# ---------------------------------------------------------------------
# 7. Main execution
# ---------------------------------------------------------------------

def main():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(
        database=str(DB_PATH)
    )

    try:

        source_count = con.execute(
            f"SELECT COUNT(*) FROM {SOURCE_TABLE}"
        ).fetchone()[0]

        print("\n" + "=" * 70)
        print("CONFOUNDING FACTOR ANALYSIS")
        print("=" * 70)

        print(
            f"Source table: {SOURCE_TABLE}"
        )

        print(
            f"Source rows: {source_count:,}"
        )

        # Build analytical tables.
        con.execute(BATTER_QUERY)
        con.execute(BOWLER_QUERY)

        # Validate contextual aggregations.
        validate_batter_context(con)
        validate_bowler_context(con)

        # Display summary.
        print_context_summary(con)

        # Export CSV reports.
        export_results(con)

        print("\nPASS: Initial confounding analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()
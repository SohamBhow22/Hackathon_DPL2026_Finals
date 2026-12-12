
from pathlib import Path

import duckdb


DB_PATH = Path("data/dpl.duckdb")


def build_batting_profile(con: duckdb.DuckDBPyConnection) -> None:
    """
    Build player-season batting performance profiles.

    Batting runs and balls faced are aggregated from the striker's
    delivery records. Dismissals are separately aggregated using
    dismissed_player_id so non-striker dismissals are also counted.
    """

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_BATTING_PROFILE AS

        WITH batting_base AS (
            SELECT
                year AS season,
                p_bat AS player_id,
                bat AS player_name,

                COUNT(DISTINCT CONCAT(
                    CAST(p_match AS VARCHAR), '|',
                    CAST(inns AS VARCHAR)
                )) AS batting_innings,

                COUNT(DISTINCT p_match) AS matches_batted,

                SUM(COALESCE(batruns, 0)) AS batting_runs,

                SUM(COALESCE(ballfaced, 0)) AS balls_faced,

                SUM(
                    CASE WHEN batruns = 4 THEN 1 ELSE 0 END
                ) AS fours,

                SUM(
                    CASE WHEN batruns = 6 THEN 1 ELSE 0 END
                ) AS sixes,

                SUM(
                    CASE
                        WHEN COALESCE(ballfaced, 0) = 1
                         AND COALESCE(batruns, 0) = 0
                        THEN 1
                        ELSE 0
                    END
                ) AS dot_balls

            FROM SCORING_IPL_DELIVERIES
            GROUP BY year, p_bat, bat
        ),

        dismissal_base AS (
            SELECT
                year AS season,
                dismissed_player_id AS player_id,

                SUM(
                    CASE WHEN is_wicket THEN 1 ELSE 0 END
                ) AS dismissals

            FROM SCORING_IPL_DELIVERIES
            WHERE dismissed_player_id IS NOT NULL
            GROUP BY year, dismissed_player_id
        )

        SELECT
            b.season,
            b.player_id,
            b.player_name,

            b.matches_batted,
            b.batting_innings,
            b.batting_runs,
            b.balls_faced,

            COALESCE(d.dismissals, 0) AS dismissals,

            b.fours,
            b.sixes,
            b.dot_balls,

            CASE
                WHEN COALESCE(d.dismissals, 0) > 0
                THEN ROUND(
                    b.batting_runs * 1.0 / d.dismissals, 2
                )
                ELSE NULL
            END AS batting_average,

            CASE
                WHEN b.balls_faced > 0
                THEN ROUND(
                    b.batting_runs * 100.0 / b.balls_faced, 2
                )
                ELSE NULL
            END AS strike_rate,

            CASE
                WHEN b.balls_faced > 0
                THEN ROUND(
                    (b.fours + b.sixes) * 100.0 / b.balls_faced, 2
                )
                ELSE NULL
            END AS boundary_frequency_pct,

            CASE
                WHEN b.balls_faced > 0
                THEN ROUND(
                    b.dot_balls * 100.0 / b.balls_faced, 2
                )
                ELSE NULL
            END AS dot_ball_pct,

            CASE
                WHEN b.batting_runs > 0
                THEN ROUND(
                    (b.fours * 4 + b.sixes * 6) * 100.0
                    / b.batting_runs, 2
                )
                ELSE NULL
            END AS boundary_runs_pct

        FROM batting_base b

        LEFT JOIN dismissal_base d
            ON b.season = d.season
           AND b.player_id = d.player_id
    """)


def build_bowling_profile(con: duckdb.DuckDBPyConnection) -> None:
    """
    Build player-season bowling performance profiles.

    Uses legal deliveries, reconciled bowler runs and bowler-credited
    wickets. Non-bowler dismissals are excluded from wicket totals.
    """

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_BOWLING_PROFILE AS

        SELECT
            year AS season,
            p_bowl AS player_id,
            bowl AS player_name,

            COUNT(DISTINCT p_match) AS matches_bowled,

            COUNT(DISTINCT CONCAT(
                CAST(p_match AS VARCHAR), '|',
                CAST(inns AS VARCHAR)
            )) AS bowling_innings,

            SUM(
                CASE
                    WHEN is_legal_delivery THEN 1
                    ELSE 0
                END
            ) AS legal_balls_bowled,

            SUM(COALESCE(calculated_bowler_runs, 0))
                AS bowling_runs_conceded,

            SUM(
                CASE
                    WHEN is_bowler_credited_wicket THEN 1
                    ELSE 0
                END
            ) AS credited_wickets,

            SUM(
                CASE
                    WHEN is_legal_delivery
                     AND COALESCE(calculated_delivery_runs, 0) = 0
                    THEN 1
                    ELSE 0
                END
            ) AS dot_balls_bowled,

            SUM(
                CASE WHEN wide > 0 THEN 1 ELSE 0 END
            ) AS wides_conceded,

            SUM(
                CASE WHEN noball > 0 THEN 1 ELSE 0 END
            ) AS no_balls_conceded

        FROM SCORING_IPL_DELIVERIES

        GROUP BY year, p_bowl, bowl
    """)

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_BOWLING_PROFILE AS

        SELECT
            *,

            CASE
                WHEN legal_balls_bowled > 0
                THEN ROUND(
                    bowling_runs_conceded * 6.0
                    / legal_balls_bowled, 2
                )
                ELSE NULL
            END AS economy_rate,

            CASE
                WHEN credited_wickets > 0
                THEN ROUND(
                    legal_balls_bowled * 1.0
                    / credited_wickets, 2
                )
                ELSE NULL
            END AS bowling_strike_rate,

            CASE
                WHEN credited_wickets > 0
                THEN ROUND(
                    bowling_runs_conceded * 1.0
                    / credited_wickets, 2
                )
                ELSE NULL
            END AS bowling_average,

            CASE
                WHEN legal_balls_bowled > 0
                THEN ROUND(
                    dot_balls_bowled * 100.0
                    / legal_balls_bowled, 2
                )
                ELSE NULL
            END AS dot_ball_pct

        FROM PLAYER_SEASON_BOWLING_PROFILE
    """)


def validate_profiles(con: duckdb.DuckDBPyConnection) -> None:
    """Run basic structural and arithmetic validation."""

    batting_rows = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_BATTING_PROFILE
    """).fetchone()[0]

    bowling_rows = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_BOWLING_PROFILE
    """).fetchone()[0]

    batting_invalid = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_BATTING_PROFILE
        WHERE batting_runs < 0
           OR balls_faced < 0
           OR dismissals < 0
           OR fours < 0
           OR sixes < 0
    """).fetchone()[0]

    bowling_invalid = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_BOWLING_PROFILE
        WHERE legal_balls_bowled < 0
           OR bowling_runs_conceded < 0
           OR credited_wickets < 0
    """).fetchone()[0]

    batting_duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT season, player_id
            FROM PLAYER_SEASON_BATTING_PROFILE
            GROUP BY season, player_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    bowling_duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT season, player_id
            FROM PLAYER_SEASON_BOWLING_PROFILE
            GROUP BY season, player_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print("\nPERFORMANCE PROFILE VALIDATION")
    print("--------------------------------")
    print(f"Batting profile rows: {batting_rows}")
    print(f"Bowling profile rows: {bowling_rows}")
    print(f"Invalid batting records: {batting_invalid}")
    print(f"Invalid bowling records: {bowling_invalid}")
    print(f"Duplicate batting player-season keys: {batting_duplicates}")
    print(f"Duplicate bowling player-season keys: {bowling_duplicates}")

    if batting_rows == 0 or bowling_rows == 0:
        raise ValueError("One or both performance profiles are empty.")

    if any([
        batting_invalid,
        bowling_invalid,
        batting_duplicates,
        bowling_duplicates
    ]):
        raise ValueError("Performance profile validation failed.")

    print("\nPASS: Performance profiles passed basic validation.")


def print_profile_summaries(con: duckdb.DuckDBPyConnection) -> None:
    print("\nBATTING PROFILE — SEASON SUMMARY")
    print("---------------------------------")

    print(con.execute("""
        SELECT
            season,
            COUNT(*) AS players,
            SUM(batting_runs) AS total_runs,
            SUM(balls_faced) AS total_balls_faced,
            SUM(dismissals) AS total_dismissals,
            ROUND(
                SUM(batting_runs) * 100.0
                / NULLIF(SUM(balls_faced), 0), 2
            ) AS aggregate_strike_rate
        FROM PLAYER_SEASON_BATTING_PROFILE
        GROUP BY season
        ORDER BY season
    """).df().to_string(index=False))

    print("\nBOWLING PROFILE — SEASON SUMMARY")
    print("---------------------------------")

    print(con.execute("""
        SELECT
            season,
            COUNT(*) AS players,
            SUM(legal_balls_bowled) AS total_legal_balls,
            SUM(bowling_runs_conceded) AS total_runs_conceded,
            SUM(credited_wickets) AS total_credited_wickets,
            ROUND(
                SUM(bowling_runs_conceded) * 6.0
                / NULLIF(SUM(legal_balls_bowled), 0), 2
            ) AS aggregate_economy
        FROM PLAYER_SEASON_BOWLING_PROFILE
        GROUP BY season
        ORDER BY season
    """).df().to_string(index=False))


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        print("Building batting performance profile...")
        build_batting_profile(con)

        print("Building bowling performance profile...")
        build_bowling_profile(con)

        validate_profiles(con)
        print_profile_summaries(con)

        print("\nCreated tables:")
        print("- PLAYER_SEASON_BATTING_PROFILE")
        print("- PLAYER_SEASON_BOWLING_PROFILE")

    finally:
        con.close()


if __name__ == "__main__":
    main()

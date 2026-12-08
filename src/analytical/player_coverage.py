
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def build_player_coverage():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # --------------------------------------------------
        # 1. BATTING PARTICIPATION BY PLAYER AND SEASON
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_BATTING AS

            SELECT

                p_bat AS player_id,
                bat AS player_name,
                year AS season,

                COUNT(DISTINCT p_match)
                    AS batting_matches,

                COUNT(DISTINCT
                    CAST(p_match AS VARCHAR)
                    || '|'
                    || CAST(inns AS VARCHAR)
                ) AS batting_innings,

                COUNT(*) AS batting_delivery_records,

                SUM(
                    CASE
                        WHEN ballfaced THEN 1
                        ELSE 0
                    END
                ) AS balls_faced,

                SUM(batruns) AS batting_runs,

                COUNT(DISTINCT team_bat)
                    AS batting_teams_count

            FROM SCORING_IPL_DELIVERIES

            GROUP BY
                p_bat,
                bat,
                year
        """)

        # --------------------------------------------------
        # 2. BOWLING PARTICIPATION BY PLAYER AND SEASON
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_BOWLING AS

            SELECT

                p_bowl AS player_id,
                bowl AS player_name,
                year AS season,

                COUNT(DISTINCT p_match)
                    AS bowling_matches,

                COUNT(DISTINCT
                    CAST(p_match AS VARCHAR)
                    || '|'
                    || CAST(inns AS VARCHAR)
                ) AS bowling_innings,

                COUNT(*) AS bowling_delivery_records,

                SUM(
                    CASE
                        WHEN is_legal_delivery THEN 1
                        ELSE 0
                    END
                ) AS legal_balls_bowled,

                SUM(bowlruns) AS bowling_runs_conceded,

                SUM(
                    CASE
                        WHEN is_bowler_credited_wicket THEN 1
                        ELSE 0
                    END
                ) AS credited_wickets

            FROM SCORING_IPL_DELIVERIES

            GROUP BY
                p_bowl,
                bowl,
                year
        """)

        # --------------------------------------------------
        # 3. PLAYER MATCH INVOLVEMENT
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_MATCHES AS

            WITH player_match_roles AS (

                SELECT DISTINCT
                    p_bat AS player_id,
                    bat AS player_name,
                    year AS season,
                    p_match
                FROM SCORING_IPL_DELIVERIES

                UNION

                SELECT DISTINCT
                    p_bowl AS player_id,
                    bowl AS player_name,
                    year AS season,
                    p_match
                FROM SCORING_IPL_DELIVERIES

            )

            SELECT

                player_id,
                player_name,
                season,

                COUNT(DISTINCT p_match)
                    AS matches_involved

            FROM player_match_roles

            GROUP BY
                player_id,
                player_name,
                season
        """)

        # --------------------------------------------------
        # 4. COMBINE BATTING AND BOWLING COVERAGE
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_COVERAGE AS

            SELECT

                COALESCE(b.player_id, w.player_id)
                    AS player_id,

                COALESCE(b.player_name, w.player_name)
                    AS player_name,

                COALESCE(b.season, w.season)
                    AS season,

                COALESCE(m.matches_involved, 0)
                    AS matches_involved,

                COALESCE(b.batting_matches, 0)
                    AS batting_matches,

                COALESCE(b.batting_innings, 0)
                    AS batting_innings,

                COALESCE(b.batting_delivery_records, 0)
                    AS batting_delivery_records,

                COALESCE(b.balls_faced, 0)
                    AS balls_faced,

                COALESCE(b.batting_runs, 0)
                    AS batting_runs,

                COALESCE(b.batting_teams_count, 0)
                    AS batting_teams_count,

                COALESCE(w.bowling_matches, 0)
                    AS bowling_matches,

                COALESCE(w.bowling_innings, 0)
                    AS bowling_innings,

                COALESCE(w.bowling_delivery_records, 0)
                    AS bowling_delivery_records,

                COALESCE(w.legal_balls_bowled, 0)
                    AS legal_balls_bowled,

                COALESCE(w.bowling_runs_conceded, 0)
                    AS bowling_runs_conceded,

                COALESCE(w.credited_wickets, 0)
                    AS credited_wickets

            FROM PLAYER_SEASON_BATTING b

            FULL OUTER JOIN PLAYER_SEASON_BOWLING w
                ON b.player_id = w.player_id
                AND b.season = w.season

            LEFT JOIN PLAYER_SEASON_MATCHES m
                ON COALESCE(b.player_id, w.player_id) = m.player_id
                AND COALESCE(b.season, w.season) = m.season

        """)

        # --------------------------------------------------
        # 5. AGGREGATE COVERAGE ACROSS SEASONS
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_COVERAGE AS

            SELECT

                player_id,
                MIN(player_name) AS player_name,

                COUNT(DISTINCT season)
                    AS seasons_present,

                STRING_AGG(
                    DISTINCT CAST(season AS VARCHAR),
                    ', ' ORDER BY CAST(season AS VARCHAR)
                ) AS seasons,

                MIN(season) AS first_season,
                MAX(season) AS last_season,

                COUNT(DISTINCT season) = 2
                    AS appeared_both_seasons,

                SUM(matches_involved)
                    AS total_matches_involved,

                SUM(batting_matches)
                    AS total_batting_matches,

                SUM(batting_innings)
                    AS total_batting_innings,

                SUM(balls_faced)
                    AS total_balls_faced,

                SUM(batting_runs)
                    AS total_batting_runs,

                SUM(bowling_matches)
                    AS total_bowling_matches,

                SUM(bowling_innings)
                    AS total_bowling_innings,

                SUM(legal_balls_bowled)
                    AS total_legal_balls_bowled,

                SUM(bowling_runs_conceded)
                    AS total_bowling_runs_conceded,

                SUM(credited_wickets)
                    AS total_credited_wickets,

                SUM(batting_matches) > 0
                    AS has_batting_participation,

                SUM(bowling_matches) > 0
                    AS has_bowling_participation

            FROM PLAYER_SEASON_COVERAGE

            GROUP BY player_id

        """)

        # --------------------------------------------------
        # 6. OVERALL DATASET PROFILE
        # --------------------------------------------------

        overview = con.execute("""
            SELECT

                COUNT(*) AS unique_players,

                COUNT(*) FILTER (
                    WHERE appeared_both_seasons
                ) AS players_in_both_seasons,

                COUNT(*) FILTER (
                    WHERE has_batting_participation
                ) AS players_with_batting_participation,

                COUNT(*) FILTER (
                    WHERE has_bowling_participation
                ) AS players_with_bowling_participation,

                COUNT(*) FILTER (
                    WHERE has_batting_participation
                      AND has_bowling_participation
                ) AS players_with_both_roles

            FROM PLAYER_COVERAGE
        """).df()

        print("\\nPLAYER COVERAGE OVERVIEW")
        print("------------------------")
        print(overview.to_string(index=False))

        # --------------------------------------------------
        # 7. SEASON-WISE PARTICIPATION
        # --------------------------------------------------

        seasonal = con.execute("""
            SELECT

                season,

                COUNT(*) AS unique_players,

                COUNT(*) FILTER (
                    WHERE batting_matches > 0
                ) AS players_with_batting_participation,

                COUNT(*) FILTER (
                    WHERE bowling_matches > 0
                ) AS players_with_bowling_participation,

                COUNT(*) FILTER (
                    WHERE batting_matches > 0
                      AND bowling_matches > 0
                ) AS players_with_both_roles,

                SUM(matches_involved)
                    AS total_player_match_involvements

            FROM PLAYER_SEASON_COVERAGE

            GROUP BY season
            ORDER BY season
        """).df()

        print("\\nSEASON-WISE PLAYER PARTICIPATION")
        print("--------------------------------")
        print(seasonal.to_string(index=False))

        # --------------------------------------------------
        # 8. PLAYER EXPOSURE DISTRIBUTION
        # --------------------------------------------------

        exposure = con.execute("""
            SELECT

                COUNT(*) AS players,

                ROUND(
                    AVG(total_balls_faced), 2
                ) AS avg_balls_faced,

                MEDIAN(total_balls_faced)
                    AS median_balls_faced,

                QUANTILE_CONT(
                    total_balls_faced, 0.25
                ) AS q25_balls_faced,

                QUANTILE_CONT(
                    total_balls_faced, 0.75
                ) AS q75_balls_faced,

                ROUND(
                    AVG(total_legal_balls_bowled), 2
                ) AS avg_legal_balls_bowled,

                MEDIAN(total_legal_balls_bowled)
                    AS median_legal_balls_bowled

            FROM PLAYER_COVERAGE
        """).df()

        print("\\nPLAYER EXPOSURE DISTRIBUTION")
        print("----------------------------")
        print(exposure.to_string(index=False))

        # --------------------------------------------------
        # 9. LOW-EXPOSURE PLAYER COUNTS
        # --------------------------------------------------

        low_exposure = con.execute("""
            SELECT

                COUNT(*) FILTER (
                    WHERE total_balls_faced < 30
                      AND has_batting_participation
                ) AS batters_below_30_balls,

                COUNT(*) FILTER (
                    WHERE total_balls_faced < 60
                      AND has_batting_participation
                ) AS batters_below_60_balls,

                COUNT(*) FILTER (
                    WHERE total_legal_balls_bowled < 60
                      AND has_bowling_participation
                ) AS bowlers_below_60_legal_balls,

                COUNT(*) FILTER (
                    WHERE total_legal_balls_bowled < 120
                      AND has_bowling_participation
                ) AS bowlers_below_120_legal_balls

            FROM PLAYER_COVERAGE
        """).df()

        print("\\nLOW-EXPOSURE PLAYER COUNTS")
        print("--------------------------")
        print(low_exposure.to_string(index=False))

        # --------------------------------------------------
        # 10. PLAYER SEASON OVERLAP
        # --------------------------------------------------

        overlap = con.execute("""
            SELECT

                player_id,
                player_name,

                total_matches_involved,

                total_balls_faced,
                total_batting_runs,

                total_legal_balls_bowled,
                total_credited_wickets

            FROM PLAYER_COVERAGE

            WHERE appeared_both_seasons

            ORDER BY player_name

        """).df()

        print("\\nPLAYERS PRESENT IN BOTH SEASONS")
        print("--------------------------------")
        print(overlap.to_string(index=False))

        # --------------------------------------------------
        # 11. VALIDATION GATES
        # --------------------------------------------------

        player_count = overview.iloc[0]["unique_players"]

        if player_count == 0:
            raise ValueError("No players found.")

        # Independently calculate the expected player population
        expected_player_count = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT p_bat AS player_id
                FROM SCORING_IPL_DELIVERIES

                UNION

                SELECT p_bowl AS player_id
                FROM SCORING_IPL_DELIVERIES
            )
        """).fetchone()[0]

        if player_count != expected_player_count:
            raise ValueError(
                f"Player coverage mismatch: "
                f"expected {expected_player_count}, "
                f"found {player_count}"
            )

        season_count = con.execute("""
            SELECT COUNT(DISTINCT season)
            FROM PLAYER_SEASON_COVERAGE
        """).fetchone()[0]

        if season_count != 2:
            raise ValueError(
                f"Unexpected season count: {season_count}"
            )

        print("\\nPASS: Player coverage profiling completed.")

        print("\\nCreated tables:")
        print("- PLAYER_SEASON_BATTING")
        print("- PLAYER_SEASON_BOWLING")
        print("- PLAYER_SEASON_MATCHES")
        print("- PLAYER_SEASON_COVERAGE")
        print("- PLAYER_COVERAGE")

    finally:
        con.close()


if __name__ == "__main__":
    build_player_coverage()

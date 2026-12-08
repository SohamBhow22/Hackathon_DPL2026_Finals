
from pathlib import Path

import duckdb


DB_PATH = Path("data/dpl.duckdb")


def build_opposition_matchup_analysis():
    con = duckdb.connect(str(DB_PATH))

    try:
        # ---------------------------------------------------------
        # 1. Batter performance against each opposition
        # ---------------------------------------------------------
        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_OPPOSITION_BATTING AS
            SELECT
                year AS season,
                p_bat AS player_id,
                bat AS player_name,
                team_bat AS player_team,
                team_bowl AS opposition,

                COUNT(DISTINCT p_match) AS matches,
                COUNT(DISTINCT (p_match, inns)) AS innings,

                SUM(batruns) AS runs,
                SUM(ballfaced) AS balls_faced,

                COUNT(*) FILTER (
                    WHERE is_wicket
                      AND dismissed_player_id = p_bat
                ) AS striker_dismissals,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                      AND dismissed_player_id = p_bat
                ) AS bowler_credited_dismissals,

                CASE
                    WHEN SUM(ballfaced) > 0
                    THEN
                        100.0 * SUM(batruns) /
                        SUM(ballfaced)
                    ELSE NULL
                END AS strike_rate,

                CASE
                    WHEN COUNT(*) FILTER (
                        WHERE is_wicket
                          AND dismissed_player_id = p_bat
                    ) > 0
                    THEN
                        SUM(batruns) * 1.0 /
                        COUNT(*) FILTER (
                            WHERE is_wicket
                              AND dismissed_player_id = p_bat
                        )
                    ELSE NULL
                END AS batting_average

            FROM IPL_ANALYTICAL_DELIVERIES

            GROUP BY
                year,
                p_bat,
                bat,
                team_bat,
                team_bowl
        """)

        # ---------------------------------------------------------
        # 2. Bowler performance against each opposition
        # ---------------------------------------------------------
        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_OPPOSITION_BOWLING AS
            SELECT
                year AS season,
                p_bowl AS player_id,
                bowl AS player_name,
                team_bowl AS player_team,
                team_bat AS opposition,

                COUNT(DISTINCT p_match) AS matches,
                COUNT(DISTINCT (p_match, inns)) AS innings,

                SUM(is_legal_delivery::INTEGER) AS legal_balls,
                SUM(bowlruns) AS runs_conceded,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                ) AS credited_wickets,

                CASE
                    WHEN SUM(is_legal_delivery::INTEGER) > 0
                    THEN
                        6.0 * SUM(bowlruns) /
                        SUM(is_legal_delivery::INTEGER)
                    ELSE NULL
                END AS economy_rate,

                CASE
                    WHEN COUNT(*) FILTER (
                        WHERE is_bowler_credited_wicket
                    ) > 0
                    THEN
                        SUM(bowlruns) * 1.0 /
                        COUNT(*) FILTER (
                            WHERE is_bowler_credited_wicket
                        )
                    ELSE NULL
                END AS bowling_average,

                CASE
                    WHEN COUNT(*) FILTER (
                        WHERE is_bowler_credited_wicket
                    ) > 0
                    THEN
                        SUM(is_legal_delivery::INTEGER) * 1.0 /
                        COUNT(*) FILTER (
                            WHERE is_bowler_credited_wicket
                        )
                    ELSE NULL
                END AS bowling_strike_rate

            FROM IPL_ANALYTICAL_DELIVERIES

            GROUP BY
                year,
                p_bowl,
                bowl,
                team_bowl,
                team_bat
        """)

        # ---------------------------------------------------------
        # 3. Actual player dismissals against each opposition
        #
        # Unlike the batting profile, this table attributes
        # dismissals to dismissed_player_id, not p_bat.
        #
        # This captures non-striker run-outs and retired-outs
        # without incorrectly assigning them to the striker.
        # ---------------------------------------------------------
        con.execute("""
            CREATE OR REPLACE TABLE PLAYER_SEASON_OPPOSITION_DISMISSALS AS
            SELECT
                year AS season,

                dismissed_player_id AS player_id,
                team_bat AS player_team,
                team_bowl AS opposition,

                COUNT(DISTINCT p_match) AS matches,
                COUNT(DISTINCT (p_match, inns)) AS innings,

                COUNT(*) AS total_dismissals,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                ) AS bowler_credited_dismissals,

                COUNT(*) FILTER (
                    WHERE NOT is_bowler_credited_wicket
                ) AS non_bowler_credited_dismissals

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE is_wicket
              AND dismissed_player_id IS NOT NULL

            GROUP BY
                year,
                dismissed_player_id,
                team_bat,
                team_bowl
        """)

        # ---------------------------------------------------------
        # 4. Batter versus bowler matchup
        # ---------------------------------------------------------
        con.execute("""
            CREATE OR REPLACE TABLE BATTER_BOWLER_MATCHUPS AS
            SELECT
                year AS season,

                p_bat AS batter_id,
                bat AS batter_name,
                team_bat AS batting_team,

                p_bowl AS bowler_id,
                bowl AS bowler_name,
                team_bowl AS bowling_team,

                COUNT(DISTINCT p_match) AS matches,
                COUNT(DISTINCT (p_match, inns)) AS innings,

                COUNT(*) AS deliveries,

                SUM(ballfaced) AS balls_faced,
                SUM(batruns) AS batter_runs,
                SUM(bowlruns) AS bowler_runs_conceded,

                SUM(is_legal_delivery::INTEGER) AS legal_balls,

                COUNT(*) FILTER (
                    WHERE is_wicket
                      AND dismissed_player_id = p_bat
                ) AS striker_dismissals,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                      AND dismissed_player_id = p_bat
                ) AS bowler_credited_dismissals,

                CASE
                    WHEN SUM(ballfaced) > 0
                    THEN
                        100.0 * SUM(batruns) /
                        SUM(ballfaced)
                    ELSE NULL
                END AS batter_strike_rate,

                CASE
                    WHEN SUM(is_legal_delivery::INTEGER) > 0
                    THEN
                        6.0 * SUM(bowlruns) /
                        SUM(is_legal_delivery::INTEGER)
                    ELSE NULL
                END AS bowler_economy_rate

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE p_bat IS NOT NULL
              AND p_bowl IS NOT NULL

            GROUP BY
                year,
                p_bat,
                bat,
                team_bat,
                p_bowl,
                bowl,
                team_bowl
        """)

        # ---------------------------------------------------------
        # 5. Basic structural validation
        # ---------------------------------------------------------
        tables = [
            "PLAYER_SEASON_OPPOSITION_BATTING",
            "PLAYER_SEASON_OPPOSITION_BOWLING",
            "PLAYER_SEASON_OPPOSITION_DISMISSALS",
            "BATTER_BOWLER_MATCHUPS",
        ]

        print("\nTABLE ROW COUNTS")

        for table in tables:
            row_count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table}: {row_count:,} rows")

        # ---------------------------------------------------------
        # 6. Duplicate-key validation
        # ---------------------------------------------------------
        duplicate_checks = {
            "PLAYER_SEASON_OPPOSITION_BATTING": """
                SELECT COUNT(*)
                FROM (
                    SELECT
                        season,
                        player_id,
                        opposition
                    FROM PLAYER_SEASON_OPPOSITION_BATTING
                    GROUP BY ALL
                    HAVING COUNT(*) > 1
                )
            """,

            "PLAYER_SEASON_OPPOSITION_BOWLING": """
                SELECT COUNT(*)
                FROM (
                    SELECT
                        season,
                        player_id,
                        opposition
                    FROM PLAYER_SEASON_OPPOSITION_BOWLING
                    GROUP BY ALL
                    HAVING COUNT(*) > 1
                )
            """,

            "PLAYER_SEASON_OPPOSITION_DISMISSALS": """
                SELECT COUNT(*)
                FROM (
                    SELECT
                        season,
                        player_id,
                        player_team,
                        opposition
                    FROM PLAYER_SEASON_OPPOSITION_DISMISSALS
                    GROUP BY ALL
                    HAVING COUNT(*) > 1
                )
            """,

            "BATTER_BOWLER_MATCHUPS": """
                SELECT COUNT(*)
                FROM (
                    SELECT
                        season,
                        batter_id,
                        bowler_id
                    FROM BATTER_BOWLER_MATCHUPS
                    GROUP BY ALL
                    HAVING COUNT(*) > 1
                )
            """,
        }

        print("\nDUPLICATE-KEY VALIDATION")

        for table, query in duplicate_checks.items():
            duplicates = con.execute(query).fetchone()[0]

            print(f"{table}: {duplicates} duplicate keys")

            if duplicates != 0:
                raise ValueError(
                    f"Duplicate grain detected in {table}"
                )

        # ---------------------------------------------------------
        # 7. Batting reconciliation
        # ---------------------------------------------------------
        source_batting = con.execute("""
            SELECT
                SUM(batruns),
                SUM(ballfaced)
            FROM IPL_ANALYTICAL_DELIVERIES
        """).fetchone()

        opposition_batting = con.execute("""
            SELECT
                SUM(runs),
                SUM(balls_faced)
            FROM PLAYER_SEASON_OPPOSITION_BATTING
        """).fetchone()

        matchup_batting = con.execute("""
            SELECT
                SUM(batter_runs),
                SUM(balls_faced)
            FROM BATTER_BOWLER_MATCHUPS
        """).fetchone()

        print("\nBATTER RECONCILIATION")
        print("Source:             ", source_batting)
        print("Opposition profile: ", opposition_batting)
        print("Matchup profile:    ", matchup_batting)

        if source_batting != opposition_batting:
            raise ValueError(
                "Batting opposition aggregation does not reconcile"
            )

        if source_batting != matchup_batting:
            raise ValueError(
                "Batter-bowler aggregation does not reconcile"
            )

        # ---------------------------------------------------------
        # 8. Bowling reconciliation
        # ---------------------------------------------------------
        source_bowling = con.execute("""
            SELECT
                SUM(bowlruns),
                SUM(is_legal_delivery::INTEGER),
                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                )
            FROM IPL_ANALYTICAL_DELIVERIES
        """).fetchone()

        opposition_bowling = con.execute("""
            SELECT
                SUM(runs_conceded),
                SUM(legal_balls),
                SUM(credited_wickets)
            FROM PLAYER_SEASON_OPPOSITION_BOWLING
        """).fetchone()

        matchup_bowling = con.execute("""
            SELECT
                SUM(bowler_runs_conceded),
                SUM(legal_balls),
                SUM(bowler_credited_dismissals)
            FROM BATTER_BOWLER_MATCHUPS
        """).fetchone()

        print("\nBOWLING RECONCILIATION")
        print("Source:             ", source_bowling)
        print("Opposition profile: ", opposition_bowling)
        print("Matchup profile:    ", matchup_bowling)

        if source_bowling != opposition_bowling:
            raise ValueError(
                "Bowling opposition aggregation does not reconcile"
            )

        if source_bowling != matchup_bowling:
            raise ValueError(
                "Bowling matchup aggregation does not reconcile"
            )

        # ---------------------------------------------------------
        # 9. Dismissal reconciliation
        # ---------------------------------------------------------

        # Source:
        # 1. All actual dismissals
        # 2. Bowler-credited wickets
        # 3. Dismissals of the recorded striker
        source_dismissals = con.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE is_wicket
                ),

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                ),

                COUNT(*) FILTER (
                    WHERE is_wicket
                      AND dismissed_player_id = p_bat
                )

            FROM IPL_ANALYTICAL_DELIVERIES
        """).fetchone()

        # Actual dismissed-player aggregation
        player_dismissals = con.execute("""
            SELECT
                SUM(total_dismissals),
                SUM(bowler_credited_dismissals),
                SUM(non_bowler_credited_dismissals)
            FROM PLAYER_SEASON_OPPOSITION_DISMISSALS
        """).fetchone()

        # Striker-level opposition aggregation
        striker_dismissals = con.execute("""
            SELECT
                SUM(striker_dismissals),
                SUM(bowler_credited_dismissals)
            FROM PLAYER_SEASON_OPPOSITION_BATTING
        """).fetchone()

        # Striker-level matchup aggregation
        matchup_dismissals = con.execute("""
            SELECT
                SUM(striker_dismissals),
                SUM(bowler_credited_dismissals)
            FROM BATTER_BOWLER_MATCHUPS
        """).fetchone()

        print("\nDISMISSAL RECONCILIATION")
        print(
            "Source (all, credited, striker): ",
            source_dismissals
        )
        print(
            "Actual dismissed-player profile: ",
            player_dismissals
        )
        print(
            "Striker opposition profile:      ",
            striker_dismissals
        )
        print(
            "Striker matchup profile:         ",
            matchup_dismissals
        )

        expected_player_dismissals = (
            source_dismissals[0],
            source_dismissals[1],
            source_dismissals[0] - source_dismissals[1],
        )

        if player_dismissals != expected_player_dismissals:
            raise ValueError(
                "Actual dismissed-player aggregation does not reconcile"
            )

        expected_striker_dismissals = (
            source_dismissals[2],
            source_dismissals[1],
        )

        if striker_dismissals != expected_striker_dismissals:
            raise ValueError(
                "Striker opposition aggregation does not reconcile"
            )

        if matchup_dismissals != expected_striker_dismissals:
            raise ValueError(
                "Striker matchup aggregation does not reconcile"
            )

        # ---------------------------------------------------------
        # 10. Non-striker dismissal diagnostic
        # ---------------------------------------------------------
        non_striker_dismissals = con.execute("""
            SELECT
                year,
                dismissal,
                COUNT(*) AS dismissal_count

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE is_wicket
              AND dismissed_player_id IS DISTINCT FROM p_bat

            GROUP BY
                year,
                dismissal

            ORDER BY
                year,
                dismissal
        """).fetchdf()

        print("\nNON-STRIKER DISMISSAL SUMMARY")

        if non_striker_dismissals.empty:
            print("No non-striker dismissals found.")
        else:
            print(
                non_striker_dismissals.to_string(index=False)
            )

        # ---------------------------------------------------------
        # 11. Matchup exposure diagnostics
        # ---------------------------------------------------------
        exposure = con.execute("""
            SELECT
                COUNT(*) AS total_matchups,

                COUNT(*) FILTER (
                    WHERE balls_faced < 6
                ) AS matchups_below_6_balls,

                COUNT(*) FILTER (
                    WHERE balls_faced < 12
                ) AS matchups_below_12_balls,

                COUNT(*) FILTER (
                    WHERE balls_faced >= 24
                ) AS matchups_at_least_24_balls,

                MAX(balls_faced) AS maximum_balls_faced

            FROM BATTER_BOWLER_MATCHUPS
        """).fetchone()

        print("\nMATCHUP EXPOSURE")

        print(
            "Total, <6 balls, <12 balls, >=24 balls, maximum:"
        )
        print(exposure)

        # ---------------------------------------------------------
        # 12. Player-team consistency diagnostic
        # ---------------------------------------------------------
        team_changes = con.execute("""
            SELECT
                'BATTER' AS role,
                season,
                player_id,
                player_name,
                COUNT(DISTINCT player_team) AS teams

            FROM PLAYER_SEASON_OPPOSITION_BATTING

            GROUP BY
                season,
                player_id,
                player_name

            HAVING COUNT(DISTINCT player_team) > 1

            UNION ALL

            SELECT
                'BOWLER' AS role,
                season,
                player_id,
                player_name,
                COUNT(DISTINCT player_team) AS teams

            FROM PLAYER_SEASON_OPPOSITION_BOWLING

            GROUP BY
                season,
                player_id,
                player_name

            HAVING COUNT(DISTINCT player_team) > 1
        """).fetchdf()

        print("\nPLAYER-TEAM CONSISTENCY")

        print(
            "Players associated with multiple teams:",
            len(team_changes)
        )

        if not team_changes.empty:
            print(
                team_changes.to_string(index=False)
            )

        # ---------------------------------------------------------
        # 13. Final validation status
        # ---------------------------------------------------------
        print("\nPASS: Opposition and matchup analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    build_opposition_matchup_analysis()

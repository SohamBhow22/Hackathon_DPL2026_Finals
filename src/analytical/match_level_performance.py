
from pathlib import Path

import duckdb
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/match_level_performance")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 75)
    print("MATCH-LEVEL PLAYER PERFORMANCE")
    print("=" * 75)

    con = duckdb.connect(DB_PATH)

    try:
        # ---------------------------------------------------------
        # 1. Infer observed batting position within each innings
        # ---------------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TEMP TABLE PLAYER_INNINGS_POSITION AS

            WITH first_appearance AS (
                SELECT
                    year AS season,
                    p_match,
                    inns,
                    p_bat AS player_id,
                    bat AS player_name,
                    team_bat AS player_team,
                    MIN(ball_id) AS first_ball_id

                FROM IPL_ANALYTICAL_DELIVERIES

                WHERE p_bat IS NOT NULL

                GROUP BY
                    year,
                    p_match,
                    inns,
                    p_bat,
                    bat,
                    team_bat
            ),

            ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY season, p_match, inns
                        ORDER BY first_ball_id, player_id
                    ) AS observed_position

                FROM first_appearance
            )

            SELECT
                *,
                CASE
                    WHEN observed_position <= 3 THEN 'Top order'
                    WHEN observed_position <= 6 THEN 'Middle order'
                    ELSE 'Lower order'
                END AS batting_position_group

            FROM ranked
        """)

        # ---------------------------------------------------------
        # 2. Batter performance by match and phase
        # ---------------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE BATTER_MATCH_PHASE_PERFORMANCE AS

            SELECT
                d.year AS season,
                d.p_match AS match_id,
                d.p_bat AS player_id,
                d.bat AS player_name,
                d.team_bat AS player_team,
                d.team_bowl AS opposition,
                d.match_phase AS context_value,

                COUNT(*) AS delivery_records,
                SUM(d.batruns) AS batting_runs,
                SUM(d.ballfaced) AS balls_faced,

                COUNT(DISTINCT d.inns) AS innings,

                CASE
                    WHEN SUM(d.ballfaced) > 0
                    THEN
                        100.0 * SUM(d.batruns)
                        / SUM(d.ballfaced)
                    ELSE NULL
                END AS scoring_rate_per_100_balls

            FROM IPL_ANALYTICAL_DELIVERIES d

            WHERE d.p_bat IS NOT NULL

            GROUP BY
                d.year,
                d.p_match,
                d.p_bat,
                d.bat,
                d.team_bat,
                d.team_bowl,
                d.match_phase

            HAVING SUM(d.ballfaced) > 0
        """)

        # ---------------------------------------------------------
        # 3. Batter performance by match and observed position
        # ---------------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE BATTER_MATCH_POSITION_PERFORMANCE AS

            SELECT
                d.year AS season,
                d.p_match AS match_id,
                d.p_bat AS player_id,
                d.bat AS player_name,
                d.team_bat AS player_team,
                d.team_bowl AS opposition,
                p.batting_position_group AS context_value,

                COUNT(*) AS delivery_records,
                SUM(d.batruns) AS batting_runs,
                SUM(d.ballfaced) AS balls_faced,

                COUNT(DISTINCT d.inns) AS innings,

                CASE
                    WHEN SUM(d.ballfaced) > 0
                    THEN
                        100.0 * SUM(d.batruns)
                        / SUM(d.ballfaced)
                    ELSE NULL
                END AS scoring_rate_per_100_balls

            FROM IPL_ANALYTICAL_DELIVERIES d

            INNER JOIN PLAYER_INNINGS_POSITION p
                ON d.year = p.season
                AND d.p_match = p.p_match
                AND d.inns = p.inns
                AND d.p_bat = p.player_id

            WHERE d.p_bat IS NOT NULL

            GROUP BY
                d.year,
                d.p_match,
                d.p_bat,
                d.bat,
                d.team_bat,
                d.team_bowl,
                p.batting_position_group

            HAVING SUM(d.ballfaced) > 0
        """)

        # ---------------------------------------------------------
        # 4. Bowler performance by match and phase
        # ---------------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE BOWLER_MATCH_PHASE_PERFORMANCE AS

            SELECT
                year AS season,
                p_match AS match_id,
                p_bowl AS player_id,
                bowl AS player_name,
                team_bowl AS player_team,
                team_bat AS opposition,
                match_phase AS context_value,

                COUNT(*) AS delivery_records,

                SUM(
                    CASE
                        WHEN is_legal_delivery THEN 1
                        ELSE 0
                    END
                ) AS legal_balls,

                SUM(calculated_bowler_runs) AS runs_conceded,

                SUM(
                    CASE
                        WHEN is_bowler_credited_wicket THEN 1
                        ELSE 0
                    END
                ) AS credited_wickets,

                CASE
                    WHEN SUM(
                        CASE
                            WHEN is_legal_delivery THEN 1
                            ELSE 0
                        END
                    ) > 0
                    THEN
                        6.0 * SUM(calculated_bowler_runs)
                        /
                        SUM(
                            CASE
                                WHEN is_legal_delivery THEN 1
                                ELSE 0
                            END
                        )
                    ELSE NULL
                END AS economy_rate,

                CASE
                    WHEN SUM(
                        CASE
                            WHEN is_legal_delivery THEN 1
                            ELSE 0
                        END
                    ) > 0
                    THEN
                        100.0 * SUM(
                            CASE
                                WHEN is_bowler_credited_wicket THEN 1
                                ELSE 0
                            END
                        )
                        /
                        SUM(
                            CASE
                                WHEN is_legal_delivery THEN 1
                                ELSE 0
                            END
                        )
                    ELSE NULL
                END AS wickets_per_100_balls

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE p_bowl IS NOT NULL

            GROUP BY
                year,
                p_match,
                p_bowl,
                bowl,
                team_bowl,
                team_bat,
                match_phase

            HAVING SUM(
                CASE
                    WHEN is_legal_delivery THEN 1
                    ELSE 0
                END
            ) > 0
        """)

        # ---------------------------------------------------------
        # 5. Load results for validation and export
        # ---------------------------------------------------------

        tables = {
            "batter_match_phase": "BATTER_MATCH_PHASE_PERFORMANCE",
            "batter_match_position": "BATTER_MATCH_POSITION_PERFORMANCE",
            "bowler_match_phase": "BOWLER_MATCH_PHASE_PERFORMANCE",
        }

        frames = {}

        for filename, table_name in tables.items():

            df = con.execute(
                f"SELECT * FROM {table_name}"
            ).fetchdf()

            frames[filename] = df

            df.to_csv(
                OUTPUT_DIR / f"{filename}.csv",
                index=False,
            )

            print(f"\n{table_name}")
            print(f"Records: {len(df):,}")
            print(f"Players: {df['player_id'].nunique():,}")
            print(f"Matches: {df['match_id'].nunique():,}")

        # ---------------------------------------------------------
        # 6. Validate match-level keys
        # ---------------------------------------------------------

        key_definitions = {
            "batter_match_phase": [
                "season", "match_id", "player_id", "context_value"
            ],
            "batter_match_position": [
                "season", "match_id", "player_id", "context_value"
            ],
            "bowler_match_phase": [
                "season", "match_id", "player_id", "context_value"
            ],
        }

        for name, df in frames.items():

            keys = key_definitions[name]

            if df[keys].isna().any().any():
                raise ValueError(
                    f"Missing key values in {name}"
                )

            if df.duplicated(keys).any():
                raise ValueError(
                    f"Duplicate match-level keys in {name}"
                )

        # ---------------------------------------------------------
        # 7. Basic metric validation
        # ---------------------------------------------------------

        for name in [
            "batter_match_phase",
            "batter_match_position",
        ]:

            df = frames[name]

            if (df["balls_faced"] <= 0).any():
                raise ValueError(
                    f"Non-positive batting exposure in {name}"
                )

            if (df["batting_runs"] < 0).any():
                raise ValueError(
                    f"Negative batting runs in {name}"
                )

        bowlers = frames["bowler_match_phase"]

        if (bowlers["legal_balls"] <= 0).any():
            raise ValueError(
                "Non-positive bowling exposure detected."
            )

        if (bowlers["runs_conceded"] < 0).any():
            raise ValueError(
                "Negative bowler runs detected."
            )

        if (bowlers["credited_wickets"] < 0).any():
            raise ValueError(
                "Negative credited wickets detected."
            )

        # ---------------------------------------------------------
        # 8. Reconcile match-level totals to source
        # ---------------------------------------------------------

        source_batting = con.execute("""
            SELECT
                year AS season,
                SUM(batruns) AS runs,
                SUM(ballfaced) AS balls
            FROM IPL_ANALYTICAL_DELIVERIES
            WHERE p_bat IS NOT NULL
            GROUP BY year
            ORDER BY year
        """).fetchdf()

        match_batting = con.execute("""
            SELECT
                season,
                SUM(batting_runs) AS runs,
                SUM(balls_faced) AS balls
            FROM BATTER_MATCH_PHASE_PERFORMANCE
            GROUP BY season
            ORDER BY season
        """).fetchdf()

        source_bowling = con.execute("""
            SELECT
                year AS season,
                SUM(calculated_bowler_runs) AS runs,
                SUM(
                    CASE
                        WHEN is_legal_delivery THEN 1
                        ELSE 0
                    END
                ) AS legal_balls,
                SUM(
                    CASE
                        WHEN is_bowler_credited_wicket THEN 1
                        ELSE 0
                    END
                ) AS wickets
            FROM IPL_ANALYTICAL_DELIVERIES
            WHERE p_bowl IS NOT NULL
            GROUP BY year
            ORDER BY year
        """).fetchdf()

        match_bowling = con.execute("""
            SELECT
                season,
                SUM(runs_conceded) AS runs,
                SUM(legal_balls) AS legal_balls,
                SUM(credited_wickets) AS wickets
            FROM BOWLER_MATCH_PHASE_PERFORMANCE
            GROUP BY season
            ORDER BY season
        """).fetchdf()

        pd.testing.assert_frame_equal(
            source_batting,
            match_batting,
            check_dtype=False,
        )

        pd.testing.assert_frame_equal(
            source_bowling,
            match_bowling,
            check_dtype=False,
        )

        print("\nRECONCILIATION")
        print("Batting runs and balls: PASS")
        print("Bowling runs, legal balls and wickets: PASS")

        print("\nEXPORTED FILES")
        for filename in tables:
            print(OUTPUT_DIR / f"{filename}.csv")

        print("\nPASS: Match-level performance tables validated.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

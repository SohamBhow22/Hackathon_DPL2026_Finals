
from pathlib import Path

import duckdb


DB_PATH = Path("data/dpl.duckdb")



def build_phase_batting_profile(con: duckdb.DuckDBPyConnection) -> None:
    """
    Aggregate batting performance by player, season and match phase.

    Dismissals are attributed to the dismissed player, not automatically
    to the striker. Phase-specific dismissals are reported separately;
    they are not used to calculate phase batting averages.

    PHASE DEFINITIONS

    Match phases are defined using legal deliveries completed before
    the current delivery:

    - Powerplay: 0–35 legal deliveries completed.
    - Middle: 36–89 legal deliveries completed.
    - Death: 90 or more legal deliveries completed.

    These are fixed thresholds based on conventional 20-over T20
    innings boundaries.

    They are not dynamically adjusted for shortened innings.
    Consequently, shortened innings may have a limited or absent
    Death phase.
    """

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_PHASE_BATTING AS

        WITH batting AS (
            SELECT
                year AS season,
                match_phase,
                p_bat AS player_id,
                bat AS player_name,

                COUNT(DISTINCT p_match) AS matches,

                COUNT(DISTINCT CONCAT(
                    CAST(p_match AS VARCHAR), '|',
                    CAST(inns AS VARCHAR)
                )) AS innings,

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

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE match_phase IS NOT NULL

            GROUP BY
                year,
                match_phase,
                p_bat,
                bat
        ),

        dismissals AS (
            SELECT
                year AS season,
                match_phase,
                dismissed_player_id AS player_id,

                SUM(
                    CASE WHEN is_wicket THEN 1 ELSE 0 END
                ) AS dismissals_in_phase

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE match_phase IS NOT NULL
              AND dismissed_player_id IS NOT NULL

            GROUP BY
                year,
                match_phase,
                dismissed_player_id
        )

        SELECT
            b.season,
            b.match_phase,
            b.player_id,
            b.player_name,

            b.matches,
            b.innings,
            b.batting_runs,
            b.balls_faced,

            COALESCE(d.dismissals_in_phase, 0)
                AS dismissals_in_phase,

            b.fours,
            b.sixes,
            b.dot_balls,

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
                    (b.fours + b.sixes) * 100.0
                    / b.balls_faced, 2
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

        FROM batting b

        LEFT JOIN dismissals d
            ON b.season = d.season
           AND b.match_phase = d.match_phase
           AND b.player_id = d.player_id
    """)


def build_phase_bowling_profile(con: duckdb.DuckDBPyConnection) -> None:
    """
    Aggregate bowling performance by player, season and match phase.
    """

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_PHASE_BOWLING AS

        SELECT
            year AS season,
            match_phase,
            p_bowl AS player_id,
            bowl AS player_name,

            COUNT(DISTINCT p_match) AS matches,

            COUNT(DISTINCT CONCAT(
                CAST(p_match AS VARCHAR), '|',
                CAST(inns AS VARCHAR)
            )) AS innings,

            SUM(
                CASE
                    WHEN is_legal_delivery THEN 1
                    ELSE 0
                END
            ) AS legal_balls,

            SUM(COALESCE(calculated_bowler_runs, 0)) AS runs_conceded,

            SUM(
                CASE
                    WHEN is_bowler_credited_wicket
                    THEN 1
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
            ) AS dot_balls,

            SUM(
                CASE WHEN wide > 0 THEN 1 ELSE 0 END
            ) AS wides,

            SUM(
                CASE WHEN noball > 0 THEN 1 ELSE 0 END
            ) AS no_balls

        FROM IPL_ANALYTICAL_DELIVERIES

        WHERE match_phase IS NOT NULL

        GROUP BY
            year,
            match_phase,
            p_bowl,
            bowl
    """)

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_PHASE_BOWLING AS

        SELECT
            *,

            CASE
                WHEN legal_balls > 0
                THEN ROUND(
                    runs_conceded * 6.0 / legal_balls, 2
                )
                ELSE NULL
            END AS economy_rate,

            CASE
                WHEN credited_wickets > 0
                THEN ROUND(
                    legal_balls * 1.0 / credited_wickets, 2
                )
                ELSE NULL
            END AS bowling_strike_rate,

            CASE
                WHEN credited_wickets > 0
                THEN ROUND(
                    runs_conceded * 1.0 / credited_wickets, 2
                )
                ELSE NULL
            END AS bowling_average,

            CASE
                WHEN legal_balls > 0
                THEN ROUND(
                    dot_balls * 100.0 / legal_balls, 2
                )
                ELSE NULL
            END AS dot_ball_pct

        FROM PLAYER_SEASON_PHASE_BOWLING
    """)



def build_batting_position_profile(con: duckdb.DuckDBPyConnection) -> None:
    """
    Infer batting position from the order in which each player first
    appears as striker in an innings.

    This is observed striker-entry order, not official scorecard order.

    Position-attributed dismissals include only dismissals where the
    dismissed player was the striker. Non-striker dismissals remain
    included in the overall batting profile, but are not assigned to
    an inferred batting position.
    """

    con.execute("""
        CREATE OR REPLACE TABLE PLAYER_SEASON_BATTING_POSITION AS

        WITH first_striker_appearance AS (
            SELECT
                year AS season,
                p_match,
                inns,
                p_bat AS player_id,
                bat AS player_name,

                MIN(over) AS first_over,

                MIN(
                    CASE
                        WHEN over = (
                            SELECT MIN(x.over)
                            FROM IPL_ANALYTICAL_DELIVERIES x
                            WHERE x.p_match = d.p_match
                              AND x.inns = d.inns
                              AND x.p_bat = d.p_bat
                        )
                        THEN ball
                    END
                ) AS first_ball

            FROM IPL_ANALYTICAL_DELIVERIES d

            GROUP BY
                year,
                p_match,
                inns,
                p_bat,
                bat
        ),

        ranked_positions AS (
            SELECT
                *,

                ROW_NUMBER() OVER (
                    PARTITION BY p_match, inns
                    ORDER BY first_over, first_ball, player_id
                ) AS observed_striker_order

            FROM first_striker_appearance
        ),

        position_deliveries AS (
            SELECT
                r.season,
                r.p_match,
                r.inns,
                r.player_id,
                r.player_name,
                r.observed_striker_order,

                CASE
                    WHEN r.observed_striker_order <= 3
                    THEN 'Top order'

                    WHEN r.observed_striker_order <= 6
                    THEN 'Middle order'

                    ELSE 'Lower order'
                END AS observed_striker_order_group,

                d.batruns,
                d.ballfaced,
                d.score

            FROM ranked_positions r

            INNER JOIN IPL_ANALYTICAL_DELIVERIES d
                ON r.p_match = d.p_match
               AND r.inns = d.inns
               AND r.player_id = d.p_bat
        ),

        dismissal_by_innings AS (
            SELECT
                year AS season,
                p_match,
                inns,
                dismissed_player_id AS player_id,

                SUM(
                    CASE WHEN is_wicket THEN 1 ELSE 0 END
                ) AS dismissals

            FROM IPL_ANALYTICAL_DELIVERIES

            WHERE dismissed_player_id IS NOT NULL

              -- Only attribute dismissals to a position when
              -- the dismissed player was the striker.
              AND p_bat = dismissed_player_id

            GROUP BY
                year,
                p_match,
                inns,
                dismissed_player_id
        ),

        position_summary AS (
            SELECT
                season,
                player_id,
                player_name,
                observed_striker_order,
                observed_striker_order_group,

                COUNT(DISTINCT CONCAT(
                    CAST(p_match AS VARCHAR), '|',
                    CAST(inns AS VARCHAR)
                )) AS innings,

                COUNT(DISTINCT p_match) AS matches,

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
                         AND COALESCE(score, 0) = 0
                        THEN 1
                        ELSE 0
                    END
                ) AS dot_balls

            FROM position_deliveries

            GROUP BY
                season,
                player_id,
                player_name,
                observed_striker_order,
                observed_striker_order_group
        ),

        dismissal_summary AS (
            SELECT
                r.season,
                r.player_id,
                r.observed_striker_order,

                SUM(COALESCE(d.dismissals, 0)) AS dismissals

            FROM (
                SELECT DISTINCT
                    season,
                    p_match,
                    inns,
                    player_id,
                    observed_striker_order
                FROM ranked_positions
            ) r

            LEFT JOIN dismissal_by_innings d
                ON r.season = d.season
               AND r.p_match = d.p_match
               AND r.inns = d.inns
               AND r.player_id = d.player_id

            GROUP BY
                r.season,
                r.player_id,
                r.observed_striker_order
        )

        SELECT
            p.*,

            COALESCE(d.dismissals, 0) AS dismissals,

            CASE
                WHEN p.balls_faced > 0
                THEN ROUND(
                    p.batting_runs * 100.0 / p.balls_faced, 2
                )
                ELSE NULL
            END AS strike_rate,

            CASE
                WHEN COALESCE(d.dismissals, 0) > 0
                THEN ROUND(
                    p.batting_runs * 1.0 / d.dismissals, 2
                )
                ELSE NULL
            END AS batting_average,

            CASE
                WHEN p.balls_faced > 0
                THEN ROUND(
                    (p.fours + p.sixes) * 100.0
                    / p.balls_faced, 2
                )
                ELSE NULL
            END AS boundary_frequency_pct,

            CASE
                WHEN p.balls_faced > 0
                THEN ROUND(
                    p.dot_balls * 100.0 / p.balls_faced, 2
                )
                ELSE NULL
            END AS dot_ball_pct

        FROM position_summary p

        LEFT JOIN dismissal_summary d
            ON p.season = d.season
           AND p.player_id = d.player_id
           AND p.observed_striker_order =
               d.observed_striker_order
    """)


def validate_contextual_profiles(
    con: duckdb.DuckDBPyConnection
) -> None:
    """
    Validate table populations, unique keys and aggregate reconciliation.
    """

    phase_batting_rows = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BATTING
    """).fetchone()[0]

    phase_bowling_rows = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BOWLING
    """).fetchone()[0]

    position_rows = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_BATTING_POSITION
    """).fetchone()[0]

    phase_batting_duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT season, match_phase, player_id
            FROM PLAYER_SEASON_PHASE_BATTING
            GROUP BY season, match_phase, player_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    phase_bowling_duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT season, match_phase, player_id
            FROM PLAYER_SEASON_PHASE_BOWLING
            GROUP BY season, match_phase, player_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    position_duplicates = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                season,
                player_id,
                observed_striker_order
            FROM PLAYER_SEASON_BATTING_POSITION
            GROUP BY
                season,
                player_id,
                observed_striker_order
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    
    null_batting_players = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BATTING
        WHERE player_id IS NULL
    """).fetchone()[0]

    null_bowling_players = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BOWLING
        WHERE player_id IS NULL
    """).fetchone()[0]

    invalid_batting_metrics = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BATTING
        WHERE batting_runs < 0
        OR balls_faced < 0
        OR dot_balls > balls_faced
        OR fours < 0
        OR sixes < 0
    """).fetchone()[0]

    invalid_bowling_metrics = con.execute("""
        SELECT COUNT(*)
        FROM PLAYER_SEASON_PHASE_BOWLING
        WHERE runs_conceded < 0
        OR legal_balls < 0
        OR credited_wickets < 0
        OR dot_balls > legal_balls
    """).fetchone()[0]


    # Validate season coverage in both directions.
    # This catches seasons missing from either the overall or phase profile.

    batting_season_coverage_failures = con.execute("""
        SELECT COUNT(*)
        FROM (
            (
                SELECT DISTINCT season
                FROM PLAYER_SEASON_BATTING_PROFILE

                EXCEPT

                SELECT DISTINCT season
                FROM PLAYER_SEASON_PHASE_BATTING
            )

            UNION ALL

            (
                SELECT DISTINCT season
                FROM PLAYER_SEASON_PHASE_BATTING

                EXCEPT

                SELECT DISTINCT season
                FROM PLAYER_SEASON_BATTING_PROFILE
            )
        )
    """).fetchone()[0]

    bowling_season_coverage_failures = con.execute("""
        SELECT COUNT(*)
        FROM (
            (
                SELECT DISTINCT season
                FROM PLAYER_SEASON_BOWLING_PROFILE

                EXCEPT

                SELECT DISTINCT season
                FROM PLAYER_SEASON_PHASE_BOWLING
            )

            UNION ALL

            (
                SELECT DISTINCT season
                FROM PLAYER_SEASON_PHASE_BOWLING

                EXCEPT

                SELECT DISTINCT season
                FROM PLAYER_SEASON_BOWLING_PROFILE
            )
        )
    """).fetchone()[0]

    print(
        "Batting season coverage failures:",
        batting_season_coverage_failures
    )

    print(
        "Bowling season coverage failures:",
        bowling_season_coverage_failures
    )

    if (
        batting_season_coverage_failures
        or bowling_season_coverage_failures
    ):
        raise ValueError(
            "Season coverage mismatch between overall and phase profiles."
        )

    print("Invalid batting metrics:", invalid_batting_metrics)
    print("Invalid bowling metrics:", invalid_bowling_metrics)

    if invalid_batting_metrics or invalid_bowling_metrics:
        raise ValueError("Invalid contextual performance metrics found.")

    print("Null batting player IDs:", null_batting_players)
    print("Null bowling player IDs:", null_bowling_players)

    if null_batting_players or null_bowling_players:
        raise ValueError("Null player identifiers found.")

    print("\nCONTEXTUAL PROFILE VALIDATION")
    print("--------------------------------")
    print(f"Phase batting rows: {phase_batting_rows}")
    print(f"Phase bowling rows: {phase_bowling_rows}")
    print(f"Batting position rows: {position_rows}")

    print(
        "Duplicate phase batting keys:",
        phase_batting_duplicates
    )
    print(
        "Duplicate phase bowling keys:",
        phase_bowling_duplicates
    )
    print(
        "Duplicate batting position keys:",
        position_duplicates
    )

    if min(
        phase_batting_rows,
        phase_bowling_rows,
        position_rows
    ) == 0:
        raise ValueError("One or more contextual profile tables are empty.")

    if any([
        phase_batting_duplicates,
        phase_bowling_duplicates,
        position_duplicates
    ]):
        raise ValueError("Duplicate contextual profile keys detected.")

    # Batting phase totals must reconcile with the overall batting profile.
    batting_reconciliation = con.execute("""
        WITH phase_totals AS (
            SELECT
                season,
                SUM(batting_runs) AS runs,
                SUM(balls_faced) AS balls
            FROM PLAYER_SEASON_PHASE_BATTING
            GROUP BY season
        ),
        overall_totals AS (
            SELECT
                season,
                SUM(batting_runs) AS runs,
                SUM(balls_faced) AS balls
            FROM PLAYER_SEASON_BATTING_PROFILE
            GROUP BY season
        )
        SELECT COUNT(*)
        FROM phase_totals p
        INNER JOIN overall_totals o USING (season)
        WHERE p.runs <> o.runs
           OR p.balls <> o.balls
    """).fetchone()[0]

    # Bowling phase totals must reconcile with the overall bowling profile.
    bowling_reconciliation = con.execute("""
        WITH phase_totals AS (
            SELECT
                season,
                SUM(legal_balls) AS balls,
                SUM(runs_conceded) AS runs,
                SUM(credited_wickets) AS wickets
            FROM PLAYER_SEASON_PHASE_BOWLING
            GROUP BY season
        ),
        overall_totals AS (
            SELECT
                season,
                SUM(legal_balls_bowled) AS balls,
                SUM(bowling_runs_conceded) AS runs,
                SUM(credited_wickets) AS wickets
            FROM PLAYER_SEASON_BOWLING_PROFILE
            GROUP BY season
        )
        SELECT COUNT(*)
        FROM phase_totals p
        INNER JOIN overall_totals o USING (season)
        WHERE p.balls <> o.balls
           OR p.runs <> o.runs
           OR p.wickets <> o.wickets
    """).fetchone()[0]

    print(
        "Batting phase reconciliation failures:",
        batting_reconciliation
    )
    print(
        "Bowling phase reconciliation failures:",
        bowling_reconciliation
    )

    if batting_reconciliation or bowling_reconciliation:
        raise ValueError("Phase totals do not reconcile with overall profiles.")

    print("\nPASS: Contextual profiles passed validation.")


def print_summaries(con: duckdb.DuckDBPyConnection) -> None:
    print("\nBATTING BY PHASE")
    print("-----------------")

    print(con.execute("""
        SELECT
            season,
            match_phase,
            COUNT(*) AS player_phase_records,
            SUM(batting_runs) AS runs,
            SUM(balls_faced) AS balls_faced,

            ROUND(
                SUM(batting_runs) * 100.0
                / NULLIF(SUM(balls_faced), 0), 2
            ) AS aggregate_strike_rate,

            ROUND(
                SUM(dot_balls) * 100.0
                / NULLIF(SUM(balls_faced), 0), 2
            ) AS dot_ball_pct

        FROM PLAYER_SEASON_PHASE_BATTING

        GROUP BY season, match_phase

        ORDER BY
            season,
            CASE match_phase
                WHEN 'Powerplay' THEN 1
                WHEN 'Middle' THEN 2
                WHEN 'Death' THEN 3
                ELSE 4
            END
    """).df().to_string(index=False))

    print("\nBOWLING BY PHASE")
    print("-----------------")

    print(con.execute("""
        SELECT
            season,
            match_phase,
            COUNT(*) AS player_phase_records,
            SUM(legal_balls) AS legal_balls,
            SUM(runs_conceded) AS runs_conceded,
            SUM(credited_wickets) AS wickets,

            ROUND(
                SUM(runs_conceded) * 6.0
                / NULLIF(SUM(legal_balls), 0), 2
            ) AS aggregate_economy

        FROM PLAYER_SEASON_PHASE_BOWLING

        GROUP BY season, match_phase

        ORDER BY
            season,
            CASE match_phase
                WHEN 'Powerplay' THEN 1
                WHEN 'Middle' THEN 2
                WHEN 'Death' THEN 3
                ELSE 4
            END
    """).df().to_string(index=False))

    print("\nBATTING POSITION SUMMARY")
    print("-------------------------")

    print(con.execute("""
        SELECT
            season,
            observed_striker_order_group,
            COUNT(DISTINCT player_id) AS players,
            SUM(innings) AS innings,
            SUM(batting_runs) AS runs,
            SUM(balls_faced) AS balls_faced,

            ROUND(
                SUM(batting_runs) * 100.0
                / NULLIF(SUM(balls_faced), 0), 2
            ) AS aggregate_strike_rate

        FROM PLAYER_SEASON_BATTING_POSITION

        GROUP BY season, observed_striker_order_group

        ORDER BY
            season,
            CASE observed_striker_order_group
                WHEN 'Top order' THEN 1
                WHEN 'Middle order' THEN 2
                WHEN 'Lower order' THEN 3
                ELSE 4
            END
    """).df().to_string(index=False))


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        print("Building phase-wise batting profile...")
        build_phase_batting_profile(con)

        print("Building phase-wise bowling profile...")
        build_phase_bowling_profile(con)

        print("Building batting-position profile...")
        build_batting_position_profile(con)

        validate_contextual_profiles(con)
        print_summaries(con)

        print("\nCreated tables:")
        print("- PLAYER_SEASON_PHASE_BATTING")
        print("- PLAYER_SEASON_PHASE_BOWLING")
        print("- PLAYER_SEASON_BATTING_POSITION")

    finally:
        con.close()


if __name__ == "__main__":
    main()

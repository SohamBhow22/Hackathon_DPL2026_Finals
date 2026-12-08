
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def build_match_validation():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # --------------------------------------------------
        # 1. DELIVERY-LEVEL REVISION EVENTS
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE MATCH_REVISION_EVENTS AS

            WITH delivery_history AS (

                SELECT
                    p_match,
                    inns,
                    over,
                    ball,
                    ball_id,
                    max_balls,
                    target,

                    LAG(max_balls) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                    ) AS previous_max_balls,

                    LAG(target) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                    ) AS previous_target

                FROM SCORING_IPL_DELIVERIES

            )

            SELECT
                p_match,
                inns,
                over,
                ball,
                ball_id,

                'MAX_BALLS' AS revision_type,
                previous_max_balls AS previous_value,
                max_balls AS new_value

            FROM delivery_history

            WHERE max_balls IS DISTINCT FROM previous_max_balls
              AND previous_max_balls IS NOT NULL

            UNION ALL

            SELECT
                p_match,
                inns,
                over,
                ball,
                ball_id,

                'TARGET' AS revision_type,
                previous_target AS previous_value,
                target AS new_value

            FROM delivery_history

            WHERE target IS DISTINCT FROM previous_target
              AND previous_target IS NOT NULL

        """)

        # --------------------------------------------------
        # 2. BUILD INNINGS-LEVEL QUALITY TABLE
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE MATCH_INNINGS_QUALITY AS

            WITH innings_summary AS (

                SELECT

                    p_match,
                    inns,

                    MIN(year) AS season,
                    MIN(date) AS match_date,

                    MIN(team_bat) AS batting_team,
                    MIN(team_bowl) AS bowling_team,

                    COUNT(DISTINCT team_bat) AS batting_team_count,
                    COUNT(DISTINCT team_bowl) AS bowling_team_count,

                    COUNT(*) AS delivery_records,

                    MIN(max_balls) AS minimum_max_balls,
                    MAX(max_balls) AS maximum_max_balls,

                    COUNT(DISTINCT max_balls)
                        AS distinct_max_balls_values,

                    COUNT(DISTINCT target)
                        AS distinct_target_values,

                    COUNT(target) AS target_records,
                    MIN(target) AS minimum_target,
                    MAX(target) AS maximum_target,

                    MAX(score) AS terminal_runs,
                    MAX(inns_wkts) AS terminal_wickets,

                    MAX(inns_balls)
                        AS source_terminal_legal_balls,

                    COUNT(*) FILTER (
                        WHERE is_legal_delivery
                    ) AS reconstructed_legal_balls,

                    MAX(NULLIF(TRIM(CAST(winner AS VARCHAR)), '-'))
                        AS recorded_winner

                FROM SCORING_IPL_DELIVERIES

                GROUP BY p_match, inns

            ),

            match_summary AS (

                SELECT

                    p_match,

                    COUNT(DISTINCT inns)
                        AS represented_innings,

                    MAX(NULLIF(TRIM(CAST(winner AS VARCHAR)), '-'))
                        AS recorded_winner

                FROM SCORING_IPL_DELIVERIES

                GROUP BY p_match

            ),

            revision_summary AS (

                SELECT

                    p_match,
                    inns,

                    COUNT(*) FILTER (
                        WHERE revision_type = 'MAX_BALLS'
                    ) AS max_balls_revision_count,

                    COUNT(*) FILTER (
                        WHERE revision_type = 'TARGET'
                    ) AS target_revision_count

                FROM MATCH_REVISION_EVENTS

                GROUP BY p_match, inns

            )

            SELECT

                i.*,

                m.represented_innings,
                i.batting_team_count,
                i.bowling_team_count,

                COALESCE(r.max_balls_revision_count, 0)
                    AS max_balls_revision_count,

                COALESCE(r.target_revision_count, 0)
                    AS target_revision_count,

                -- Match representation

                m.represented_innings = 2
                    AS is_complete_match_representation,

                -- Innings duration

                (
                    i.minimum_max_balls = i.maximum_max_balls
                    AND i.maximum_max_balls > 0
                    AND i.maximum_max_balls < 120
                ) AS is_stable_shortened_innings,

                -- Metadata anomalies

                (
                    i.minimum_max_balls = 0
                    OR i.maximum_max_balls = 0
                ) AS has_zero_max_balls_anomaly,

                COALESCE(r.max_balls_revision_count, 0) > 0
                    AS has_max_balls_revision,

                COALESCE(r.target_revision_count, 0) > 0
                    AS has_target_revision,

                -- Target stability

                CASE
                    WHEN i.inns = 1 THEN NULL
                    WHEN i.target_records = 0 THEN FALSE
                    WHEN COALESCE(r.target_revision_count, 0) > 0
                        THEN FALSE
                    ELSE TRUE
                END AS is_target_stable,

                -- Result availability

                m.recorded_winner IS NOT NULL
                    AS has_recorded_winner,

                -- Terminal legal-ball reconciliation

                (
                    i.source_terminal_legal_balls
                    = i.reconstructed_legal_balls
                ) AS has_terminal_legal_ball_reconciliation,

                -- Team consistency

                (
                    i.batting_team_count = 1
                    AND i.bowling_team_count = 1
                ) AS has_consistent_teams

            FROM innings_summary i

            JOIN match_summary m
                ON i.p_match = m.p_match

            LEFT JOIN revision_summary r
                ON i.p_match = r.p_match
                AND i.inns = r.inns

        """)

        # --------------------------------------------------
        # 3. OVERALL QUALITY SUMMARY
        # --------------------------------------------------

        summary = con.execute("""
            SELECT

                COUNT(*) AS total_innings,

                COUNT(DISTINCT p_match)
                    AS total_matches,

                COUNT(*) FILTER (
                    WHERE NOT is_complete_match_representation
                ) AS innings_in_incompletely_represented_matches,

                COUNT(*) FILTER (
                    WHERE is_stable_shortened_innings
                ) AS stable_shortened_innings,

                COUNT(*) FILTER (
                    WHERE has_zero_max_balls_anomaly
                ) AS zero_max_balls_innings,

                COUNT(*) FILTER (
                    WHERE has_max_balls_revision
                ) AS innings_with_max_balls_revisions,

                COUNT(*) FILTER (
                    WHERE has_target_revision
                ) AS innings_with_target_revisions,

                COUNT(*) FILTER (
                    WHERE NOT has_terminal_legal_ball_reconciliation
                ) AS terminal_legal_ball_mismatches,

                COUNT(*) FILTER (
                    WHERE NOT has_consistent_teams
                ) AS team_consistency_failures

            FROM MATCH_INNINGS_QUALITY

        """).df()

        print("\\nMATCH VALIDATION SUMMARY")
        print("------------------------")
        print(summary.to_string(index=False))

        # --------------------------------------------------
        # 4. MATCH-LEVEL EXCEPTIONS
        # --------------------------------------------------

        incomplete_matches = con.execute("""
            SELECT DISTINCT
                p_match,
                represented_innings
            FROM MATCH_INNINGS_QUALITY
            WHERE NOT is_complete_match_representation
            ORDER BY p_match
        """).df()

        print("\\nINCOMPLETELY REPRESENTED MATCHES")
        print("--------------------------------")
        print(incomplete_matches.to_string(index=False))

        # --------------------------------------------------
        # 5. INNINGS-LEVEL EXCEPTIONS
        # --------------------------------------------------

        exceptions = con.execute("""
            SELECT

                p_match,
                inns,
                batting_team,

                minimum_max_balls,
                maximum_max_balls,

                minimum_target,
                maximum_target,

                max_balls_revision_count,
                target_revision_count,

                has_zero_max_balls_anomaly,
                is_stable_shortened_innings,
                is_target_stable,

                source_terminal_legal_balls,
                reconstructed_legal_balls

            FROM MATCH_INNINGS_QUALITY

            WHERE
                has_zero_max_balls_anomaly
                OR has_max_balls_revision
                OR has_target_revision
                OR NOT has_terminal_legal_ball_reconciliation

            ORDER BY p_match, inns

        """).df()

        print("\\nINNINGS-LEVEL EXCEPTIONS")
        print("------------------------")
        print(exceptions.to_string(index=False))

        # --------------------------------------------------
        # 6. REVISION EVENT DETAILS
        # --------------------------------------------------

        revisions = con.execute("""
            SELECT *
            FROM MATCH_REVISION_EVENTS
            ORDER BY p_match, inns, over, ball
        """).df()

        print("\\nDELIVERY-LEVEL REVISION EVENTS")
        print("------------------------------")
        print(revisions.to_string(index=False))

        # --------------------------------------------------
        # 7. VALIDATION GATES
        # --------------------------------------------------

        total_innings = summary.iloc[0]["total_innings"]
        total_matches = summary.iloc[0]["total_matches"]

        terminal_mismatches = summary.iloc[0][
            "terminal_legal_ball_mismatches"
        ]

        team_failures = summary.iloc[0][
            "team_consistency_failures"
        ]

        if total_innings != 292:
            raise ValueError("Unexpected innings count.")

        if total_matches != 147:
            raise ValueError("Unexpected match count.")

        if terminal_mismatches != 0:
            raise ValueError("Terminal legal-ball reconciliation failed.")

        if team_failures != 0:
            raise ValueError("Batting team consistency validation failed.")

        print("\\nPASS: Match and innings validation completed.")

        print("\\nCreated tables:")
        print("- MATCH_INNINGS_QUALITY")
        print("- MATCH_REVISION_EVENTS")

    finally:
        con.close()


if __name__ == "__main__":
    build_match_validation()

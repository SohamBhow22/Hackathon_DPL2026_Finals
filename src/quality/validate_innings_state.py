
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def validate_innings_state():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        con.execute("""
            CREATE OR REPLACE TEMP TABLE STATE_RECONCILIATION AS

            WITH source_previous_state AS (

                SELECT

                    delivery_id,
                    p_match,
                    inns,
                    over,
                    ball,

                    pre_innings_runs,
                    pre_innings_wickets,
                    pre_legal_balls,

                    COALESCE(
                        LAG(inns_runs) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                        ),
                        0
                    ) AS previous_source_runs,

                    COALESCE(
                        LAG(inns_wkts) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                        ),
                        0
                    ) AS previous_source_wickets,

                    COALESCE(
                        LAG(inns_balls) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                        ),
                        0
                    ) AS previous_source_balls

                FROM IPL_ANALYTICAL_DELIVERIES
            )

            SELECT

                *,

                pre_innings_runs
                    <> previous_source_runs
                    AS runs_mismatch,

                pre_innings_wickets
                    <> previous_source_wickets
                    AS wickets_mismatch,

                pre_legal_balls
                    <> previous_source_balls
                    AS legal_balls_mismatch,

                pre_innings_runs - previous_source_runs 
                    AS difference

            FROM source_previous_state
        """)

        # --------------------------------------------------
        # 1. RECONCILIATION SUMMARY
        # --------------------------------------------------

        summary = con.execute("""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE runs_mismatch
                ) AS runs_mismatches,

                COUNT(*) FILTER (
                    WHERE wickets_mismatch
                ) AS wicket_mismatches,

                COUNT(*) FILTER (
                    WHERE legal_balls_mismatch
                ) AS legal_ball_mismatches

            FROM STATE_RECONCILIATION
        """).df()

        print("\nINNINGS STATE RECONCILIATION")
        print("---------------------------")
        print(summary.to_string(index=False))


        # --------------------------------------------------
        # 2. DISPLAY MISMATCHES WITH CORRECT FIELDS
        # --------------------------------------------------

        mismatch_queries = {
            "RUNS": """
                SELECT
                    delivery_id,
                    pre_innings_runs AS reconstructed,
                    previous_source_runs AS source_previous,
                    pre_innings_runs - previous_source_runs AS difference
                FROM STATE_RECONCILIATION
                WHERE runs_mismatch
                ORDER BY p_match, inns, over, ball
                LIMIT 20
            """,

            "WICKETS": """
                SELECT
                    delivery_id,
                    pre_innings_wickets AS reconstructed,
                    previous_source_wickets AS source_previous,
                    pre_innings_wickets - previous_source_wickets AS difference
                FROM STATE_RECONCILIATION
                WHERE wickets_mismatch
                ORDER BY p_match, inns, over, ball
                LIMIT 20
            """,

            "LEGAL BALLS": """
                SELECT
                    delivery_id,
                    pre_legal_balls AS reconstructed,
                    previous_source_balls AS source_previous,
                    pre_legal_balls - previous_source_balls AS difference
                FROM STATE_RECONCILIATION
                WHERE legal_balls_mismatch
                ORDER BY p_match, inns, over, ball
                LIMIT 20
            """
        }

        for category, query in mismatch_queries.items():

            print(f"\n{category} MISMATCHES")
            print("-" * 45)

            result = con.execute(query).df()

            if result.empty:
                print("None")
            else:
                print(result.to_string(index=False))

        # --------------------------------------------------
        # 3. GROUP RUN MISMATCHES BY INNINGS
        # --------------------------------------------------

        run_mismatch_groups = con.execute("""
            SELECT
                p_match,
                inns,
                COUNT(*) AS mismatch_records,
                MIN(difference) AS minimum_difference,
                MAX(difference) AS maximum_difference
            FROM (
                SELECT
                    p_match,
                    inns,
                    pre_innings_runs - previous_source_runs
                        AS difference
                FROM STATE_RECONCILIATION
                WHERE runs_mismatch
            )
            GROUP BY p_match, inns
            ORDER BY p_match, inns
        """).df()

        print("\nRUN MISMATCHES BY INNINGS")
        print("-------------------------")
        print(run_mismatch_groups.to_string(index=False))


        print("\nReconciliation inspection completed.")

    finally:
        con.close()


if __name__ == "__main__":
    validate_innings_state()


from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def build_analytical_deliveries():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # --------------------------------------------------
        # 1. BUILD PRE-DELIVERY INNINGS STATE
        # --------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TABLE IPL_ANALYTICAL_DELIVERIES AS

            WITH delivery_state AS (

                SELECT

                    *,

                    -- Runs before the current delivery
                    COALESCE(
                        SUM(score) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                            ROWS BETWEEN UNBOUNDED PRECEDING
                            AND 1 PRECEDING
                        ),
                        0
                    ) AS pre_innings_runs,

                    -- Wickets before the current delivery
                    COALESCE(
                        SUM(
                            CASE WHEN is_wicket
                                THEN 1 ELSE 0
                            END
                        ) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                            ROWS BETWEEN UNBOUNDED PRECEDING
                            AND 1 PRECEDING
                        ),
                        0
                    ) AS pre_innings_wickets,

                    -- Legal balls before the current delivery
                    COALESCE(
                        SUM(
                            CASE WHEN is_legal_delivery
                                THEN 1 ELSE 0
                            END
                        ) OVER (
                            PARTITION BY p_match, inns
                            ORDER BY over, ball
                            ROWS BETWEEN UNBOUNDED PRECEDING
                            AND 1 PRECEDING
                        ),
                        0
                    ) AS pre_legal_balls

                FROM SCORING_IPL_DELIVERIES
            )

            SELECT

                *,

                -- Completed overs before current delivery
                pre_legal_balls / 6.0
                    AS pre_overs_completed,

                -- Runs remaining in a chase
                CASE
                    WHEN target IS NOT NULL
                    THEN target - pre_innings_runs
                    ELSE NULL
                END AS pre_runs_remaining,

                -- Legal balls remaining
                CASE
                    WHEN max_balls IS NOT NULL
                    THEN GREATEST(
                        max_balls - pre_legal_balls,
                        0
                    )
                    ELSE NULL
                END AS pre_balls_remaining,

                -- Current run rate
                CASE
                    WHEN pre_legal_balls > 0
                    THEN
                        pre_innings_runs * 6.0
                        / pre_legal_balls
                    ELSE 0
                END AS pre_current_run_rate,

                -- Required run rate
                CASE
                    WHEN target IS NOT NULL
                     AND max_balls IS NOT NULL
                     AND max_balls > pre_legal_balls
                    THEN
                        (target - pre_innings_runs) * 6.0
                        / (max_balls - pre_legal_balls)
                    ELSE NULL
                END AS pre_required_run_rate,

                -- Match phase based on legal balls completed
                CASE
                    WHEN pre_legal_balls < 36
                        THEN 'Powerplay'
                    WHEN pre_legal_balls < 90
                        THEN 'Middle'
                    ELSE 'Death'
                END AS match_phase

            FROM delivery_state
        """)

        print("Analytical delivery table created.")

        # --------------------------------------------------
        # 2. BASIC TABLE VALIDATION
        # --------------------------------------------------

        row_count = con.execute("""
            SELECT COUNT(*)
            FROM IPL_ANALYTICAL_DELIVERIES
        """).fetchone()[0]

        print(f"Analytical rows: {row_count:,}")

        # --------------------------------------------------
        # 3. CHECK FIRST DELIVERY OF EACH INNINGS
        # --------------------------------------------------

        first_delivery_check = con.execute("""
            SELECT
                p_match,
                inns,
                delivery_id,
                pre_innings_runs,
                pre_innings_wickets,
                pre_legal_balls
            FROM IPL_ANALYTICAL_DELIVERIES
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY p_match, inns
                ORDER BY over, ball
            ) = 1
            ORDER BY p_match, inns
            LIMIT 10
        """).df()

        print("\nFIRST DELIVERY STATE")
        print("--------------------")
        print(first_delivery_check.to_string(index=False))

        # --------------------------------------------------
        # 4. CHECK FOR INVALID PRE-DELIVERY STATE
        # --------------------------------------------------

        invalid_state_count = con.execute("""
            SELECT COUNT(*)
            FROM IPL_ANALYTICAL_DELIVERIES
            WHERE pre_innings_runs < 0
               OR pre_innings_wickets < 0
               OR pre_legal_balls < 0
        """).fetchone()[0]

        print("\nINVALID STATE RECORDS:", invalid_state_count)

        if row_count != 34_735:
            raise ValueError(
                "Analytical row count does not match canonical data."
            )

        if invalid_state_count != 0:
            raise ValueError(
                "Negative pre-delivery state detected."
            )

        print("\nPASS: Initial analytical state validation.")

    finally:
        con.close()


if __name__ == "__main__":
    build_analytical_deliveries()

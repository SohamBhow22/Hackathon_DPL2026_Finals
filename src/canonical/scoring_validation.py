
from pathlib import Path

import duckdb


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "EVENT_IPL_DELIVERIES"
TARGET_TABLE = "SCORING_IPL_DELIVERIES"


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def get_scalar(con, query):
    """Execute a query and return a scalar result."""
    return con.execute(query).fetchone()[0]


# ============================================================
# 2. BUILD SCORING-LEVEL TABLE
# ============================================================

def build_scoring_validation():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 75)
        print("SCORING INTEGRITY VALIDATION")
        print("=" * 75)

        con.execute("BEGIN TRANSACTION")

        # ----------------------------------------------------
        # A. Validate required source components
        # ----------------------------------------------------

        missing_components = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {SOURCE_TABLE}
            WHERE score IS NULL
               OR batruns IS NULL
               OR wide IS NULL
               OR noball IS NULL
               OR byes IS NULL
               OR legbyes IS NULL
               OR bowlruns IS NULL
               OR inns_balls IS NULL
        """)

        print("\n1. SOURCE COMPONENT VALIDATION")
        print("-" * 75)
        print(f"Records with missing scoring/state components: "
              f"{missing_components:,}")

        if missing_components > 0:
            raise ValueError(
                "Required scoring components contain NULL values."
            )

        # ----------------------------------------------------
        # B. Create scoring-level table
        # ----------------------------------------------------

        con.execute(f"""
            CREATE OR REPLACE TABLE {TARGET_TABLE} AS

            WITH calculated AS (

                SELECT

                    *,

                    -- Total runs attributed to the delivery.
                    (
                        batruns
                        + wide
                        + noball
                        + byes
                        + legbyes
                    ) AS calculated_delivery_runs,

                    -- Difference between source and calculated runs.
                    (
                        score - (
                            batruns
                            + wide
                            + noball
                            + byes
                            + legbyes
                        )
                    ) AS scoring_difference,

                    -- Legal delivery classification.
                    (
                        wide = 0
                        AND noball = 0
                    ) AS is_legal_delivery,

                    -- Runs conceded by the bowler.
                    (
                        score - byes - legbyes
                    ) AS calculated_bowler_runs

                FROM {SOURCE_TABLE}
            ),

            cumulative_state AS (

                SELECT

                    *,

                    -- Reconstruct legal balls cumulatively.
                    SUM(
                        CASE
                            WHEN is_legal_delivery THEN 1
                            ELSE 0
                        END
                    ) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                        ROWS BETWEEN UNBOUNDED PRECEDING
                        AND CURRENT ROW
                    ) AS reconstructed_cumulative_legal_balls

                FROM calculated
            )

            SELECT

                *,

                -- Delivery-level run reconciliation flag.
                (
                    score IS DISTINCT FROM
                    calculated_delivery_runs
                ) AS is_run_reconciliation_anomaly,

                -- Bowler-run reconciliation flag.
                (
                    bowlruns IS DISTINCT FROM
                    calculated_bowler_runs
                ) AS is_bowler_runs_anomaly,

                -- Compare source cumulative state with reconstruction.
                (
                    inns_balls IS DISTINCT FROM
                    reconstructed_cumulative_legal_balls
                ) AS is_source_legal_ball_state_anomaly

            FROM cumulative_state
        """)

        # ----------------------------------------------------
        # C. Validate output row count
        # ----------------------------------------------------

        source_rows = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {SOURCE_TABLE}
        """)

        target_rows = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {TARGET_TABLE}
        """)

        if source_rows != target_rows:
            raise ValueError(
                "Scoring table row count differs from source."
            )

        # ----------------------------------------------------
        # D. Delivery-level scoring summary
        # ----------------------------------------------------

        summary = con.execute(f"""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE is_run_reconciliation_anomaly
                ) AS scoring_anomalies,

                COUNT(*) FILTER (
                    WHERE is_bowler_runs_anomaly
                ) AS bowler_run_anomalies,

                COUNT(*) FILTER (
                    WHERE is_legal_delivery
                ) AS legal_deliveries,

                COUNT(*) FILTER (
                    WHERE wide > 0
                ) AS wides,

                COUNT(*) FILTER (
                    WHERE noball > 0
                ) AS no_balls,

                COUNT(*) FILTER (
                    WHERE is_source_legal_ball_state_anomaly
                ) AS intermediate_legal_ball_anomalies

            FROM {TARGET_TABLE}
        """).df()

        print("\n2. DELIVERY-LEVEL SCORING SUMMARY")
        print("-" * 75)
        print(summary.to_string(index=False))

        # ----------------------------------------------------
        # E. Display scoring anomalies
        # ----------------------------------------------------

        anomalies = con.execute(f"""
            SELECT

                delivery_id,
                p_match,
                inns,
                over,
                ball,

                outcome,
                score,
                batruns,
                wide,
                noball,
                byes,
                legbyes,

                calculated_delivery_runs,
                scoring_difference

            FROM {TARGET_TABLE}

            WHERE is_run_reconciliation_anomaly

            ORDER BY p_match, inns, over, ball
        """).df()

        print("\n3. DELIVERY-LEVEL SCORING ANOMALIES")
        print("-" * 75)

        if anomalies.empty:
            print("No scoring anomalies.")
        else:
            print(anomalies.to_string(index=False))

        # ----------------------------------------------------
        # F. Bowler-run reconciliation
        # ----------------------------------------------------

        bowler_anomalies = con.execute(f"""
            SELECT

                delivery_id,
                p_match,
                inns,
                over,
                ball,

                score,
                byes,
                legbyes,
                bowlruns,
                calculated_bowler_runs

            FROM {TARGET_TABLE}

            WHERE is_bowler_runs_anomaly

            ORDER BY p_match, inns, over, ball
        """).df()

        print("\n4. BOWLER-RUN RECONCILIATION")
        print("-" * 75)

        if bowler_anomalies.empty:
            print("PASS: All bowler-run values reconcile.")
        else:
            print(bowler_anomalies.to_string(index=False))

        # ----------------------------------------------------
        # G. Innings-level run reconciliation
        # ----------------------------------------------------

        run_mismatches = con.execute(f"""
            WITH innings_summary AS (

                SELECT

                    p_match,
                    inns,

                    SUM(score) AS reconstructed_runs,

                    MAX(inns_runs) AS source_terminal_runs

                FROM {TARGET_TABLE}

                GROUP BY p_match, inns
            )

            SELECT

                p_match,
                inns,
                reconstructed_runs,
                source_terminal_runs,

                reconstructed_runs - source_terminal_runs
                    AS run_difference

            FROM innings_summary

            WHERE reconstructed_runs
                IS DISTINCT FROM source_terminal_runs

            ORDER BY p_match, inns
        """).df()

        print("\n5. INNINGS-LEVEL RUN RECONCILIATION")
        print("-" * 75)

        if run_mismatches.empty:
            print("PASS: All innings runs reconcile.")
        else:
            print(run_mismatches.to_string(index=False))

        print(
            f"\nInnings with run mismatches: "
            f"{len(run_mismatches)}"
        )

        # ----------------------------------------------------
        # H. Terminal legal-ball reconciliation
        # ----------------------------------------------------

        ball_mismatches = con.execute(f"""
            WITH innings_summary AS (

                SELECT

                    p_match,
                    inns,

                    COUNT(*) FILTER (
                        WHERE is_legal_delivery
                    ) AS reconstructed_legal_balls,

                    MAX(inns_balls) AS source_terminal_legal_balls

                FROM {TARGET_TABLE}

                GROUP BY p_match, inns
            )

            SELECT

                p_match,
                inns,
                reconstructed_legal_balls,
                source_terminal_legal_balls,

                reconstructed_legal_balls
                    - source_terminal_legal_balls
                    AS ball_difference

            FROM innings_summary

            WHERE reconstructed_legal_balls
                IS DISTINCT FROM source_terminal_legal_balls

            ORDER BY p_match, inns
        """).df()

        print("\n6. TERMINAL LEGAL-BALL RECONCILIATION")
        print("-" * 75)

        if ball_mismatches.empty:
            print("PASS: All innings terminal legal-ball counts reconcile.")
        else:
            print(ball_mismatches.to_string(index=False))

        print(
            f"\nInnings with terminal legal-ball mismatches: "
            f"{len(ball_mismatches)}"
        )

        # ----------------------------------------------------
        # I. Intermediate legal-ball anomalies
        # ----------------------------------------------------

        state_anomalies = con.execute(f"""
            SELECT

                delivery_id,
                p_match,
                inns,
                over,
                ball,

                wide,
                noball,

                inns_balls AS source_cumulative_legal_balls,

                reconstructed_cumulative_legal_balls,

                (
                    inns_balls
                    - reconstructed_cumulative_legal_balls
                ) AS ball_difference

            FROM {TARGET_TABLE}

            WHERE is_source_legal_ball_state_anomaly

            ORDER BY p_match, inns, over, ball
        """).df()

        print("\n7. INTERMEDIATE LEGAL-BALL STATE ANOMALIES")
        print("-" * 75)

        if state_anomalies.empty:
            print("No intermediate legal-ball anomalies.")
        else:
            print(state_anomalies.to_string(index=False))

        # ----------------------------------------------------
        # J. Validation gates
        # ----------------------------------------------------

        bowler_anomaly_count = int(
            summary["bowler_run_anomalies"].iloc[0]
        )

        if bowler_anomaly_count > 0:
            raise ValueError(
                "Bowler-run reconciliation failed."
            )

        if not ball_mismatches.empty:
            raise ValueError(
                "Terminal legal-ball reconciliation failed."
            )

        # Known source anomalies are flagged, not corrected.
        # Their observed counts are reported for monitoring.

        # ----------------------------------------------------
        # K. Final validation report
        # ----------------------------------------------------

        print("\n8. FINAL VALIDATION")
        print("-" * 75)

        print(f"Source rows: {source_rows:,}")
        print(f"Scoring table rows: {target_rows:,}")
        print(f"Scoring anomalies: {len(anomalies):,}")
        print(f"Bowler-run anomalies: {bowler_anomaly_count:,}")
        print(f"Terminal legal-ball mismatches: {len(ball_mismatches):,}")
        print(f"Intermediate legal-ball anomalies: {len(state_anomalies):,}")

        print("\nPASS: Scoring validation completed.")
        print("Source scoring values have been preserved.")
        print("No anomalous records have been silently corrected.")

        con.execute("COMMIT")

    except Exception:

        con.execute("ROLLBACK")
        raise

    finally:

        con.close()


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    build_scoring_validation()

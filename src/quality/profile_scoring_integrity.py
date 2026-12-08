
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "EVENT_IPL_DELIVERIES"


def profile_scoring_integrity():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 75)
        print("SCORING INTEGRITY PROFILING")
        print("=" * 75)

        # ----------------------------------------------------
        # 1. Run component completeness and validity
        # ----------------------------------------------------

        component_profile = con.execute(f"""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE score IS NULL
                ) AS missing_score,

                COUNT(*) FILTER (
                    WHERE batruns IS NULL
                ) AS missing_batruns,

                COUNT(*) FILTER (
                    WHERE wide IS NULL
                ) AS missing_wide,

                COUNT(*) FILTER (
                    WHERE noball IS NULL
                ) AS missing_noball,

                COUNT(*) FILTER (
                    WHERE byes IS NULL
                ) AS missing_byes,

                COUNT(*) FILTER (
                    WHERE legbyes IS NULL
                ) AS missing_legbyes,

                COUNT(*) FILTER (
                    WHERE bowlruns IS NULL
                ) AS missing_bowlruns

            FROM {SOURCE_TABLE}
        """).df()

        print("\n1. SCORING COMPONENT COMPLETENESS")
        print("-" * 75)
        print(component_profile.to_string(index=False))

        # ----------------------------------------------------
        # 2. Delivery-level run reconciliation
        # ----------------------------------------------------

        con.execute("""
            CREATE OR REPLACE TEMP VIEW SCORING_DIAGNOSTICS AS

            SELECT

                *,

                batruns + wide + noball
                    + byes + legbyes
                    AS calculated_delivery_runs,

                score - (
                    batruns + wide + noball
                    + byes + legbyes
                ) AS scoring_difference,

                score - byes - legbyes
                    AS calculated_bowler_runs,

                (
                    wide = 0
                    AND noball = 0
                ) AS calculated_is_legal_delivery

            FROM EVENT_IPL_DELIVERIES
        """)

        # ----------------------------------------------------
        # 3. Run reconciliation summary
        # ----------------------------------------------------

        run_summary = con.execute("""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE score IS DISTINCT FROM calculated_delivery_runs
                ) AS scoring_anomalies,

                COUNT(*) FILTER (
                    WHERE calculated_delivery_runs IS NULL
                ) AS missing_calculated_runs,

                COUNT(*) FILTER (
                    WHERE calculated_delivery_runs < 0
                ) AS negative_calculated_runs,

                SUM(scoring_difference) AS net_scoring_difference

            FROM SCORING_DIAGNOSTICS
        """).df()

        print("\n2. DELIVERY RUN RECONCILIATION")
        print("-" * 75)
        print(run_summary.to_string(index=False))

        # ----------------------------------------------------
        # 4. Display every scoring anomaly
        # ----------------------------------------------------

        anomalies = con.execute("""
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

            FROM SCORING_DIAGNOSTICS

            WHERE score IS DISTINCT FROM calculated_delivery_runs

            ORDER BY p_match, inns, over, ball
        """).df()

        print("\n3. SCORING ANOMALIES")
        print("-" * 75)

        if anomalies.empty:
            print("No scoring anomalies.")
        else:
            print(anomalies.to_string(index=False))

        # ----------------------------------------------------
        # 5. Bowler-runs reconciliation
        # ----------------------------------------------------

        bowler_summary = con.execute("""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE bowlruns IS DISTINCT FROM
                        calculated_bowler_runs
                ) AS bowler_run_mismatches,

                COUNT(*) FILTER (
                    WHERE bowlruns IS NULL
                ) AS missing_bowlruns

            FROM SCORING_DIAGNOSTICS
        """).df()

        print("\n4. BOWLER RUNS RECONCILIATION")
        print("-" * 75)
        print(bowler_summary.to_string(index=False))

        bowler_anomalies = con.execute("""
            SELECT

                delivery_id,
                p_match,
                inns,
                over,
                ball,

                score,
                batruns,
                wide,
                noball,
                byes,
                legbyes,

                bowlruns,
                calculated_bowler_runs

            FROM SCORING_DIAGNOSTICS

            WHERE bowlruns IS DISTINCT FROM
                calculated_bowler_runs

            ORDER BY p_match, inns, over, ball

            LIMIT 50
        """).df()

        if not bowler_anomalies.empty:

            print("\nBOWLER RUN MISMATCH EXAMPLES")
            print("-" * 75)
            print(bowler_anomalies.to_string(index=False))

        # ----------------------------------------------------
        # 6. Legal delivery classification
        # ----------------------------------------------------

        legal_summary = con.execute("""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE calculated_is_legal_delivery
                ) AS legal_deliveries,

                COUNT(*) FILTER (
                    WHERE wide > 0
                ) AS wides,

                COUNT(*) FILTER (
                    WHERE noball > 0
                ) AS no_balls,

                COUNT(*) FILTER (
                    WHERE wide > 0 AND noball > 0
                ) AS wide_and_noball_records,

                COUNT(*) FILTER (
                    WHERE wide IS NULL OR noball IS NULL
                ) AS missing_legality_components

            FROM SCORING_DIAGNOSTICS
        """).df()

        print("\n5. LEGAL DELIVERY CLASSIFICATION")
        print("-" * 75)
        print(legal_summary.to_string(index=False))

        # ----------------------------------------------------
        # 7. Innings-level run reconciliation
        # ----------------------------------------------------

        innings_runs = con.execute("""
            WITH reconstructed AS (

                SELECT

                    p_match,
                    inns,

                    SUM(score) AS reconstructed_runs,

                    MAX(inns_runs) AS source_terminal_runs,

                    COUNT(*) AS delivery_count

                FROM SCORING_DIAGNOSTICS

                GROUP BY p_match, inns
            )

            SELECT

                p_match,
                inns,
                delivery_count,
                reconstructed_runs,
                source_terminal_runs,

                reconstructed_runs - source_terminal_runs
                    AS run_difference

            FROM reconstructed

            WHERE reconstructed_runs
                IS DISTINCT FROM source_terminal_runs

            ORDER BY p_match, inns
        """).df()

        print("\n6. INNINGS-LEVEL RUN RECONCILIATION")
        print("-" * 75)

        if innings_runs.empty:
            print("All innings reconcile.")
        else:
            print(innings_runs.to_string(index=False))

        print(
            f"\nInnings with run mismatches: {len(innings_runs)}"
        )

        # ----------------------------------------------------
        # 8. Innings-level legal ball reconciliation
        # ----------------------------------------------------

        innings_balls = con.execute("""
            WITH reconstructed AS (

                SELECT

                    p_match,
                    inns,

                    COUNT(*) FILTER (
                        WHERE calculated_is_legal_delivery
                    ) AS reconstructed_legal_balls,

                    MAX(inns_balls) AS source_terminal_legal_balls

                FROM SCORING_DIAGNOSTICS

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

            FROM reconstructed

            WHERE reconstructed_legal_balls
                IS DISTINCT FROM source_terminal_legal_balls

            ORDER BY p_match, inns
        """).df()

        print("\n7. INNINGS-LEVEL LEGAL BALL RECONCILIATION")
        print("-" * 75)

        if innings_balls.empty:
            print("All innings reconcile.")
        else:
            print(innings_balls.to_string(index=False))

        print(
            f"\nInnings with legal-ball mismatches: "
            f"{len(innings_balls)}"
        )

        # ----------------------------------------------------
        # 9. Intermediate cumulative-state reconciliation
        # ----------------------------------------------------

        cumulative_state = con.execute("""
            WITH reconstructed AS (

                SELECT

                    delivery_id,
                    p_match,
                    inns,
                    over,
                    ball,

                    score,
                    inns_runs,
                    inns_balls,

                    SUM(score) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                        ROWS BETWEEN UNBOUNDED PRECEDING
                        AND CURRENT ROW
                    ) AS reconstructed_cumulative_runs,

                    SUM(
                        CASE
                            WHEN calculated_is_legal_delivery
                            THEN 1
                            ELSE 0
                        END
                    ) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                        ROWS BETWEEN UNBOUNDED PRECEDING
                        AND CURRENT ROW
                    ) AS reconstructed_cumulative_balls

                FROM SCORING_DIAGNOSTICS
            )

            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE inns_runs IS DISTINCT FROM
                        reconstructed_cumulative_runs
                ) AS cumulative_run_mismatches,

                COUNT(*) FILTER (
                    WHERE inns_balls IS DISTINCT FROM
                        reconstructed_cumulative_balls
                ) AS cumulative_ball_mismatches

            FROM reconstructed
        """).df()

        print("\n8. INTERMEDIATE CUMULATIVE STATE")
        print("-" * 75)
        print(cumulative_state.to_string(index=False))

        # ----------------------------------------------------
        # 10. Finish
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("SCORING PROFILING COMPLETED")
        print("=" * 75)

    finally:

        con.close()


if __name__ == "__main__":
    profile_scoring_integrity()

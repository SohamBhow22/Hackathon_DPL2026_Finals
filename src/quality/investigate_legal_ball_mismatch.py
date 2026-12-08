
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def investigate_legal_ball_mismatch():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        query = """
            WITH delivery_sequence AS (

                SELECT

                    delivery_id,
                    p_match,
                    inns,
                    over,
                    ball,
                    ball_id,

                    wide,
                    noball,
                    inns_balls,

                    CASE
                        WHEN wide = 0 AND noball = 0
                        THEN 1
                        ELSE 0
                    END AS calculated_legal_ball,

                    SUM(
                        CASE
                            WHEN wide = 0 AND noball = 0
                            THEN 1
                            ELSE 0
                        END
                    ) OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                        ROWS BETWEEN UNBOUNDED PRECEDING
                        AND CURRENT ROW
                    ) AS reconstructed_cumulative_balls,

                    ROW_NUMBER() OVER (
                        PARTITION BY p_match, inns
                        ORDER BY over, ball
                    ) AS delivery_sequence

                FROM EVENT_IPL_DELIVERIES
            ),

            mismatches AS (

                SELECT
                    p_match,
                    inns,
                    delivery_sequence

                FROM delivery_sequence

                WHERE inns_balls
                    IS DISTINCT FROM reconstructed_cumulative_balls
            )

            SELECT

                d.p_match,
                d.inns,
                d.delivery_sequence,

                d.delivery_id,
                d.over,
                d.ball,
                d.ball_id,

                d.wide,
                d.noball,
                d.calculated_legal_ball,

                d.inns_balls AS source_cumulative_balls,

                d.reconstructed_cumulative_balls,

                d.inns_balls
                    - d.reconstructed_cumulative_balls
                    AS ball_difference

            FROM delivery_sequence d

            JOIN mismatches m
                ON d.p_match = m.p_match
                AND d.inns = m.inns
                AND d.delivery_sequence BETWEEN
                    m.delivery_sequence - 3
                    AND m.delivery_sequence + 3

            ORDER BY
                d.p_match,
                d.inns,
                d.delivery_sequence
        """

        result = con.execute(query).df()

        print("=" * 90)
        print("LEGAL-BALL MISMATCH INVESTIGATION")
        print("=" * 90)

        if result.empty:
            print("No cumulative legal-ball mismatches found.")
        else:
            print(result.to_string(index=False))

    finally:
        con.close()


if __name__ == "__main__":
    investigate_legal_ball_mismatch()

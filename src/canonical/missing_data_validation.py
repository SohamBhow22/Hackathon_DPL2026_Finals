
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"


def validate_missing_data():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # --------------------------------------------------
        # 1. ADD SENTINEL FLAGS
        # --------------------------------------------------

        con.execute("""
            ALTER TABLE CANONICAL_IPL_DELIVERIES
            ADD COLUMN IF NOT EXISTS is_predscore_invalid BOOLEAN
        """)

        con.execute("""
            ALTER TABLE CANONICAL_IPL_DELIVERIES
            ADD COLUMN IF NOT EXISTS is_wprob_invalid BOOLEAN
        """)

        con.execute("""
            UPDATE CANONICAL_IPL_DELIVERIES
            SET
                is_predscore_invalid =
                    COALESCE(predscore = -1, FALSE),

                is_wprob_invalid =
                    COALESCE(wprob = -1, FALSE)
        """)

        # --------------------------------------------------
        # 2. MISSINGNESS SUMMARY
        # --------------------------------------------------

        columns = [
            "p_out",
            "dismissal",
            "target",
            "inns_runs_rem",
            "inns_rrr",
            "wagonX",
            "wagonY",
            "wagonZone",
            "predscore",
            "wprob",
            "control",
            "shot",
            "line",
            "length",
            "winner",
        ]

        total_rows = con.execute("""
            SELECT COUNT(*)
            FROM CANONICAL_IPL_DELIVERIES
        """).fetchone()[0]

        print("\nMISSING DATA PROFILE")
        print("--------------------")
        print(f"Total records: {total_rows:,}\n")

        for column in columns:

            missing_count = con.execute(f"""
                SELECT COUNT(*)
                FROM CANONICAL_IPL_DELIVERIES
                WHERE "{column}" IS NULL
            """).fetchone()[0]

            missing_percentage = (
                missing_count / total_rows
            ) * 100

            print(
                f"{column:20} "
                f"{missing_count:8,} "
                f"({missing_percentage:6.2f}%)"
            )

        # --------------------------------------------------
        # 3. INVALID SENTINEL SUMMARY
        # --------------------------------------------------

        sentinel_summary = con.execute("""
            SELECT

                COUNT(*) FILTER (
                    WHERE is_predscore_invalid
                ) AS invalid_predscore,

                COUNT(*) FILTER (
                    WHERE is_wprob_invalid
                ) AS invalid_wprob,

                COUNT(*) FILTER (
                    WHERE is_predscore_invalid
                      AND is_wprob_invalid
                ) AS both_invalid

            FROM CANONICAL_IPL_DELIVERIES
        """).df()

        print("\nINVALID SENTINEL SUMMARY")
        print("------------------------")
        print(sentinel_summary.to_string(index=False))

        # --------------------------------------------------
        # 4. CHECK TRACKING DATA MISSINGNESS
        # --------------------------------------------------

        tracking_check = con.execute("""
            SELECT COUNT(*)
            FROM CANONICAL_IPL_DELIVERIES
            WHERE wagonX IS NULL
              AND wagonY IS NULL
              AND wagonZone IS NULL
        """).fetchone()[0]

        print("\nTRACKING DATA CHECK")
        print("-------------------")
        print(
            "Rows with all three wagon fields missing:",
            tracking_check
        )

        # --------------------------------------------------
        # 5. VALIDATE EXPECTED COUNTS
        # --------------------------------------------------

        expected_missing = {
            "wagonX": 738,
            "wagonY": 738,
            "wagonZone": 738,
            "predscore": 738,
            "wprob": 738,
            "winner": 779,
        }

        for column, expected in expected_missing.items():

            actual = con.execute(f"""
                SELECT COUNT(*)
                FROM CANONICAL_IPL_DELIVERIES
                WHERE "{column}" IS NULL
            """).fetchone()[0]

            if actual != expected:
                raise ValueError(
                    f"{column}: expected {expected} missing, "
                    f"found {actual}"
                )

        if tracking_check != 738:
            raise ValueError(
                "Unexpected tracking data missingness."
            )

        invalid_counts = sentinel_summary.iloc[0]

        if invalid_counts["invalid_predscore"] != 3:
            raise ValueError(
                "Unexpected predscore sentinel count."
            )

        if invalid_counts["invalid_wprob"] != 3:
            raise ValueError(
                "Unexpected wprob sentinel count."
            )

        print("\nPASS: Missing-data validation.")

    finally:
        con.close()


if __name__ == "__main__":
    validate_missing_data()

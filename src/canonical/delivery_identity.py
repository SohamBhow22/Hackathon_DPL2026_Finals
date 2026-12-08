
from pathlib import Path

import duckdb


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "CANONICAL_IPL_DELIVERIES"
TARGET_TABLE = "IDENTIFIED_IPL_DELIVERIES"

KEY_COLUMNS = [
    "p_match",
    "inns",
    "over",
    "ball"
]


# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def get_scalar(con, query):
    """Execute a query and return its first scalar result."""
    return con.execute(query).fetchone()[0]


def validate_key_components(con):
    """
    Check whether all components required for delivery identity
    are populated.
    """

    conditions = " OR ".join(
        f"{column} IS NULL"
        for column in KEY_COLUMNS
    )

    return get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE {conditions}
    """)


def validate_duplicate_composite_keys(con):
    """
    Return duplicate key group count and the total number
    of records participating in those groups.
    """

    query = f"""
        SELECT
            COUNT(*) AS duplicate_groups,
            COALESCE(SUM(record_count), 0) AS duplicate_records
        FROM (
            SELECT COUNT(*) AS record_count
            FROM {SOURCE_TABLE}
            GROUP BY {", ".join(KEY_COLUMNS)}
            HAVING COUNT(*) > 1
        ) duplicate_keys
    """

    return con.execute(query).fetchone()


def validate_ball_id(con):
    """
    Assess ball_id completeness and uniqueness within
    each match and innings.
    """

    null_count = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE ball_id IS NULL
    """)

    duplicate_groups, duplicate_records = con.execute(f"""
        SELECT
            COUNT(*) AS duplicate_groups,
            COALESCE(SUM(record_count), 0) AS duplicate_records
        FROM (
            SELECT COUNT(*) AS record_count
            FROM {SOURCE_TABLE}
            WHERE ball_id IS NOT NULL
            GROUP BY p_match, inns, ball_id
            HAVING COUNT(*) > 1
        ) duplicate_keys
    """).fetchone()

    return null_count, duplicate_groups, duplicate_records


def validate_ball_id_sequence(con):
    """
    Check whether ball_id increases consistently when
    deliveries are ordered by over and ball.

    This tests ordering consistency, not merely uniqueness.
    """

    return get_scalar(con, f"""
        WITH ordered_deliveries AS (

            SELECT
                p_match,
                inns,
                over,
                ball,
                ball_id,

                LAG(ball_id) OVER (
                    PARTITION BY p_match, inns
                    ORDER BY over, ball
                ) AS previous_ball_id

            FROM {SOURCE_TABLE}

            WHERE ball_id IS NOT NULL
        )

        SELECT COUNT(*)
        FROM ordered_deliveries

        WHERE previous_ball_id IS NOT NULL
          AND ball_id < previous_ball_id
    """)


def validate_delivery_coordinates(con):
    """
    Check for invalid over and ball coordinates.
    """

    invalid_overs = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE over < 0
    """)

    invalid_balls = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE ball <= 0
    """)

    return invalid_overs, invalid_balls


def validate_composite_key_mapping(con):
    """
    Check whether ball_id maps consistently to over and ball,
    and vice versa, within each match innings.
    """

    ball_id_to_coordinate_conflicts = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                p_match,
                inns,
                ball_id
            FROM {SOURCE_TABLE}
            WHERE ball_id IS NOT NULL
            GROUP BY p_match, inns, ball_id
            HAVING COUNT(DISTINCT (over, ball)) > 1
        ) conflicts
    """)

    coordinate_to_ball_id_conflicts = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                p_match,
                inns,
                over,
                ball
            FROM {SOURCE_TABLE}
            WHERE ball_id IS NOT NULL
            GROUP BY p_match, inns, over, ball
            HAVING COUNT(DISTINCT ball_id) > 1
        ) conflicts
    """)

    return (
        ball_id_to_coordinate_conflicts,
        coordinate_to_ball_id_conflicts
    )


# ============================================================
# 2. BUILD IDENTIFIED DELIVERY TABLE
# ============================================================

def build_identified_table():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 65)
        print("DELIVERY IDENTITY AND SEQUENCING VALIDATION")
        print("=" * 65)

        # ----------------------------------------------------
        # A. Confirm source table exists and inspect row count
        # ----------------------------------------------------

        source_rows = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {SOURCE_TABLE}
        """)

        print(f"\nSource table: {SOURCE_TABLE}")
        print(f"Source records: {source_rows:,}")

        # ----------------------------------------------------
        # B. Validate composite key components
        # ----------------------------------------------------

        null_key_components = validate_key_components(con)

        print("\n1. COMPOSITE KEY COMPLETENESS")
        print("-" * 65)

        print(
            f"Records with one or more NULL key components: "
            f"{null_key_components:,}"
        )

        # ----------------------------------------------------
        # C. Validate composite key uniqueness
        # ----------------------------------------------------

        duplicate_groups, duplicate_records = (
            validate_duplicate_composite_keys(con)
        )

        print("\n2. COMPOSITE KEY UNIQUENESS")
        print("-" * 65)

        print(f"Duplicate key groups: {duplicate_groups:,}")
        print(f"Records in duplicate groups: {duplicate_records:,}")

        # ----------------------------------------------------
        # D. Validate ball_id
        # ----------------------------------------------------

        (
            null_ball_ids,
            ball_id_duplicate_groups,
            ball_id_duplicate_records
        ) = validate_ball_id(con)

        print("\n3. ALTERNATIVE KEY: ball_id")
        print("-" * 65)

        print(f"NULL ball_id records: {null_ball_ids:,}")
        print(
            f"Duplicate ball_id groups: "
            f"{ball_id_duplicate_groups:,}"
        )
        print(
            f"Records in duplicate ball_id groups: "
            f"{ball_id_duplicate_records:,}"
        )

        # ----------------------------------------------------
        # E. Validate ball_id sequence
        # ----------------------------------------------------

        ball_id_inversions = validate_ball_id_sequence(con)

        print("\n4. SEQUENCE CONSISTENCY")
        print("-" * 65)

        print(
            f"ball_id ordering inversions: "
            f"{ball_id_inversions:,}"
        )

        # ----------------------------------------------------
        # F. Validate coordinate ranges
        # ----------------------------------------------------

        invalid_overs, invalid_balls = (
            validate_delivery_coordinates(con)
        )

        print("\n5. DELIVERY COORDINATES")
        print("-" * 65)

        print(f"Negative overs: {invalid_overs:,}")
        print(f"Non-positive ball numbers: {invalid_balls:,}")

        # ----------------------------------------------------
        # G. Validate ball_id and coordinate mapping
        # ----------------------------------------------------

        (
            ball_id_mapping_conflicts,
            coordinate_mapping_conflicts
        ) = validate_composite_key_mapping(con)

        print("\n6. IDENTIFIER MAPPING")
        print("-" * 65)

        print(
            "ball_id -> over/ball conflicts: "
            f"{ball_id_mapping_conflicts:,}"
        )

        print(
            "over/ball -> ball_id conflicts: "
            f"{coordinate_mapping_conflicts:,}"
        )

        # ----------------------------------------------------
        # H. Enforce primary-key requirements
        # ----------------------------------------------------

        print("\n7. PRIMARY KEY DECISION")
        print("-" * 65)

        primary_key_failures = (
            null_key_components > 0
            or duplicate_groups > 0
            or invalid_overs > 0
            or invalid_balls > 0
        )

        if primary_key_failures:

            raise ValueError(
                "Composite delivery key validation failed. "
                "Identified table was not created."
            )

        print(
            "PASS: Composite key is complete and unique."
        )

        # ----------------------------------------------------
        # I. Create identified delivery table
        # ----------------------------------------------------

        con.execute(f"""
            CREATE OR REPLACE TABLE {TARGET_TABLE} AS

            SELECT
                *,

                CONCAT(
                    CAST(p_match AS VARCHAR), '|',
                    CAST(inns AS VARCHAR), '|',
                    CAST(over AS VARCHAR), '|',
                    CAST(ball AS VARCHAR)
                ) AS delivery_id

            FROM {SOURCE_TABLE}
        """)

        # ----------------------------------------------------
        # J. Post-creation validation
        # ----------------------------------------------------

        target_rows = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {TARGET_TABLE}
        """)

        null_delivery_ids = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM {TARGET_TABLE}
            WHERE delivery_id IS NULL
        """)

        duplicate_delivery_groups = get_scalar(con, f"""
            SELECT COUNT(*)
            FROM (
                SELECT delivery_id
                FROM {TARGET_TABLE}
                GROUP BY delivery_id
                HAVING COUNT(*) > 1
            ) duplicates
        """)

        if target_rows != source_rows:
            raise ValueError(
                "Identified table row count differs from source."
            )

        if null_delivery_ids > 0:
            raise ValueError(
                "Identified table contains NULL delivery IDs."
            )

        if duplicate_delivery_groups > 0:
            raise ValueError(
                "Identified table contains duplicate delivery IDs."
            )

        # ----------------------------------------------------
        # K. Final report
        # ----------------------------------------------------

        print("\n8. IDENTIFIED TABLE VALIDATION")
        print("-" * 65)

        print(f"Target table: {TARGET_TABLE}")
        print(f"Rows: {target_rows:,}")
        print("Delivery ID NULLs: 0")
        print("Duplicate delivery ID groups: 0")

        print("\nPASS: Identified delivery table created.")

        # ----------------------------------------------------
        # L. ball_id assessment
        # ----------------------------------------------------

        ball_id_reliable = (
            null_ball_ids == 0
            and ball_id_duplicate_groups == 0
            and ball_id_inversions == 0
            and ball_id_mapping_conflicts == 0
            and coordinate_mapping_conflicts == 0
        )

        print("\nALTERNATIVE KEY ASSESSMENT")
        print("-" * 65)

        if ball_id_reliable:
            print(
                "ball_id is complete, unique and sequence-consistent "
                "within match innings."
            )
        else:
            print(
                "WARNING: ball_id does not satisfy all alternative "
                "key checks. Retain the composite key as primary."
            )

        print("\n" + "=" * 65)
        print("DELIVERY IDENTITY VALIDATION COMPLETED")
        print("=" * 65)

    finally:

        con.close()


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    build_identified_table()

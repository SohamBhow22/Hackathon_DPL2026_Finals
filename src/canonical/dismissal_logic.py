
from pathlib import Path

import duckdb


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "IDENTIFIED_IPL_DELIVERIES"
TARGET_TABLE = "EVENT_IPL_DELIVERIES"


# ============================================================
# 1. DISMISSAL CLASSIFICATION RULES
# ============================================================

RETIRED_HURT = "retired not out (hurt)"

BOWLER_CREDITED_DISMISSALS = [
    "bowled",
    "caught",
    "leg before wicket",
    "stumped",
    "hit wicket"
]

EXPECTED_DISMISSAL_TYPES = [
    "bowled",
    "caught",
    "hit wicket",
    "leg before wicket",
    "obstructing the field",
    "retired not out (hurt)",
    "retired out",
    "run out",
    "stumped"
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_scalar(con, query):
    return con.execute(query).fetchone()[0]


def validate_source_data(con):

    # Check that the source out flag is populated.
    null_out_flags = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE out IS NULL
    """)

    # Check that every recorded out event has a dismissal type.
    missing_dismissal_types = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE out = TRUE
          AND dismissal IS NULL
    """)

    # Check that every recorded out event has a dismissed player.
    missing_dismissed_players = get_scalar(con, f"""
        SELECT COUNT(*)
        FROM {SOURCE_TABLE}
        WHERE out = TRUE
          AND p_out IS NULL
    """)

    # Check for unrecognised dismissal categories.
    unknown_types = con.execute(f"""
        SELECT
            DISTINCT LOWER(TRIM(dismissal)) AS dismissal_type

        FROM {SOURCE_TABLE}

        WHERE out = TRUE
          AND LOWER(TRIM(dismissal)) NOT IN (
              SELECT UNNEST(?)
          )

        ORDER BY dismissal_type
    """, [EXPECTED_DISMISSAL_TYPES]).fetchall()

    return (
        null_out_flags,
        missing_dismissal_types,
        missing_dismissed_players,
        unknown_types
    )


# ============================================================
# 3. BUILD EVENT-LEVEL TABLE
# ============================================================

def build_dismissal_logic():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 70)
        print("CRICKET DISMISSAL AND WICKET CLASSIFICATION")
        print("=" * 70)

        # ----------------------------------------------------
        # A. Validate source dismissal information
        # ----------------------------------------------------

        (
            null_out_flags,
            missing_dismissal_types,
            missing_dismissed_players,
            unknown_types
        ) = validate_source_data(con)

        print("\n1. SOURCE DATA VALIDATION")
        print("-" * 70)

        print(f"NULL out flags: {null_out_flags:,}")
        print(
            f"Missing dismissal types: "
            f"{missing_dismissal_types:,}"
        )
        print(
            f"Missing dismissed player IDs: "
            f"{missing_dismissed_players:,}"
        )
        print(f"Unknown dismissal categories: {len(unknown_types):,}")

        if unknown_types:
            print("Unrecognised categories:", unknown_types)

        if (
            null_out_flags > 0
            or missing_dismissal_types > 0
            or missing_dismissed_players > 0
            or len(unknown_types) > 0
        ):
            raise ValueError(
                "Source dismissal validation failed."
            )

        print("PASS: Source dismissal information is complete.")

        # ----------------------------------------------------
        # B. Create event-level table
        # ----------------------------------------------------

        con.execute(f"""
            CREATE OR REPLACE TABLE {TARGET_TABLE} AS

            SELECT

                *,

                -- Preserve the original source out flag.
                out AS source_out_flag,

                -- Identify source-recorded dismissal events.
                COALESCE(out, FALSE)
                    AS is_recorded_out_event,

                -- Retired hurt does not increment wicket count.
                (
                    COALESCE(out, FALSE)
                    AND LOWER(TRIM(dismissal)) = ?
                ) AS is_retired_not_out_hurt,

                -- Actual innings wicket increment.
                (
                    COALESCE(out, FALSE)
                    AND LOWER(TRIM(dismissal)) <> ?
                ) AS is_wicket,

                -- Dismissal attributed to the bowler.
                (
                    COALESCE(out, FALSE)
                    AND LOWER(TRIM(dismissal)) IN (
                        SELECT UNNEST(?)
                    )
                ) AS is_bowler_credited_wicket,

                -- Preserve dismissed player attribution.
                CASE
                    WHEN out = TRUE THEN p_out
                    ELSE NULL
                END AS dismissed_player_id,

                -- Identify dismissed player differing from striker.
                (
                    out = TRUE
                    AND p_out <> p_bat
                ) AS is_dismissed_player_not_striker

            FROM {SOURCE_TABLE}
        """, [
            RETIRED_HURT,
            RETIRED_HURT,
            BOWLER_CREDITED_DISMISSALS
        ])

        # ----------------------------------------------------
        # C. Event count reconciliation
        # ----------------------------------------------------

        counts = con.execute(f"""
            SELECT

                COUNT(*) AS total_deliveries,

                COUNT(*) FILTER (
                    WHERE is_recorded_out_event
                ) AS dismissal_events,

                COUNT(*) FILTER (
                    WHERE is_retired_not_out_hurt
                ) AS retired_hurt_events,

                COUNT(*) FILTER (
                    WHERE is_wicket
                ) AS actual_wickets,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                ) AS bowler_credited_wickets,

                COUNT(*) FILTER (
                    WHERE is_dismissed_player_not_striker
                ) AS dismissed_player_not_striker

            FROM {TARGET_TABLE}
        """).df()

        print("\n2. DISMISSAL EVENT SUMMARY")
        print("-" * 70)
        print(counts.to_string(index=False))

        # ----------------------------------------------------
        # D. Dismissal category reconciliation
        # ----------------------------------------------------

        category_summary = con.execute(f"""
            SELECT

                LOWER(TRIM(dismissal)) AS dismissal_type,

                COUNT(*) AS dismissal_events,

                COUNT(*) FILTER (
                    WHERE is_wicket
                ) AS actual_wickets,

                COUNT(*) FILTER (
                    WHERE is_bowler_credited_wicket
                ) AS bowler_credited_wickets

            FROM {TARGET_TABLE}

            WHERE is_recorded_out_event

            GROUP BY LOWER(TRIM(dismissal))

            ORDER BY dismissal_type
        """).df()

        print("\n3. DISMISSAL CATEGORY SUMMARY")
        print("-" * 70)
        print(category_summary.to_string(index=False))

        # ----------------------------------------------------
        # E. Innings-level wicket reconciliation
        # ----------------------------------------------------

        mismatches = con.execute(f"""
            WITH calculated AS (

                SELECT
                    p_match,
                    inns,

                    COUNT(*) FILTER (
                        WHERE is_wicket
                    ) AS calculated_wickets

                FROM {TARGET_TABLE}

                GROUP BY p_match, inns
            ),

            source_totals AS (

                SELECT
                    p_match,
                    inns,
                    MAX(inns_wkts) AS source_terminal_wickets

                FROM {TARGET_TABLE}

                GROUP BY p_match, inns
            )

            SELECT

                c.p_match,
                c.inns,
                c.calculated_wickets,
                s.source_terminal_wickets,

                c.calculated_wickets
                    - s.source_terminal_wickets
                    AS wicket_difference

            FROM calculated c

            JOIN source_totals s
                USING (p_match, inns)

            WHERE c.calculated_wickets
                <> s.source_terminal_wickets

            ORDER BY c.p_match, c.inns
        """).df()

        print("\n4. INNINGS-LEVEL WICKET RECONCILIATION")
        print("-" * 70)

        if mismatches.empty:
            print("PASS: All innings reconcile.")
        else:
            print(mismatches.to_string(index=False))
            raise ValueError(
                "Innings-level wicket reconciliation failed."
            )

        # ----------------------------------------------------
        # F. Global reconciliation assertions
        # ----------------------------------------------------

        total_events = int(
            counts["dismissal_events"].iloc[0]
        )

        retired_hurt = int(
            counts["retired_hurt_events"].iloc[0]
        )

        actual_wickets = int(
            counts["actual_wickets"].iloc[0]
        )

        bowler_wickets = int(
            counts["bowler_credited_wickets"].iloc[0]
        )

        if total_events - retired_hurt != actual_wickets:
            raise ValueError(
                "Global dismissal-to-wicket reconciliation failed."
            )

        if bowler_wickets > actual_wickets:
            raise ValueError(
                "Bowler-credited wickets exceed actual wickets."
            )

        # ----------------------------------------------------
        # G. Post-creation table validation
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
                "Event table row count differs from source."
            )

        print("\n5. FINAL VALIDATION")
        print("-" * 70)

        print(f"Source rows: {source_rows:,}")
        print(f"Event table rows: {target_rows:,}")
        print("Innings wicket mismatches: 0")
        print("Unknown dismissal categories: 0")

        print("\nPASS: Dismissal logic successfully validated.")

    finally:

        con.close()


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":
    build_dismissal_logic()

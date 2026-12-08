
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "IDENTIFIED_IPL_DELIVERIES"


def profile_dismissal_types():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 75)
        print("DISMISSAL TYPE PROFILING")
        print("=" * 75)

        # ------------------------------------------------
        # 1. Source out flag and dismissal categories
        # ------------------------------------------------

        categories = con.execute(f"""
            SELECT
                out,
                COALESCE(
                    LOWER(TRIM(dismissal)),
                    '<NULL>'
                ) AS dismissal_type,

                COUNT(*) AS delivery_count,

                COUNT(p_out) AS records_with_p_out,

                COUNT(*) FILTER (
                    WHERE p_out IS NULL
                ) AS records_without_p_out,

                COUNT(*) FILTER (
                    WHERE p_out <> p_bat
                ) AS dismissed_player_differs_from_striker

            FROM {SOURCE_TABLE}

            GROUP BY
                out,
                COALESCE(
                    LOWER(TRIM(dismissal)),
                    '<NULL>'
                )

            ORDER BY
                out DESC,
                delivery_count DESC
        """).df()

        print("\n1. DISMISSAL CATEGORY BREAKDOWN")
        print("-" * 75)

        print(categories.to_string(index=False))

        # ------------------------------------------------
        # 2. All records marked out
        # ------------------------------------------------

        out_records = con.execute(f"""
            SELECT
                COUNT(*) AS total_out_records,

                COUNT(*) FILTER (
                    WHERE dismissal IS NULL
                ) AS missing_dismissal_type,

                COUNT(*) FILTER (
                    WHERE p_out IS NULL
                ) AS missing_dismissed_player,

                COUNT(*) FILTER (
                    WHERE p_out <> p_bat
                ) AS non_striker_dismissals

            FROM {SOURCE_TABLE}

            WHERE out = TRUE
        """).df()

        print("\n2. SOURCE OUT-FLAG SUMMARY")
        print("-" * 75)

        print(out_records.to_string(index=False))

        # ------------------------------------------------
        # 3. Innings-level wicket reconciliation
        # ------------------------------------------------

        reconciliation = con.execute(f"""
            WITH calculated AS (

                SELECT
                    p_match,
                    inns,
                    COUNT(*) FILTER (
                        WHERE out = TRUE
                          AND COALESCE(
                              LOWER(TRIM(dismissal)),
                              ''
                          ) <> 'retired not out (hurt)'
                    ) AS calculated_wickets

                FROM {SOURCE_TABLE}

                GROUP BY p_match, inns
            ),

            source_totals AS (

                SELECT
                    p_match,
                    inns,
                    MAX(inns_wkts) AS source_terminal_wickets

                FROM {SOURCE_TABLE}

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

            ORDER BY
                c.p_match,
                c.inns
        """).df()

        print("\n3. INNINGS-LEVEL WICKET MISMATCHES")
        print("-" * 75)

        if reconciliation.empty:
            print("No innings-level wicket mismatches.")
        else:
            print(reconciliation.to_string(index=False))

        print(
            f"\nTotal mismatching innings: "
            f"{len(reconciliation)}"
        )

    finally:

        con.close()


if __name__ == "__main__":
    profile_dismissal_types()

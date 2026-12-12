
from pathlib import Path

import duckdb


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retention"
    / "projection_audit"
)

SOURCE_TABLE = "RETENTION_PROJECTION_SENSITIVITY"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# A candidate should appear only once for each focal-player
# comparison, context and projection method.
COMPARISON_KEYS = [
    "season",
    "discipline",
    "metric",
    "context_type",
    "context_value",
    "player_role",
    "focal_player_id",
    "projection_method",
]

DUPLICATE_KEYS = COMPARISON_KEYS + [
    "alternative_player_id"
]


def export_query(con, query, output_name):
    """Execute a query and export its result to CSV."""

    output_path = OUTPUT_DIR / output_name

    df = con.execute(query).df()
    df.to_csv(output_path, index=False)

    print(f"{output_name}: {len(df):,} rows")

    return df


def validate_source(con):
    """Validate that the source table and required columns exist."""

    tables = {
        row[0]
        for row in con.execute("SHOW TABLES").fetchall()
    }

    if SOURCE_TABLE not in tables:
        raise RuntimeError(
            f"Source table not found: {SOURCE_TABLE}"
        )

    columns = {
        row[0]
        for row in con.execute(
            f"DESCRIBE {SOURCE_TABLE}"
        ).fetchall()
    }

    required_columns = set(
        DUPLICATE_KEYS
        + [
            "sensitivity_rank",
            "sensitivity_pvar",
            "alternative_phase_exposure_balls",
            "focal_phase_exposure_balls",
            "raw_exposure_multiplier",
            "effective_multiplier",
        ]
    )

    missing = required_columns - columns

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    total_rows = con.execute(
        f"SELECT COUNT(*) FROM {SOURCE_TABLE}"
    ).fetchone()[0]

    print(f"Source table: {SOURCE_TABLE}")
    print(f"Source records: {total_rows:,}")

    return total_rows


# ============================================================
# QUERY A — DUPLICATE CANDIDATE RECORDS
# ============================================================

def audit_duplicates(con):

    print("\n" + "=" * 75)
    print("QUERY A — DUPLICATE CANDIDATE AUDIT")
    print("=" * 75)

    # One row per duplicate candidate group.
    duplicate_groups_query = f"""
        SELECT
            {", ".join(DUPLICATE_KEYS)},

            COUNT(*) AS duplicate_row_count,

            COUNT(DISTINCT sensitivity_pvar)
                AS distinct_sensitivity_values,

            COUNT(DISTINCT alternative_phase_exposure_balls)
                AS distinct_candidate_exposures,

            MIN(sensitivity_pvar)
                AS minimum_sensitivity_pvar,

            MAX(sensitivity_pvar)
                AS maximum_sensitivity_pvar,

            MIN(alternative_phase_exposure_balls)
                AS minimum_candidate_exposure,

            MAX(alternative_phase_exposure_balls)
                AS maximum_candidate_exposure

        FROM {SOURCE_TABLE}

        GROUP BY {", ".join(DUPLICATE_KEYS)}

        HAVING COUNT(*) > 1

        ORDER BY
            duplicate_row_count DESC,
            season,
            focal_player_id
    """

    duplicate_groups = export_query(
        con,
        duplicate_groups_query,
        "query_a_duplicate_groups.csv",
    )

    # Summary: number of duplicate groups and affected rows.
    duplicate_summary_query = f"""
        WITH duplicate_groups AS (

            SELECT
                {", ".join(DUPLICATE_KEYS)},
                COUNT(*) AS row_count

            FROM {SOURCE_TABLE}

            GROUP BY {", ".join(DUPLICATE_KEYS)}

            HAVING COUNT(*) > 1
        )

        SELECT
            COUNT(*) AS duplicate_groups,

            COALESCE(
                SUM(row_count),
                0
            ) AS rows_in_duplicate_groups,

            COALESCE(
                SUM(row_count - 1),
                0
            ) AS excess_duplicate_rows

        FROM duplicate_groups
    """

    summary = export_query(
        con,
        duplicate_summary_query,
        "query_a_duplicate_summary.csv",
    )

    print("\nDuplicate summary:")
    print(summary.to_string(index=False))

    return duplicate_groups, summary


# ============================================================
# QUERY B — RANKING TIES
# ============================================================

def audit_ranking_ties(con):

    print("\n" + "=" * 75)
    print("QUERY B — RANKING TIE AUDIT")
    print("=" * 75)

    # A tie group consists of multiple candidates receiving
    # the same rank within the same focal-player comparison.
    tie_keys = COMPARISON_KEYS + [
        "sensitivity_rank"
    ]

    tie_groups_query = f"""
        SELECT
            {", ".join(tie_keys)},

            COUNT(*) AS candidates_at_rank,

            COUNT(DISTINCT alternative_player_id)
                AS distinct_candidate_players,

            COUNT(DISTINCT sensitivity_pvar)
                AS distinct_sensitivity_values,

            MIN(sensitivity_pvar)
                AS minimum_sensitivity_pvar,

            MAX(sensitivity_pvar)
                AS maximum_sensitivity_pvar,

            MAX(sensitivity_pvar)
                - MIN(sensitivity_pvar)
                AS sensitivity_value_spread,

            CASE

                WHEN COUNT(DISTINCT sensitivity_pvar) = 1
                    THEN 'Exact equal-PVAR tie'

                ELSE 'Different PVAR values share rank'

            END AS tie_type

        FROM {SOURCE_TABLE}

        WHERE sensitivity_rank IS NOT NULL

        GROUP BY {", ".join(tie_keys)}

        HAVING COUNT(*) > 1

        ORDER BY
            candidates_at_rank DESC,
            season,
            focal_player_id,
            sensitivity_rank
    """

    tie_groups = export_query(
        con,
        tie_groups_query,
        "query_b_tie_groups.csv",
    )

    # Summary split by tie type and projection method.
    tie_summary_query = f"""
        WITH tie_groups AS (

            SELECT
                {", ".join(tie_keys)},

                COUNT(*) AS candidate_count,

                COUNT(DISTINCT alternative_player_id)
                    AS distinct_candidate_players,

                COUNT(DISTINCT sensitivity_pvar)
                    AS distinct_sensitivity_values

            FROM {SOURCE_TABLE}

            WHERE sensitivity_rank IS NOT NULL

            GROUP BY {", ".join(tie_keys)}

            HAVING COUNT(*) > 1
        ),

        classified AS (

            SELECT
                *,

                CASE

                    WHEN distinct_sensitivity_values = 1
                        THEN 'Exact equal-PVAR tie'

                    ELSE 'Different PVAR values share rank'

                END AS tie_type

            FROM tie_groups
        )

        SELECT
            projection_method,
            tie_type,

            COUNT(*) AS tied_rank_groups,

            SUM(candidate_count)
                AS candidate_rows_in_tied_groups,

            SUM(
                candidate_count - 1
            ) AS excess_rows_over_one_per_rank

        FROM classified

        GROUP BY
            projection_method,
            tie_type

        ORDER BY
            projection_method,
            tie_type
    """

    summary = export_query(
        con,
        tie_summary_query,
        "query_b_tie_summary.csv",
    )

    print("\nTie summary:")
    print(summary.to_string(index=False))

    # Detailed candidate rows belonging to tied ranks.
    tie_details_query = f"""
        WITH tied_ranks AS (

            SELECT
                {", ".join(tie_keys)}

            FROM {SOURCE_TABLE}

            WHERE sensitivity_rank IS NOT NULL

            GROUP BY {", ".join(tie_keys)}

            HAVING COUNT(*) > 1
        )

        SELECT
            s.season,
            s.discipline,
            s.metric,
            s.context_type,
            s.context_value,
            s.player_role,
            s.focal_player_id,
            s.focal_player_name,
            s.projection_method,
            s.sensitivity_rank,

            s.alternative_player_id,
            s.alternative_player_name,

            s.sensitivity_pvar,
            s.alternative_observed_pvar,

            s.focal_phase_exposure_balls,
            s.alternative_phase_exposure_balls,

            s.raw_exposure_multiplier,
            s.effective_multiplier,

            s.alternative_shrinkage_weight,
            s.alternative_uncertainty_status

        FROM {SOURCE_TABLE} s

        INNER JOIN tied_ranks t

            USING ({", ".join(tie_keys)})

        ORDER BY
            s.season,
            s.focal_player_id,
            s.projection_method,
            s.sensitivity_rank,
            s.sensitivity_pvar DESC,
            s.alternative_player_id
    """

    details = export_query(
        con,
        tie_details_query,
        "query_b_tie_details.csv",
    )

    return tie_groups, summary, details


# ============================================================
# MAIN
# ============================================================

def main():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    print("=" * 75)
    print("RETENTION PROJECTION DUPLICATE AND TIE AUDIT")
    print("=" * 75)

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:

        validate_source(con)

        duplicate_groups, duplicate_summary = (
            audit_duplicates(con)
        )

        tie_groups, tie_summary, tie_details = (
            audit_ranking_ties(con)
        )

        print("\n" + "=" * 75)
        print("AUDIT COMPLETE")
        print("=" * 75)

        print(
            f"Duplicate groups: {len(duplicate_groups):,}"
        )

        print(
            f"Tied rank groups: {len(tie_groups):,}"
        )

        print(
            f"Detailed tied candidate rows: {len(tie_details):,}"
        )

        print(f"\nOutput directory:\n{OUTPUT_DIR}")

    finally:
        con.close()


if __name__ == "__main__":
    main()

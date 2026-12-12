
from pathlib import Path
from datetime import datetime, timezone

import duckdb
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_FILES = {
    "BATTER_TEMPORAL_PREDICTIONS": (
        "data/processed/temporal_validation/"
        "batter_temporal_predictions.csv"
    ),
    "BOWLER_TEMPORAL_PREDICTIONS": (
        "data/processed/temporal_validation/"
        "bowler_temporal_predictions.csv"
    ),
    "TEMPORAL_VALIDATION_METRICS": (
        "data/processed/temporal_validation/"
        "temporal_validation_metrics.csv"
    ),
    "BATTER_PHASE_SHRINKAGE": (
        "data/processed/empirical_shrinkage/"
        "batter_phase_shrinkage.csv"
    ),
    "BOWLER_PHASE_SHRINKAGE": (
        "data/processed/empirical_shrinkage/"
        "bowler_phase_shrinkage.csv"
    ),
    "BATTER_PHASE_UNCERTAINTY": (
        "data/processed/match_level_uncertainty/"
        "batter_phase_uncertainty.csv"
    ),
    "BOWLER_PHASE_UNCERTAINTY": (
        "data/processed/match_level_uncertainty/"
        "bowler_phase_uncertainty.csv"
    ),
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def table_exists(con, table_name):

    return con.execute("""
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
    """, [table_name]).fetchone()[0] > 0


def print_table_schema(con, table_name):

    columns = con.execute(
        f"DESCRIBE {table_name}"
    ).fetchall()

    print(f"\n{table_name}")
    print("-" * 75)

    for column in columns:
        print(f"{column[0]:40} {column[1]}")


# =========================================================
# IMPORT ANALYTICAL DATA
# =========================================================

def import_analytical_data(con):

    registry = []

    print("\nIMPORTING ANALYTICAL DATA")
    print("-" * 75)

    for table_name, relative_path in SOURCE_FILES.items():

        source_path = PROJECT_ROOT / relative_path

        print(f"\nImporting: {table_name}")

        if not source_path.exists():

            print("  SKIPPED - source file not found")
            continue

        # Remove the previous derived table, if present.
        con.execute(
            f"DROP TABLE IF EXISTS {table_name}"
        )

        # Read source data and create a DuckDB table.
        relation = con.from_csv_auto(
            str(source_path),
            header=True
        )

        relation.create(table_name)

        row_count = con.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        registry.append({
            "table_name": table_name,
            "source_file": relative_path,
            "row_count": row_count,
            "loaded_at_utc": datetime.now(timezone.utc)
        })

        print(f"  Loaded rows: {row_count:,}")

    return registry


# =========================================================
# CREATE IMPORT REGISTRY
# =========================================================

def create_import_registry(con, registry):

    if not registry:
        print("\nNo source tables were imported.")
        return

    registry_df = pd.DataFrame(registry)

    con.register(
        "validation_registry_df",
        registry_df
    )

    try:

        con.execute("""
            CREATE OR REPLACE TABLE
            VALIDATION_IMPORT_REGISTRY AS

            SELECT *
            FROM validation_registry_df
        """)

    finally:

        con.unregister(
            "validation_registry_df"
        )

    print("\nVALIDATION_IMPORT_REGISTRY created successfully.")


# =========================================================
# DISPLAY IMPORT SUMMARY
# =========================================================

def print_import_summary(con):

    print("\n" + "=" * 75)
    print("IMPORTED TABLE SUMMARY")
    print("=" * 75)

    for table_name in SOURCE_FILES:

        if table_exists(con, table_name):

            row_count = con.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]

            print(
                f"{table_name:40} {row_count:>10,} rows"
            )

        else:

            print(
                f"{table_name:40} NOT AVAILABLE"
            )


# =========================================================
# DISPLAY PREDICTION TABLE SCHEMAS
# =========================================================

def print_prediction_schemas(con):

    print("\n" + "=" * 75)
    print("PREDICTION TABLE SCHEMAS")
    print("=" * 75)

    prediction_tables = [
        "BATTER_TEMPORAL_PREDICTIONS",
        "BOWLER_TEMPORAL_PREDICTIONS"
    ]

    for table_name in prediction_tables:

        if table_exists(con, table_name):

            print_table_schema(
                con,
                table_name
            )


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("VALIDATION DATA WORKSPACE SETUP")
    print("=" * 75)

    if not DB_PATH.exists():

        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH))

    try:

        registry = import_analytical_data(con)

        create_import_registry(
            con,
            registry
        )

        print_import_summary(con)

        print_prediction_schemas(con)

        print("\n" + "=" * 75)
        print("VALIDATION DATA SETUP COMPLETE")
        print("=" * 75)

        print(
            f"Successfully imported: {len(registry)} tables"
        )

        print(
            f"Database: {DB_PATH.name}"
        )

    finally:

        con.close()


if __name__ == "__main__":
    main()

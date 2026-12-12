
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

TARGET_TABLES = [
    "BATTER_CONTEXT_EXPECTATIONS",
    "BOWLER_CONTEXT_EXPECTATIONS",
    "BATTER_PHASE_SHRINKAGE",
    "BOWLER_PHASE_SHRINKAGE",
    "BATTER_PHASE_UNCERTAINTY",
    "BOWLER_PHASE_UNCERTAINTY",
    "BATTER_PLAYER_CONTEXT_METRICS",
    "BOWLER_PLAYER_CONTEXT_METRICS",
    "BATTER_CONTEXT_EXPOSURE",
    "BOWLER_CONTEXT_EXPOSURE",
]


def get_table_names(con):
    return {
        row[0]
        for row in con.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            """
        ).fetchall()
    }


def inspect_table(con, table_name):
    print("\n" + "=" * 100)
    print(table_name)
    print("=" * 100)

    schema = con.execute(
        f'DESCRIBE SELECT * FROM "{table_name}"'
    ).fetchdf()

    print("\nSCHEMA")
    print("-" * 100)
    print(schema.to_string(index=False))

    row_count = con.execute(
        f'SELECT COUNT(*) FROM "{table_name}"'
    ).fetchone()[0]

    print(f"\nROW COUNT: {row_count:,}")

    if row_count == 0:
        print("Table is empty.")
        return

    print("\nSAMPLE RECORDS")
    print("-" * 100)
    sample = con.execute(
        f'SELECT * FROM "{table_name}" LIMIT 3'
    ).fetchdf()

    print(sample.to_string(index=False))

    print("\nNULL COUNTS")
    print("-" * 100)

    null_expressions = ", ".join(
        f'COUNT(*) FILTER (WHERE "{column}" IS NULL) AS "{column}"'
        for column in schema["column_name"]
    )

    null_counts = con.execute(
        f"""
        SELECT {null_expressions}
        FROM "{table_name}"
        """
    ).fetchdf()

    null_summary = []

    for column in schema["column_name"]:
        count = int(null_counts.iloc[0][column])

        if count > 0:
            null_summary.append(
                {"column": column, "null_count": count}
            )

    if null_summary:
        print(
            __import__("pandas")
            .DataFrame(null_summary)
            .to_string(index=False)
        )
    else:
        print("No null values.")


def main():
    print("=" * 100)
    print("BENCHMARK DATA SCHEMA AND INTEGRITY AUDIT")
    print("=" * 100)

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        available_tables = get_table_names(con)

        missing_tables = [
            table
            for table in TARGET_TABLES
            if table not in available_tables
        ]

        print("\nTABLE AVAILABILITY")
        print("-" * 100)

        for table in TARGET_TABLES:
            status = (
                "AVAILABLE"
                if table in available_tables
                else "NOT FOUND"
            )
            print(f"{table:<40} {status}")

        for table in TARGET_TABLES:
            if table in available_tables:
                inspect_table(con, table)

        print("\n" + "=" * 100)
        print("AUDIT SUMMARY")
        print("=" * 100)
        print(f"Tables requested: {len(TARGET_TABLES)}")
        print(
            f"Tables available: "
            f"{len(TARGET_TABLES) - len(missing_tables)}"
        )
        print(f"Tables missing: {len(missing_tables)}")

        if missing_tables:
            print("Missing:", ", ".join(missing_tables))

        print("\nSCHEMA AUDIT COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()

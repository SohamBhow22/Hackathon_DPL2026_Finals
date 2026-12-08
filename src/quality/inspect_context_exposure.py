
import duckdb

DB_PATH = "data/dpl.duckdb"

TABLES = [
    "BATTER_CONTEXT_EXPOSURE",
    "BOWLER_CONTEXT_EXPOSURE",
]

con = duckdb.connect(DB_PATH, read_only=True)

try:
    for table in TABLES:
        print("\n" + "=" * 80)
        print(f"TABLE: {table}")
        print("=" * 80)

        schema = con.execute(
            f"DESCRIBE SELECT * FROM {table}"
        ).fetchdf()

        print("\nSCHEMA")
        print(schema.to_string(index=False))

        print("\nSAMPLE RECORDS")
        sample = con.execute(
            f"SELECT * FROM {table} LIMIT 5"
        ).fetchdf()

        print(sample.to_string(index=False))

        print("\nCONTEXT TYPE COUNTS")
        counts = con.execute(
            f"""
            SELECT
                context_type,
                COUNT(*) AS records,
                COUNT(DISTINCT player_id) AS players
            FROM {table}
            GROUP BY context_type
            ORDER BY context_type
            """
        ).fetchdf()

        print(counts.to_string(index=False))

finally:
    con.close()

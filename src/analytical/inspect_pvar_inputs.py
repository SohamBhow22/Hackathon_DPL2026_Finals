
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

RELEVANT_KEYWORDS = (
    "PLAYER",
    "CONTEXT",
    "BENCHMARK",
    "UNCERTAINTY",
    "SHRINKAGE",
    "ROLE",
    "TEMPORAL",
)

EXPECTED_TABLES = [
    "PLAYER_SEASON_ROLE_CLASSIFICATION",
    "PLAYER_SEASON_BATTING_PROFILE",
    "PLAYER_SEASON_BOWLING_PROFILE",
    "BATTER_PLAYER_CONTEXT_METRICS",
    "BOWLER_PLAYER_CONTEXT_METRICS",
    "BATTER_CONTEXT_EXPECTATIONS",
    "BOWLER_CONTEXT_EXPECTATIONS",
    "PLAYER_BENCHMARK_ROBUSTNESS_LOO",
    "BENCHMARK_POPULATION_UNCERTAINTY",
    "BATTER_PHASE_UNCERTAINTY",
    "BOWLER_PHASE_UNCERTAINTY",
    "BATTER_TEMPORAL_PREDICTIONS",
    "BOWLER_TEMPORAL_PREDICTIONS",
]


def quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        tables = con.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """).fetchdf()["table_name"].tolist()

        table_set = set(tables)

        print("=" * 85)
        print("PVAR INPUT INVENTORY")
        print("=" * 85)
        print(f"Database: {DB_PATH}")
        print(f"Total tables: {len(tables)}")

        relevant = [
            table
            for table in tables
            if any(
                keyword in table.upper()
                for keyword in RELEVANT_KEYWORDS
            )
        ]

        print("\nRELEVANT TABLES")
        for table in relevant:
            print(f"  {table}")

        print("\nEXPECTED INPUT TABLES")
        for table in EXPECTED_TABLES:
            status = "FOUND" if table in table_set else "MISSING"
            print(f"  {status:7} {table}")

        print("\nTABLE DETAILS")

        for table in relevant:
            quoted_table = quote_identifier(table)

            row_count = con.execute(
                f"SELECT COUNT(*) FROM {quoted_table}"
            ).fetchone()[0]

            schema = con.execute("""
                SELECT
                    column_name,
                    data_type
                FROM information_schema.columns
                WHERE table_schema = 'main'
                  AND table_name = ?
                ORDER BY ordinal_position
            """, [table]).fetchdf()

            print("\n" + "-" * 85)
            print(f"{table} | Rows: {row_count:,}")
            print("-" * 85)

            for row in schema.itertuples(index=False):
                print(f"  {row.column_name:<42} {row.data_type}")

        print("\nSEASON COVERAGE")

        for table in [
            "PLAYER_SEASON_ROLE_CLASSIFICATION",
            "PLAYER_SEASON_BATTING_PROFILE",
            "PLAYER_SEASON_BOWLING_PROFILE",
        ]:
            if table not in table_set:
                continue

            columns = {
                row[0]
                for row in con.execute("""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'main'
                      AND table_name = ?
                """, [table]).fetchall()
            }

            if "season" not in columns:
                continue

            result = con.execute(
                f"""
                SELECT season, COUNT(*) AS records
                FROM {quote_identifier(table)}
                GROUP BY season
                ORDER BY season
                """
            ).fetchdf()

            print(f"\n{table}")
            print(result.to_string(index=False))

        print("\nPASS: PVAR input inventory completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

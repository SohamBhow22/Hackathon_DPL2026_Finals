
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"


def main():

    con = duckdb.connect(
        database=str(DB_PATH),
        read_only=True,
    )

    try:
        tables = con.execute("""
            SELECT
                table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """).fetchdf()

        print("\nAVAILABLE TABLES")
        print("=" * 70)

        print(tables.to_string(index=False))

        relevant_tables = [
            "IPL_ANALYTICAL_DELIVERIES",
            "PLAYER_SEASON_BATTING_PROFILE",
            "PLAYER_SEASON_BOWLING_PROFILE",
            "PLAYER_SEASON_PHASE_BATTING",
            "PLAYER_SEASON_PHASE_BOWLING",
            "PLAYER_SEASON_BATTING_POSITION",
            "PLAYER_SEASON_OPPOSITION_BATTING",
            "PLAYER_SEASON_OPPOSITION_BOWLING",
            "PLAYER_SEASON_MATCHES",
            "PLAYER_SEASON_COVERAGE",
            "VENUE_INNINGS_PROFILE",
            "VENUE_SEASON_PROFILE",
            "VENUE_PHASE_PROFILE",
        ]

        for table in relevant_tables:

            exists = con.execute("""
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE table_schema = 'main'
                  AND table_name = ?
            """, [table]).fetchone()[0]

            if not exists:
                print(f"\nTABLE NOT FOUND: {table}")
                continue

            print("\n" + "=" * 70)
            print(f"TABLE: {table}")
            print("=" * 70)

            schema = con.execute(
                f"DESCRIBE {table}"
            ).fetchdf()

            print(schema.to_string(index=False))

            row_count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"\nRow count: {row_count:,}")

    finally:
        con.close()


if __name__ == "__main__":
    main()

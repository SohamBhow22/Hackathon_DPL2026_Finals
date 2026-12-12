
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

TABLES = [
    "BATTER_PLAYER_CONTEXT_METRICS",
    "BOWLER_PLAYER_CONTEXT_METRICS",
    "PLAYER_SEASON_ROLE_CLASSIFICATION",
    "PLAYER_SEASON_BATTING_PROFILE",
    "PLAYER_SEASON_BOWLING_PROFILE",
    "PLAYER_SEASON_PHASE_BATTING",
    "PLAYER_SEASON_PHASE_BOWLING",
    "PLAYER_SEASON_BATTING_POSITION",
]


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        available = con.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
            """
        ).fetchdf()

        available_names = set(available["table_name"])

        print("=" * 85)
        print("REPLACEMENT-POOL SOURCE SCHEMA INSPECTION")
        print("=" * 85)
        print(f"DuckDB: {DB_PATH}")

        for table in TABLES:
            print("\n" + "=" * 85)
            print(f"TABLE: {table}")
            print("=" * 85)

            if table not in available_names:
                print("NOT FOUND")
                continue

            schema = con.execute(
                f'DESCRIBE SELECT * FROM "{table}"'
            ).fetchdf()

            print("\nColumns:")
            print(schema.to_string(index=False))

            count = con.execute(
                f'SELECT COUNT(*) FROM "{table}"'
            ).fetchone()[0]

            print(f"\nRow count: {count:,}")

            sample = con.execute(
                f'SELECT * FROM "{table}" LIMIT 5'
            ).fetchdf()

            print("\nSample records:")
            print(sample.to_string(index=False))

            if "season" in schema["column_name"].tolist():
                seasons = con.execute(
                    f"""
                    SELECT season, COUNT(*) AS records
                    FROM "{table}"
                    GROUP BY season
                    ORDER BY season
                    """
                ).fetchdf()

                print("\nSeason coverage:")
                print(seasons.to_string(index=False))

    finally:
        con.close()


if __name__ == "__main__":
    main()

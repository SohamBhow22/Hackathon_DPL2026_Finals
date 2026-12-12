from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

tables = con.execute("""
    SELECT table_name
    FROM information_schema.tables
    WHERE table_schema = 'main'
      AND (
          table_name ILIKE '%PLAYER%SEASON%'
          OR table_name ILIKE '%ROLE%'
          OR table_name ILIKE '%TEMPORAL%'
          OR table_name ILIKE '%CONTEXT%METRIC%'
      )
    ORDER BY table_name
""").fetchall()

for (table_name,) in tables:
    print(f"\n{'=' * 75}")
    print(table_name)
    print("-" * 75)

    columns = con.execute("""
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'main'
          AND table_name = ?
        ORDER BY ordinal_position
    """, [table_name]).fetchall()

    for column, dtype in columns:
        print(f"{column:<45} {dtype}")

con.close()

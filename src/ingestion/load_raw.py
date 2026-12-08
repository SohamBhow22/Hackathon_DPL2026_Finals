
from pathlib import Path
import hashlib
from datetime import datetime, timezone

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "DPL_DataSet_2.csv"
)

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "dpl.duckdb"
)

EXPECTED_ROWS = 34_735
EXPECTED_COLUMNS = 57


# --------------------------------------------------
# 2. SOURCE FILE CHECKSUM
# --------------------------------------------------

def calculate_checksum(file_path: Path) -> str:

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 3. INGESTION
# --------------------------------------------------

def ingest_raw_data():

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE_FILE}"
        )

    checksum = calculate_checksum(SOURCE_FILE)

    df = pd.read_csv(SOURCE_FILE)

    print("Source file loaded successfully.")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    # Validate source dimensions
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Unexpected row count: {len(df)}"
        )

    if len(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected column count: {len(df.columns)}"
        )

    # Connect to DuckDB
    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # Create RAW table
        con.register("source_df", df)

        con.execute("""
            CREATE OR REPLACE TABLE RAW_IPL_DELIVERIES AS
            SELECT * FROM source_df
        """)

        # Record ingestion metadata
        con.execute("""
            CREATE TABLE IF NOT EXISTS INGESTION_METADATA (
                source_file VARCHAR,
                checksum_sha256 VARCHAR,
                row_count BIGINT,
                column_count INTEGER,
                ingestion_timestamp TIMESTAMP,
                target_table VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO INGESTION_METADATA
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            SOURCE_FILE.name,
            checksum,
            len(df),
            len(df.columns),
            datetime.now(timezone.utc).replace(tzinfo=None),
            "RAW_IPL_DELIVERIES"
        ])

        print("\nRAW ingestion completed.")

        # Verify persisted table
        result = con.execute("""
            SELECT COUNT(*)
            FROM RAW_IPL_DELIVERIES
        """).fetchone()

        print(f"DuckDB rows: {result[0]:,}")
        print(f"SHA-256: {checksum}")

    finally:
        con.close()


if __name__ == "__main__":
    ingest_raw_data()

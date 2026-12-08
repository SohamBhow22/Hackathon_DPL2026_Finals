
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "RAW_IPL_DELIVERIES"
TARGET_TABLE = "CANONICAL_IPL_DELIVERIES"


# ============================================================
# 1. SOURCE SCHEMA CONTRACT
# ============================================================

EXPECTED_COLUMNS = [
    "p_match", "inns", "bat", "p_bat", "team_bat",
    "bowl", "p_bowl", "team_bowl", "ball", "ball_id",
    "outcome", "score", "out", "dismissal", "p_out",
    "over", "noball", "wide", "byes", "legbyes",
    "cur_bat_runs", "cur_bat_bf", "cur_bowl_ovr",
    "cur_bowl_wkts", "cur_bowl_runs", "inns_runs",
    "inns_wkts", "inns_balls", "inns_runs_rem",
    "inns_balls_rem", "inns_rr", "inns_rrr", "target",
    "max_balls", "date", "year", "ground", "country",
    "winner", "toss", "competition", "bat_hand",
    "bowl_style", "bowl_kind", "batruns", "ballfaced",
    "bowlruns", "bat_out", "wagonX", "wagonY",
    "wagonZone", "line", "length", "shot", "control",
    "predscore", "wprob"
]


# ============================================================
# 2. DATA TYPE DEFINITIONS
# ============================================================

INTEGER_COLUMNS = [
    "p_match",
    "inns",
    "p_bat",
    "p_bowl",
    "ball",
    "score",
    "over",
    "noball",
    "wide",
    "byes",
    "legbyes",
    "cur_bat_runs",
    "cur_bat_bf",
    "cur_bowl_wkts",
    "cur_bowl_runs",
    "inns_runs",
    "inns_wkts",
    "inns_balls",
    "inns_balls_rem",
    "max_balls",
    "year",
    "batruns",
    "ballfaced",
    "bowlruns"
]

NULLABLE_INTEGER_COLUMNS = [
    "p_out",
    "control"
]

FLOAT_COLUMNS = [
    "ball_id",
    "cur_bowl_ovr",
    "inns_runs_rem",
    "inns_rr",
    "inns_rrr",
    "target",
    "wagonX",
    "wagonY",
    "wagonZone",
    "predscore",
    "wprob"
]

BOOLEAN_COLUMNS = [
    "out",
    "bat_out"
]

TEXT_COLUMNS = [
    "bat",
    "team_bat",
    "bowl",
    "team_bowl",
    "outcome",
    "dismissal",
    "ground",
    "country",
    "winner",
    "toss",
    "competition",
    "bat_hand",
    "bowl_style",
    "bowl_kind",
    "line",
    "length",
    "shot"
]

# These source values represent missing information.
# Do not apply this replacement indiscriminately to every column.
PLACEHOLDER_COLUMNS = [
    "winner",
    "line",
    "length",
    "shot",
    "control"
]


# ============================================================
# 3. VALIDATION HELPERS
# ============================================================

def validate_source_schema(df: pd.DataFrame) -> None:
    """
    Ensure that the source has exactly the expected columns.
    Column order is also checked.
    """

    actual_columns = list(df.columns)

    missing_columns = sorted(
        set(EXPECTED_COLUMNS) - set(actual_columns)
    )

    unexpected_columns = sorted(
        set(actual_columns) - set(EXPECTED_COLUMNS)
    )

    if missing_columns or unexpected_columns:
        raise ValueError(
            "Source schema validation failed.\n"
            f"Missing columns: {missing_columns}\n"
            f"Unexpected columns: {unexpected_columns}"
        )

    if actual_columns != EXPECTED_COLUMNS:
        raise ValueError(
            "Source columns exist but their order has changed."
        )


def convert_integer_columns(
    df: pd.DataFrame,
    columns: list[str]
) -> None:
    """
    Convert numeric columns to nullable pandas integers.

    Reject non-numeric values and fractional values.
    """

    for column in columns:

        numeric_values = pd.to_numeric(
            df[column],
            errors="raise"
        )

        non_null_values = numeric_values.dropna()

        fractional_values = (
            non_null_values % 1 != 0
        )

        if fractional_values.any():
            examples = (
                non_null_values[fractional_values]
                .head(5)
                .tolist()
            )

            raise ValueError(
                f"Column '{column}' contains fractional "
                f"values where integers are expected: {examples}"
            )

        df[column] = numeric_values.astype("Int64")


def convert_boolean_columns(
    df: pd.DataFrame,
    columns: list[str]
) -> None:
    """
    Convert boolean columns while rejecting unexpected values.
    """

    allowed_values = {
        True: True,
        False: False,
        1: True,
        0: False,
        "True": True,
        "False": False,
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }

    for column in columns:

        values = df[column]

        converted_values = []

        for value in values:

            if pd.isna(value):
                converted_values.append(pd.NA)
                continue

            if value not in allowed_values:
                raise ValueError(
                    f"Unexpected boolean value '{value}' "
                    f"in column '{column}'."
                )

            converted_values.append(
                allowed_values[value]
            )

        df[column] = pd.array(
            converted_values,
            dtype="boolean"
        )


# ============================================================
# 4. STANDARDISE SOURCE DATA TYPES
# ============================================================

def standardise_types(
    source_df: pd.DataFrame
) -> pd.DataFrame:

    df = source_df.copy()

    # --------------------------------------------------------
    # A. Validate source schema
    # --------------------------------------------------------

    validate_source_schema(df)

    original_row_count = len(df)

    # --------------------------------------------------------
    # B. Standardise known missing-value placeholders
    # --------------------------------------------------------

    for column in PLACEHOLDER_COLUMNS:

        df[column] = (
            df[column]
            .replace("-", pd.NA)
            .replace(r"^\s*$", pd.NA, regex=True)
        )

    # --------------------------------------------------------
    # C. Convert integer columns
    # --------------------------------------------------------

    convert_integer_columns(
        df,
        INTEGER_COLUMNS
    )

    convert_integer_columns(
        df,
        NULLABLE_INTEGER_COLUMNS
    )

    # --------------------------------------------------------
    # D. Convert floating-point columns
    # --------------------------------------------------------

    for column in FLOAT_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        ).astype("Float64")

    # --------------------------------------------------------
    # E. Convert boolean columns
    # --------------------------------------------------------

    convert_boolean_columns(
        df,
        BOOLEAN_COLUMNS
    )

    # --------------------------------------------------------
    # F. Convert Excel serial dates
    # --------------------------------------------------------

    date_serials = pd.to_numeric(
        df["date"],
        errors="raise"
    )

    if date_serials.isna().any():
        raise ValueError(
            "The date column contains missing values."
        )

    df["date"] = pd.to_datetime(
        date_serials,
        unit="D",
        origin="1899-12-30",
        errors="raise"
    )

    # --------------------------------------------------------
    # G. Standardise text columns
    # --------------------------------------------------------

    for column in TEXT_COLUMNS:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # --------------------------------------------------------
    # H. Post-transformation assertions
    # --------------------------------------------------------

    if len(df) != original_row_count:
        raise ValueError(
            "Row count changed during type standardisation."
        )

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Column structure changed during standardisation."
        )

    if df["date"].isna().any():
        raise ValueError(
            "Date conversion produced missing dates."
        )

    return df


# ============================================================
# 5. BUILD CANONICAL TABLE
# ============================================================

def build_canonical_table():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        # ----------------------------------------------------
        # Read immutable RAW data
        # ----------------------------------------------------

        raw_df = con.execute(
            f"SELECT * FROM {SOURCE_TABLE}"
        ).df()

        raw_row_count = len(raw_df)

        print("=" * 60)
        print("CANONICAL DATA STANDARDISATION")
        print("=" * 60)

        print(f"Source table: {SOURCE_TABLE}")
        print(f"Source rows: {raw_row_count:,}")
        print(f"Source columns: {len(raw_df.columns)}")

        # ----------------------------------------------------
        # Standardise
        # ----------------------------------------------------

        canonical_df = standardise_types(raw_df)

        # ----------------------------------------------------
        # Write canonical table
        # ----------------------------------------------------

        con.register(
            "canonical_dataframe",
            canonical_df
        )

        try:

            con.execute(f"""
                CREATE OR REPLACE TABLE {TARGET_TABLE} AS
                SELECT *
                FROM canonical_dataframe
            """)

        finally:

            con.unregister("canonical_dataframe")

        # ----------------------------------------------------
        # Validate written table
        # ----------------------------------------------------

        target_row_count = con.execute(
            f"SELECT COUNT(*) FROM {TARGET_TABLE}"
        ).fetchone()[0]

        target_columns = con.execute(
            f"DESCRIBE {TARGET_TABLE}"
        ).fetchall()

        target_column_count = len(target_columns)

        if target_row_count != raw_row_count:
            raise ValueError(
                "Canonical table row count does not match RAW."
            )

        if target_column_count != len(EXPECTED_COLUMNS):
            raise ValueError(
                "Canonical table column count is incorrect."
            )

        # ----------------------------------------------------
        # Report
        # ----------------------------------------------------

        print("\nCANONICAL TABLE VALIDATION")
        print("-" * 60)

        print(f"Target table: {TARGET_TABLE}")
        print(f"Rows: {target_row_count:,}")
        print(f"Columns: {target_column_count}")

        print("\nPASS: Canonical table created successfully.")
        print("PASS: Row count preserved.")
        print("PASS: Column count preserved.")
        print("PASS: Source RAW table was not modified.")

    finally:

        con.close()


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":
    build_canonical_table()

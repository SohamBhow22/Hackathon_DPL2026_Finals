
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

REFERENCE_SEASON = 2025
EVALUATION_SEASON = 2026

SOURCE_TABLE = "BOWLER_PLAYER_CONTEXT_METRICS"
PREDICTION_TABLE = "METRIC_INCREMENTAL_PREDICTION"
SUMMARY_TABLE = "METRIC_INFORMATION_SUMMARY"


def section(title):
    print("\n" + "=" * 79)
    print(title)
    print("=" * 79)


def get_table_columns(con, table_name):
    result = con.execute(
        """
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_name = ?
        ORDER BY ordinal_position
        """,
        [table_name],
    ).fetchdf()

    return result


def inspect_table(con, table_name):
    section(f"TABLE INSPECTION: {table_name}")

    exists = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """,
        [table_name],
    ).fetchone()[0]

    if not exists:
        print("Table does not exist.")
        return None

    schema = get_table_columns(con, table_name)
    print("\nSchema:")
    print(schema.to_string(index=False))

    count = con.execute(
        f'SELECT COUNT(*) FROM "{table_name}"'
    ).fetchone()[0]

    print(f"\nRows: {count:,}")

    df = con.execute(
        f'SELECT * FROM "{table_name}"'
    ).fetchdf()

    if not df.empty:
        print("\nContents:")
        print(df.to_string(index=False))

    return df


def inspect_related_tables(con):
    section("RELATED DIAGNOSTIC TABLES")

    tables = con.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'main'
          AND (
              UPPER(table_name) LIKE '%PREDICTION%'
              OR UPPER(table_name) LIKE '%METRIC_INFORMATION%'
          )
        ORDER BY table_name
        """
    ).fetchdf()

    if tables.empty:
        print("No related tables found.")
        return

    print(tables.to_string(index=False))


def inspect_source_metrics(con):
    section("SOURCE METRIC VALIDATION")

    required = {
        "season",
        "player_id",
        "context_type",
        "context_value",
        "economy_rate",
        "wickets_per_100_balls",
    }

    schema = get_table_columns(con, SOURCE_TABLE)

    if schema.empty:
        raise RuntimeError(f"Missing table: {SOURCE_TABLE}")

    available = set(schema["column_name"].tolist())
    missing = required - available

    if missing:
        raise RuntimeError(
            f"Missing required source columns: {sorted(missing)}"
        )

    source = con.execute(
        f'SELECT * FROM "{SOURCE_TABLE}"'
    ).fetchdf()

    source["season"] = pd.to_numeric(
        source["season"], errors="coerce"
    )

    source = source[
        source["season"].isin(
            [REFERENCE_SEASON, EVALUATION_SEASON]
        )
    ].copy()

    print(f"Reference/evaluation records: {len(source):,}")

    for season in [REFERENCE_SEASON, EVALUATION_SEASON]:
        season_df = source[source["season"] == season]

        print(f"\nSeason {season}:")
        print(f"Records: {len(season_df):,}")
        print(
            f"Unique players: "
            f"{season_df['player_id'].nunique():,}"
        )
        print(
            f"Unique player-context combinations: "
            f"{season_df[['player_id', 'context_type', 'context_value']].drop_duplicates().shape[0]:,}"
        )

        for metric in ["economy_rate", "wickets_per_100_balls"]:
            values = pd.to_numeric(
                season_df[metric], errors="coerce"
            )

            print(
                f"{metric}: "
                f"non-null={values.notna().sum():,}, "
                f"unique={values.nunique():,}, "
                f"mean={values.mean():.5f}, "
                f"std={values.std():.5f}"
            )

    return source


def inspect_returning_player_pairs(source):
    section("2025-2026 RETURNING PLAYER-CONTEXT COMPARISON")

    keys = ["player_id", "context_type", "context_value"]

    reference = source[
        source["season"] == REFERENCE_SEASON
    ][keys + ["economy_rate", "wickets_per_100_balls"]].copy()

    evaluation = source[
        source["season"] == EVALUATION_SEASON
    ][keys + ["economy_rate", "wickets_per_100_balls"]].copy()

    reference = reference.rename(
        columns={
            "economy_rate": "economy_2025",
            "wickets_per_100_balls": "wickets_2025",
        }
    )

    evaluation = evaluation.rename(
        columns={
            "economy_rate": "economy_2026",
            "wickets_per_100_balls": "wickets_2026",
        }
    )

    paired = reference.merge(
        evaluation,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    print(f"Matched player-context pairs: {len(paired):,}")
    print(f"Matched players: {paired['player_id'].nunique():,}")

    metric_pairs = [
        ("economy_2025", "wickets_2025"),
        ("economy_2026", "wickets_2026"),
        ("economy_2025", "economy_2026"),
        ("wickets_2025", "wickets_2026"),
    ]

    for col_a, col_b in metric_pairs:
        valid = paired[[col_a, col_b]].dropna()

        if valid.empty:
            print(f"\n{col_a} vs {col_b}: no valid observations")
            continue

        exact_matches = (
            valid[col_a].round(10) == valid[col_b].round(10)
        ).sum()

        correlation = valid[col_a].corr(valid[col_b])

        print(f"\n{col_a} vs {col_b}")
        print(f"Valid observations: {len(valid):,}")
        print(f"Exact equal values: {exact_matches:,}")
        print(
            f"Exact equality percentage: "
            f"{exact_matches / len(valid) * 100:.2f}%"
        )
        print(f"Pearson correlation: {correlation:.5f}")

    print("\nSample paired observations:")
    print(paired.head(15).to_string(index=False))

    return paired


def inspect_prediction_table(con):
    section("INCREMENTAL PREDICTION OUTPUT")

    prediction_df = inspect_table(con, PREDICTION_TABLE)

    if prediction_df is None or prediction_df.empty:
        return

    if "target_metric" not in prediction_df.columns:
        print(
            "\nWARNING: target_metric column not found. "
            "Cannot compare target-specific output rows."
        )
        return

    print("\nTarget-specific rows:")

    for target, group in prediction_df.groupby(
        "target_metric", dropna=False
    ):
        print(f"\nTarget: {target}")
        print(group.to_string(index=False))

    numeric_columns = prediction_df.select_dtypes(
        include="number"
    ).columns.tolist()

    if len(numeric_columns) > 1:
        print("\nNumeric output equality check:")

        for col in numeric_columns:
            print(
                f"{col}: "
                f"unique values = "
                f"{prediction_df[col].nunique(dropna=False)}"
            )


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB not found: {DB_PATH}")

    print("=" * 79)
    print("BOWLING METRIC PREDICTION DIAGNOSTIC")
    print("=" * 79)
    print(f"DuckDB: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        inspect_related_tables(con)

        inspect_table(con, SUMMARY_TABLE)
        inspect_prediction_table(con)

        source = inspect_source_metrics(con)
        inspect_returning_player_pairs(source)

        section("DIAGNOSTIC LIMITATIONS")

        print(
            "The current incremental prediction table may contain only "
            "aggregate metrics, not individual out-of-fold predictions."
        )
        print(
            "Distinct source targets do not, by themselves, prove that "
            "the model evaluated the correct target."
        )
        print(
            "If individual predictions were not persisted, we will need "
            "to inspect and correct the model evaluation code."
        )

    finally:
        con.close()

    section("DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()

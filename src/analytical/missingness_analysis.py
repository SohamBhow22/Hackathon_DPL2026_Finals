from pathlib import Path
from itertools import combinations

import duckdb
import pandas as pd


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "missingness"

SOURCE_TABLE = "IPL_ANALYTICAL_DELIVERIES"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Fields for which missingness needs closer investigation.
ANNOTATION_FIELDS = [
    "p_out",
    "dismissal",
    "dismissed_player_id",
    "control",
    "shot",
    "line",
    "length",
    "wagonX",
    "wagonY",
    "wagonZone",
    "predscore",
    "wprob",
]

# Fields that describe chase or innings context.
CHASE_FIELDS = [
    "target",
    "inns_runs_rem",
    "inns_rrr",
    "pre_runs_remaining",
    "pre_required_run_rate",
]

# Fields used to investigate missingness across seasons and outcomes.
GROUPING_FIELDS = [
    "year",
    "outcome",
]

# Fields required for the focused p_out diagnostic.
P_OUT_GROUPING_FIELDS = [
    "year",
    "is_wicket",
    "is_recorded_out_event",
]


# ---------------------------------------------------------------------
# 2. Load analytical data
# ---------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """
    Read the analytical delivery table from DuckDB.

    The connection is read-only because this module is diagnostic.
    It does not modify any existing database table.
    """

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(
        database=str(DB_PATH),
        read_only=True,
    )

    try:
        df = con.execute(
            f"SELECT * FROM {SOURCE_TABLE}"
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        raise ValueError(
            f"{SOURCE_TABLE} contains no records."
        )

    print(f"Source table: {SOURCE_TABLE}")
    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    return df


# ---------------------------------------------------------------------
# 3. Validate required columns
# ---------------------------------------------------------------------

def validate_columns(df: pd.DataFrame) -> None:
    """
    Check that the columns required by this analysis exist.
    """

    required_columns = {
        "year",
        "outcome",
        "is_wicket",
        "is_recorded_out_event",
    }

    required_columns.update(ANNOTATION_FIELDS)
    required_columns.update(CHASE_FIELDS)

    missing_columns = sorted(
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Required columns are missing from the source table: "
            + ", ".join(missing_columns)
        )

    print("PASS: Required columns are available.")


# ---------------------------------------------------------------------
# 4. Overall missingness profile
# ---------------------------------------------------------------------

def get_missingness_profile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate missing-value counts and percentages
    for every column in the analytical dataset.
    """

    total_rows = len(df)

    records = []

    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        records.append({
            "column_name": column,
            "total_rows": total_rows,
            "missing_count": missing_count,
            "non_missing_count": total_rows - missing_count,
            "missing_pct": (
                missing_count / total_rows * 100
            ),
        })

    result = pd.DataFrame(records)

    result = result.sort_values(
        by=["missing_count", "column_name"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return result


# ---------------------------------------------------------------------
# 5. Seasonal missingness profile
# ---------------------------------------------------------------------

def get_season_missingness(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate missingness separately for each season.
    """

    records = []

    for season, season_df in df.groupby(
        "year",
        dropna=False,
    ):
        total_rows = len(season_df)

        for column in df.columns:
            missing_count = int(
                season_df[column].isna().sum()
            )

            records.append({
                "season": season,
                "column_name": column,
                "total_rows": total_rows,
                "missing_count": missing_count,
                "non_missing_count": (
                    total_rows - missing_count
                ),
                "missing_pct": (
                    missing_count / total_rows * 100
                ),
            })

    result = pd.DataFrame(records)

    result = result.sort_values(
        by=["season", "missing_count", "column_name"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    return result


# ---------------------------------------------------------------------
# 6. Missingness pattern comparison
# ---------------------------------------------------------------------

def get_missingness_patterns(
    df: pd.DataFrame,
    overall_profile: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare missingness patterns only for columns that
    actually contain missing values.

    Produces:

    1. Pairwise comparison of missing-value masks.
    2. Unique missingness patterns and their row counts.
    """

    incomplete_columns = overall_profile.loc[
        overall_profile["missing_count"] > 0,
        "column_name",
    ].tolist()

    pair_records = []

    for column_a, column_b in combinations(
        incomplete_columns,
        2,
    ):
        missing_a = df[column_a].isna()
        missing_b = df[column_b].isna()

        both_missing = int(
            (missing_a & missing_b).sum()
        )

        a_only = int(
            (missing_a & ~missing_b).sum()
        )

        b_only = int(
            (~missing_a & missing_b).sum()
        )

        neither_missing = int(
            (~missing_a & ~missing_b).sum()
        )

        pair_records.append({
            "column_a": column_a,
            "column_b": column_b,
            "both_missing": both_missing,
            "a_only_missing": a_only,
            "b_only_missing": b_only,
            "neither_missing": neither_missing,
            "identical_missingness": (
                a_only == 0 and b_only == 0
            ),
            "a_missingness_subset_of_b": (
                a_only == 0
            ),
            "b_missingness_subset_of_a": (
                b_only == 0
            ),
        })

    pairwise_df = pd.DataFrame(pair_records)

    if not pairwise_df.empty:
        pairwise_df = pairwise_df.sort_values(
            by=[
                "identical_missingness",
                "both_missing",
            ],
            ascending=[False, False],
        ).reset_index(drop=True)

    # Build a compact representation of each row's missingness
    # across the incomplete columns only.
    #
    # Example:
    # p_out=1 | dismissal=0 | shot=1
    #
    # 1 means missing; 0 means present.

    if incomplete_columns:
        missing_matrix = df[
            incomplete_columns
        ].isna().astype("int8")

        signatures = missing_matrix.apply(
            lambda row: "".join(
                row.astype(str).tolist()
            ),
            axis=1,
        )

        pattern_counts = (
            signatures.value_counts()
            .rename_axis("missingness_signature")
            .reset_index(name="row_count")
        )

        pattern_counts["row_pct"] = (
            pattern_counts["row_count"]
            / len(df)
            * 100
        )

        # Decode each signature into its corresponding
        # missing columns.
        pattern_counts["missing_columns"] = (
            pattern_counts["missingness_signature"].apply(
                lambda signature: ", ".join(
                    column
                    for column, flag in zip(
                        incomplete_columns,
                        signature,
                    )
                    if flag == "1"
                )
            )
        )

        pattern_counts = pattern_counts[
            [
                "missingness_signature",
                "missing_columns",
                "row_count",
                "row_pct",
            ]
        ]

    else:
        pattern_counts = pd.DataFrame(
            columns=[
                "missingness_signature",
                "missing_columns",
                "row_count",
                "row_pct",
            ]
        )

    return pairwise_df, pattern_counts


# ---------------------------------------------------------------------
# 7. Missingness by season and delivery outcome
# ---------------------------------------------------------------------

def get_missingness_by_outcome(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Profile selected fields by season and delivery outcome.

    This helps distinguish missingness associated with
    delivery types from broader seasonal differences.
    """

    diagnostic_fields = (
        ANNOTATION_FIELDS + CHASE_FIELDS
    )

    records = []

    grouped = df.groupby(
        GROUPING_FIELDS,
        dropna=False,
    )

    for group_values, group_df in grouped:
        season, outcome = group_values

        total_rows = len(group_df)

        for column in diagnostic_fields:
            missing_count = int(
                group_df[column].isna().sum()
            )

            records.append({
                "season": season,
                "outcome": outcome,
                "column_name": column,
                "total_rows": total_rows,
                "missing_count": missing_count,
                "non_missing_count": (
                    total_rows - missing_count
                ),
                "missing_pct": (
                    missing_count / total_rows * 100
                ),
            })

    result = pd.DataFrame(records)

    return result.sort_values(
        by=["season", "outcome", "column_name"],
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# 8. Focused p_out semantic and coverage diagnostic
# ---------------------------------------------------------------------

def get_p_out_diagnostic(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Investigate p_out coverage by season and dismissal indicators.

    This is particularly important because p_out coverage
    differs substantially between 2025 and 2026.
    """

    grouped = df.groupby(
        P_OUT_GROUPING_FIELDS,
        dropna=False,
    )

    records = []

    for group_values, group_df in grouped:
        season, is_wicket, is_recorded_out = group_values

        total_rows = len(group_df)

        missing_count = int(
            group_df["p_out"].isna().sum()
        )

        non_missing_count = (
            total_rows - missing_count
        )

        records.append({
            "season": season,
            "is_wicket": is_wicket,
            "is_recorded_out_event": is_recorded_out,
            "total_deliveries": total_rows,
            "p_out_missing": missing_count,
            "p_out_populated": non_missing_count,
            "p_out_missing_pct": (
                missing_count / total_rows * 100
            ),
        })

    result = pd.DataFrame(records)

    return result.sort_values(
        by=[
            "season",
            "is_wicket",
            "is_recorded_out_event",
        ],
        na_position="last",
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# 9. Focused annotation coverage by season
# ---------------------------------------------------------------------

def get_annotation_missingness_by_season(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce a compact report of annotation-field coverage
    by season.
    """

    records = []

    for season, season_df in df.groupby(
        "year",
        dropna=False,
    ):
        total_rows = len(season_df)

        for column in ANNOTATION_FIELDS:
            missing_count = int(
                season_df[column].isna().sum()
            )

            records.append({
                "season": season,
                "column_name": column,
                "total_rows": total_rows,
                "missing_count": missing_count,
                "non_missing_count": (
                    total_rows - missing_count
                ),
                "missing_pct": (
                    missing_count / total_rows * 100
                ),
            })

    return pd.DataFrame(records).sort_values(
        by=["season", "missing_pct"],
        ascending=[True, False],
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# 10. Export reports
# ---------------------------------------------------------------------

def export_report(
    df: pd.DataFrame,
    filename: str,
) -> None:
    """
    Export a DataFrame as a CSV report.
    """

    output_path = OUTPUT_DIR / filename

    df.to_csv(
        output_path,
        index=False,
    )

    print(f"Exported: {output_path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------
# 11. Main execution
# ---------------------------------------------------------------------

def main() -> None:

    print("\n" + "=" * 70)
    print("MISSINGNESS ANALYSIS")
    print("=" * 70)

    # Load and validate.
    df = load_data()
    validate_columns(df)

    # Overall missingness.
    overall = get_missingness_profile(df)

    # Seasonal missingness.
    seasonal = get_season_missingness(df)

    # Meaningful missingness-pattern comparisons.
    pairwise, patterns = get_missingness_patterns(
        df,
        overall,
    )

    # Missingness by season and delivery outcome.
    outcome_missingness = get_missingness_by_outcome(df)

    # Focused p_out investigation.
    p_out_diagnostic = get_p_out_diagnostic(df)

    # Annotation coverage by season.
    annotation_seasonal = (
        get_annotation_missingness_by_season(df)
    )

    # Export all reports.
    export_report(
        overall,
        "overall_missingness.csv",
    )

    export_report(
        seasonal,
        "seasonal_missingness.csv",
    )

    export_report(
        pairwise,
        "missingness_pairwise_comparison.csv",
    )

    export_report(
        patterns,
        "missingness_pattern_groups.csv",
    )

    export_report(
        outcome_missingness,
        "missingness_by_season_outcome.csv",
    )

    export_report(
        p_out_diagnostic,
        "p_out_semantics_by_season.csv",
    )

    export_report(
        annotation_seasonal,
        "annotation_missingness_by_season.csv",
    )

    # Summary.
    print("\n" + "=" * 70)
    print("MISSINGNESS SUMMARY")
    print("=" * 70)

    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns):,}")

    incomplete = overall[
        overall["missing_count"] > 0
    ]

    print(
        f"Columns with missing values: "
        f"{len(incomplete)}"
    )

    print("\nFIELDS WITH MISSING VALUES")

    print(
        incomplete[
            [
                "column_name",
                "missing_count",
                "missing_pct",
            ]
        ].to_string(index=False)
    )

    print("\nP_OUT DIAGNOSTIC")

    print(
        p_out_diagnostic.to_string(index=False)
    )

    print("\nIDENTICAL MISSINGNESS PAIRS")

    if not pairwise.empty:
        identical_pairs = pairwise[
            pairwise["identical_missingness"]
        ]

        if identical_pairs.empty:
            print("No identical missingness pairs found.")
        else:
            print(
                identical_pairs[
                    ["column_a", "column_b", "both_missing"]
                ].to_string(index=False)
            )

    print("\nPASS: Missingness analysis completed.")
    print("No source records or values were modified.")


if __name__ == "__main__":
    main()

from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "valuation_inputs"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Source tables
COVERAGE_TABLE = "PLAYER_SEASON_COVERAGE"
BATTING_TABLE = "PLAYER_SEASON_BATTING_PROFILE"
BOWLING_TABLE = "PLAYER_SEASON_BOWLING_PROFILE"
DISMISSALS_TABLE = "PLAYER_SEASON_OPPOSITION_DISMISSALS"
ROLE_TABLE = "PLAYER_SEASON_ROLE_CLASSIFICATION"


# Output tables
BATTER_OUTPUT_TABLE = "BATTER_SEASON_VALUATION_INPUTS"
BOWLER_OUTPUT_TABLE = "BOWLER_SEASON_VALUATION_INPUTS"


# ============================================================
# DATABASE CONNECTION AND UTILITIES
# ============================================================

def connect_database():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    return duckdb.connect(str(DB_PATH))


def table_exists(con, table_name):

    result = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """,
        [table_name],
    ).fetchone()[0]

    return result > 0


def get_table_columns(con, table_name):

    if not table_exists(con, table_name):
        raise ValueError(
            f"Required table does not exist: {table_name}"
        )

    result = con.execute(
        f"DESCRIBE {table_name}"
    ).df()

    return result["column_name"].tolist()


def require_columns(
    table_name,
    actual_columns,
    required_columns,
):

    missing = [
        column
        for column in required_columns
        if column not in actual_columns
    ]

    if missing:
        raise ValueError(
            f"{table_name} is missing columns: {missing}"
        )


# ============================================================
# LOAD SOURCE TABLES
# ============================================================

def load_source_tables(con):

    print("\nLOADING SOURCE TABLES")
    print("-" * 70)

    required_tables = [
        COVERAGE_TABLE,
        BATTING_TABLE,
        BOWLING_TABLE,
        DISMISSALS_TABLE,
        ROLE_TABLE,
    ]

    for table in required_tables:

        if not table_exists(con, table):
            raise ValueError(
                f"Required source table not found: {table}"
            )

        print(f"Found: {table}")

    coverage = con.execute(
        f"SELECT * FROM {COVERAGE_TABLE}"
    ).df()

    batting = con.execute(
        f"SELECT * FROM {BATTING_TABLE}"
    ).df()

    bowling = con.execute(
        f"SELECT * FROM {BOWLING_TABLE}"
    ).df()

    dismissals = con.execute(
        f"SELECT * FROM {DISMISSALS_TABLE}"
    ).df()

    roles = con.execute(
        f"SELECT * FROM {ROLE_TABLE}"
    ).df()

    print("\nROWS LOADED")
    print("-" * 70)

    print(f"Coverage:   {len(coverage):,}")
    print(f"Batting:    {len(batting):,}")
    print(f"Bowling:    {len(bowling):,}")
    print(f"Dismissals: {len(dismissals):,}")
    print(f"Roles:      {len(roles):,}")

    return (
        coverage,
        batting,
        bowling,
        dismissals,
        roles,
    )


# ============================================================
# SOURCE SCHEMA VALIDATION
# ============================================================

def validate_source_schemas(
    coverage,
    batting,
    bowling,
    dismissals,
    roles,
):

    require_columns(
        COVERAGE_TABLE,
        coverage.columns.tolist(),
        [
            "player_id",
            "player_name",
            "season",
            "batting_matches",
            "batting_innings",
            "balls_faced",
            "batting_runs",
            "bowling_matches",
            "bowling_innings",
            "legal_balls_bowled",
            "bowling_runs_conceded",
            "credited_wickets",
            "batting_teams_count",
        ],
    )

    require_columns(
        BATTING_TABLE,
        batting.columns.tolist(),
        [
            "season",
            "player_id",
            "player_name",
            "matches_batted",
            "batting_innings",
            "batting_runs",
            "balls_faced",
            "dismissals",
            "fours",
            "sixes",
            "dot_balls",
            "batting_average",
            "strike_rate",
            "boundary_frequency_pct",
            "dot_ball_pct",
            "boundary_runs_pct",
        ],
    )

    require_columns(
        BOWLING_TABLE,
        bowling.columns.tolist(),
        [
            "season",
            "player_id",
            "player_name",
            "matches_bowled",
            "bowling_innings",
            "legal_balls_bowled",
            "bowling_runs_conceded",
            "credited_wickets",
            "dot_balls_bowled",
            "wides_conceded",
            "no_balls_conceded",
            "economy_rate",
            "bowling_strike_rate",
            "bowling_average",
            "dot_ball_pct",
        ],
    )

    # Actual source schema:
    # season + player_id + player_team + opposition

    require_columns(
        DISMISSALS_TABLE,
        dismissals.columns.tolist(),
        [
            "season",
            "player_id",
            "player_team",
            "opposition",
            "matches",
            "innings",
            "total_dismissals",
            "bowler_credited_dismissals",
            "non_bowler_credited_dismissals",
        ],
    )

    require_columns(
        ROLE_TABLE,
        roles.columns.tolist(),
        [
            "season",
            "player_id",
            "player_role",
            "batting_active",
            "bowling_active",
        ],
    )

    print("\nPASS: Source schemas validated.")


# ============================================================
# SOURCE KEY VALIDATION
# ============================================================

def validate_source_keys(
    coverage,
    batting,
    bowling,
    dismissals,
    roles,
):

    tables = {
        "coverage": coverage,
        "batting": batting,
        "bowling": bowling,
        "roles": roles,
    }

    for name, df in tables.items():

        if df[["season", "player_id"]].isna().any().any():
            raise AssertionError(
                f"NULL player-season key in {name}."
            )

        if df.duplicated(
            subset=["season", "player_id"]
        ).any():

            raise AssertionError(
                f"Duplicate player-season keys in {name}."
            )

    # Dismissal table has a more detailed grain.
    dismissal_key = [
        "season",
        "player_id",
        "player_team",
        "opposition",
    ]

    if dismissals[dismissal_key].isna().any().any():
        raise AssertionError(
            "NULL values in dismissal table key."
        )

    if dismissals.duplicated(
        subset=dismissal_key
    ).any():

        raise AssertionError(
            "Duplicate player-team-opposition dismissal records."
        )

    dismissal_components = [
        "total_dismissals",
        "bowler_credited_dismissals",
        "non_bowler_credited_dismissals",
    ]

    if dismissals[dismissal_components].isna().any().any():
        raise AssertionError(
            "NULL dismissal counts found."
        )

    if (
        dismissals[dismissal_components] < 0
    ).any().any():

        raise AssertionError(
            "Negative dismissal count found."
        )

    component_sum = (
        dismissals["bowler_credited_dismissals"]
        + dismissals["non_bowler_credited_dismissals"]
    )

    if not (
        dismissals["total_dismissals"]
        == component_sum
    ).all():

        raise AssertionError(
            "Dismissal components do not reconcile."
        )

    if (coverage["batting_teams_count"] > 1).any():

        raise AssertionError(
            "A player is associated with multiple batting "
            "teams within a season."
        )

    print("\nSOURCE KEY VALIDATION")
    print("-" * 70)

    print("PASS: Player-season keys are unique.")
    print("PASS: Dismissal source keys are unique.")
    print("PASS: Dismissal counts are non-negative.")
    print("PASS: Dismissal components reconcile.")
    print("PASS: Player-team consistency validated.")


# ============================================================
# AGGREGATE ACTUAL DISMISSALS
# ============================================================

def build_actual_dismissal_summary(dismissals):

    """
    Aggregate actual dismissals by player and season.

    Source grain:
        season + player_id + player_team + opposition

    Output grain:
        season + player_id

    Actual dismissals include:
        - Bowler-credited dismissals
        - Non-bowler-credited dismissals

    This is important because a player can be dismissed
    while not facing the delivery, for example through
    a non-striker run-out.
    """

    result = (
        dismissals.groupby(
            [
                "season",
                "player_id",
            ],
            as_index=False,
        )
        .agg(
            actual_dismissals=(
                "total_dismissals",
                "sum",
            ),
            bowler_credited_dismissals=(
                "bowler_credited_dismissals",
                "sum",
            ),
            non_bowler_credited_dismissals=(
                "non_bowler_credited_dismissals",
                "sum",
            ),
        )
    )

    if result.duplicated(
        subset=["season", "player_id"]
    ).any():

        raise AssertionError(
            "Duplicate player-season dismissal summary."
        )

    if not (
        result["actual_dismissals"]
        == (
            result["bowler_credited_dismissals"]
            + result["non_bowler_credited_dismissals"]
        )
    ).all():

        raise AssertionError(
            "Aggregated dismissal components do not reconcile."
        )

    print("\nACTUAL DISMISSAL SUMMARY")
    print("-" * 70)

    print(
        result.groupby("season")[
            [
                "actual_dismissals",
                "bowler_credited_dismissals",
                "non_bowler_credited_dismissals",
            ]
        ]
        .sum()
        .to_string()
    )

    return result


# ============================================================
# BUILD BATTER VALUATION INPUTS
# ============================================================

def build_batter_inputs(
    coverage,
    batting,
    dismissal_summary,
    roles,
):

    print("\nBUILDING BATTER VALUATION INPUTS")
    print("-" * 70)

    # Keep players with observed batting exposure.
    base = coverage.loc[
        coverage["balls_faced"] > 0
    ].copy()

    # Rename the source striker-dismissal count.
    # It is not the same as all actual dismissals.
    batting_profile = batting.rename(
        columns={
            "dismissals": "striker_dismissals"
        }
    )

    result = base.merge(
        batting_profile,
        on=["season", "player_id"],
        how="left",
        suffixes=("", "_profile"),
        validate="one_to_one",
        indicator="_batting_profile_merge",
    )

    if not (
        result["_batting_profile_merge"] == "both"
    ).all():

        raise AssertionError(
            "Some batting exposure records have no matching "
            "batting profile."
        )

    result = result.drop(
        columns=["_batting_profile_merge"]
    )

    # Add actual dismissal counts.
    result = result.merge(
        dismissal_summary,
        on=["season", "player_id"],
        how="left",
        validate="one_to_one",
    )

    # Players with batting exposure but no dismissal record
    # have zero recorded actual dismissals.
    dismissal_columns = [
        "actual_dismissals",
        "bowler_credited_dismissals",
        "non_bowler_credited_dismissals",
    ]

    for column in dismissal_columns:

        result[column] = (
            result[column]
            .fillna(0)
            .astype("int64")
        )

    # Add role classification.
    result = result.merge(
        roles[
            [
                "season",
                "player_id",
                "player_role",
                "batting_active",
                "bowling_active",
            ]
        ],
        on=["season", "player_id"],
        how="left",
        validate="one_to_one",
    )

    if result["player_role"].isna().any():

        raise AssertionError(
            "Missing role classification for one or more batters."
        )

    # --------------------------------------------------------
    # CORE BATTING METRICS
    # --------------------------------------------------------

    valid_dismissals = result[
        "actual_dismissals"
    ].where(
        result["actual_dismissals"] > 0
    )

    valid_balls = result[
        "balls_faced"
    ].where(
        result["balls_faced"] > 0
    )

    valid_runs = result[
        "batting_runs"
    ].where(
        result["batting_runs"] > 0
    )

    # Conventional batting average:
    # Total batting runs / all actual dismissals.
    result["conventional_batting_average"] = (
        result["batting_runs"]
        / valid_dismissals
    )

    result["calculated_strike_rate"] = (
        result["batting_runs"]
        / valid_balls
        * 100
    )

    result["boundary_runs"] = (
        4 * result["fours"]
        + 6 * result["sixes"]
    )

    result["boundary_runs_pct_recalculated"] = (
        result["boundary_runs"]
        / valid_runs
        * 100
    )

    result["boundary_frequency_pct_recalculated"] = (
        (
            result["fours"]
            + result["sixes"]
        )
        / valid_balls
        * 100
    )

    result["dot_ball_pct_recalculated"] = (
        result["dot_balls"]
        / valid_balls
        * 100
    )

    result["dismissal_rate_per_100_balls"] = (
        result["actual_dismissals"]
        / valid_balls
        * 100
    )

    # --------------------------------------------------------
    # DATA-QUALITY AND ELIGIBILITY INDICATORS
    # --------------------------------------------------------

    result["has_actual_dismissal_data"] = (
        result["actual_dismissals"] > 0
    )

    result["has_batting_average"] = (
        result["actual_dismissals"] > 0
    )

    result["is_batting_role_eligible"] = (
        result["batting_active"].fillna(False)
    )

    result["is_all_rounder"] = (
        result["player_role"] == "All-rounder"
    )

    # --------------------------------------------------------
    # RECONCILIATION CHECKS
    # --------------------------------------------------------

    result["strike_rate_difference"] = (
        result["calculated_strike_rate"]
        - result["strike_rate"]
    )

    valid_strike_rate_differences = (
        result["strike_rate_difference"].dropna()
    )

    if (
        valid_strike_rate_differences.abs() > 0.01
    ).any():

        raise AssertionError(
            "Calculated batting strike rate does not "
            "reconcile with source profile."
        )

    print(f"Batting input records: {len(result):,}")

    print(
        "Players with at least one actual dismissal:",
        int(result["has_actual_dismissal_data"].sum()),
    )

    print(
        "Players with undefined batting average:",
        int((~result["has_batting_average"]).sum()),
    )

    return result


# ============================================================
# BUILD BOWLER VALUATION INPUTS
# ============================================================

def build_bowler_inputs(
    coverage,
    bowling,
    roles,
):

    print("\nBUILDING BOWLER VALUATION INPUTS")
    print("-" * 70)

    # Keep players with observed bowling exposure.
    base = coverage.loc[
        coverage["legal_balls_bowled"] > 0
    ].copy()

    result = base.merge(
        bowling,
        on=["season", "player_id"],
        how="left",
        suffixes=("", "_profile"),
        validate="one_to_one",
        indicator="_bowling_profile_merge",
    )

    if not (
        result["_bowling_profile_merge"] == "both"
    ).all():

        raise AssertionError(
            "Some bowling exposure records have no matching "
            "bowling profile."
        )

    result = result.drop(
        columns=["_bowling_profile_merge"]
    )

    result = result.merge(
        roles[
            [
                "season",
                "player_id",
                "player_role",
                "batting_active",
                "bowling_active",
            ]
        ],
        on=["season", "player_id"],
        how="left",
        validate="one_to_one",
    )

    if result["player_role"].isna().any():

        raise AssertionError(
            "Missing role classification for one or more bowlers."
        )

    # --------------------------------------------------------
    # CORE BOWLING METRICS
    # --------------------------------------------------------

    valid_legal_balls = result[
        "legal_balls_bowled"
    ].where(
        result["legal_balls_bowled"] > 0
    )

    valid_wickets = result[
        "credited_wickets"
    ].where(
        result["credited_wickets"] > 0
    )

    result["calculated_economy_rate"] = (
        result["bowling_runs_conceded"]
        / valid_legal_balls
        * 6
    )

    result["calculated_bowling_average"] = (
        result["bowling_runs_conceded"]
        / valid_wickets
    )

    result["calculated_bowling_strike_rate"] = (
        result["legal_balls_bowled"]
        / valid_wickets
    )

    result["wickets_per_100_legal_balls"] = (
        result["credited_wickets"]
        / valid_legal_balls
        * 100
    )

    result["dot_ball_pct_recalculated"] = (
        result["dot_balls_bowled"]
        / valid_legal_balls
        * 100
    )

    # --------------------------------------------------------
    # DATA-QUALITY AND ELIGIBILITY INDICATORS
    # --------------------------------------------------------

    result["has_bowling_wickets"] = (
        result["credited_wickets"] > 0
    )

    result["has_bowling_average"] = (
        result["credited_wickets"] > 0
    )

    result["is_bowling_role_eligible"] = (
        result["bowling_active"].fillna(False)
    )

    result["is_all_rounder"] = (
        result["player_role"] == "All-rounder"
    )

    # --------------------------------------------------------
    # RECONCILIATION CHECKS
    # --------------------------------------------------------

    result["economy_rate_difference"] = (
        result["calculated_economy_rate"]
        - result["economy_rate"]
    )

    valid_economy_differences = (
        result["economy_rate_difference"].dropna()
    )

    if (
        valid_economy_differences.abs() > 0.01
    ).any():

        raise AssertionError(
            "Calculated bowling economy does not "
            "reconcile with source profile."
        )

    print(f"Bowling input records: {len(result):,}")

    print(
        "Players with at least one credited wicket:",
        int(result["has_bowling_wickets"].sum()),
    )

    print(
        "Players with undefined bowling average:",
        int((~result["has_bowling_average"]).sum()),
    )

    return result


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_valuation_inputs(
    coverage,
    batting_inputs,
    bowling_inputs,
    dismissal_summary,
):

    print("\nFINAL VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Unique keys
    # --------------------------------------------------------

    assert not batting_inputs.duplicated(
        subset=["season", "player_id"]
    ).any()

    assert not bowling_inputs.duplicated(
        subset=["season", "player_id"]
    ).any()

    print("PASS: Batter and bowler keys are unique.")

    # --------------------------------------------------------
    # 2. Role classification
    # --------------------------------------------------------

    assert batting_inputs["player_role"].notna().all()
    assert bowling_inputs["player_role"].notna().all()

    print("PASS: Role classification successfully joined.")

    # --------------------------------------------------------
    # 3. Batting exposure reconciliation
    # --------------------------------------------------------

    batting_source = (
        coverage.loc[
            coverage["balls_faced"] > 0
        ]
        .groupby("season")[
            [
                "batting_runs",
                "balls_faced",
            ]
        ]
        .sum()
        .sort_index()
    )

    batting_output = (
        batting_inputs.groupby("season")[
            [
                "batting_runs",
                "balls_faced",
            ]
        ]
        .sum()
        .sort_index()
    )

    pd.testing.assert_frame_equal(
        batting_source,
        batting_output,
        check_names=False,
    )

    print("PASS: Batting runs and balls faced reconcile.")

    # --------------------------------------------------------
    # 4. Bowling exposure reconciliation
    # --------------------------------------------------------

    bowling_source = (
        coverage.loc[
            coverage["legal_balls_bowled"] > 0
        ]
        .groupby("season")[
            [
                "bowling_runs_conceded",
                "legal_balls_bowled",
                "credited_wickets",
            ]
        ]
        .sum()
        .sort_index()
    )

    bowling_output = (
        bowling_inputs.groupby("season")[
            [
                "bowling_runs_conceded",
                "legal_balls_bowled",
                "credited_wickets",
            ]
        ]
        .sum()
        .sort_index()
    )

    pd.testing.assert_frame_equal(
        bowling_source,
        bowling_output,
        check_names=False,
    )

    print(
        "PASS: Bowling runs, legal balls and wickets reconcile."
    )

    # --------------------------------------------------------
    # 5. Actual dismissal reconciliation
    # --------------------------------------------------------

    # Reconstruct expected dismissal counts for exactly the
    # player-season population included in batting valuation.
    expected_dismissals = batting_inputs[
        [
            "season",
            "player_id",
        ]
    ].merge(
        dismissal_summary,
        on=["season", "player_id"],
        how="left",
        validate="one_to_one",
    )

    expected_dismissals["actual_dismissals"] = (
        expected_dismissals["actual_dismissals"]
        .fillna(0)
        .astype("int64")
    )

    expected_dismissals = (
        expected_dismissals
        .sort_values(["season", "player_id"])
        .reset_index(drop=True)
    )

    observed_dismissals = (
        batting_inputs[
            [
                "season",
                "player_id",
                "actual_dismissals",
            ]
        ]
        .sort_values(["season", "player_id"])
        .reset_index(drop=True)
    )

    pd.testing.assert_series_equal(
        expected_dismissals["actual_dismissals"],
        observed_dismissals["actual_dismissals"],
        check_names=False,
    )

    # Validate dismissal component reconciliation.
    assert (
        batting_inputs["actual_dismissals"]
        == (
            batting_inputs["bowler_credited_dismissals"]
            + batting_inputs["non_bowler_credited_dismissals"]
        )
    ).all()

    print(
        "PASS: Actual dismissals reconcile for the "
        "valuation population."
    )

    print(
        "PASS: Bowler-credited and non-bowler-credited "
        "dismissals reconcile."
    )

    # Show full source dismissal totals separately.
    print("\nSOURCE DISMISSAL TOTALS")
    print("-" * 70)

    print(
        dismissal_summary.groupby("season")[
            [
                "actual_dismissals",
                "bowler_credited_dismissals",
                "non_bowler_credited_dismissals",
            ]
        ]
        .sum()
        .to_string()
    )

    # --------------------------------------------------------
    # 6. Non-negative core metrics
    # --------------------------------------------------------

    nonnegative_batting = [
        "batting_runs",
        "balls_faced",
        "actual_dismissals",
        "bowler_credited_dismissals",
        "non_bowler_credited_dismissals",
        "fours",
        "sixes",
        "dot_balls",
    ]

    nonnegative_bowling = [
        "bowling_runs_conceded",
        "legal_balls_bowled",
        "credited_wickets",
        "dot_balls_bowled",
    ]

    for column in nonnegative_batting:

        if not (
            batting_inputs[column] >= 0
        ).all():

            raise AssertionError(
                f"Negative batting metric: {column}"
            )

    for column in nonnegative_bowling:

        if not (
            bowling_inputs[column] >= 0
        ).all():

            raise AssertionError(
                f"Negative bowling metric: {column}"
            )

    print("PASS: No negative core performance metrics.")

    # --------------------------------------------------------
    # 7. Final derived metric checks
    # --------------------------------------------------------

    assert (
        batting_inputs["balls_faced"] > 0
    ).all()

    assert (
        bowling_inputs["legal_balls_bowled"] > 0
    ).all()

    assert (
        batting_inputs.loc[
            batting_inputs["actual_dismissals"] == 0,
            "conventional_batting_average",
        ].isna()
    ).all()

    assert (
        bowling_inputs.loc[
            bowling_inputs["credited_wickets"] == 0,
            "calculated_bowling_average",
        ].isna()
    ).all()

    print(
        "PASS: Undefined averages are preserved as NULL/NaN."
    )

    print("\nPASS: Valuation-input validation completed.")


# ============================================================
# EXPORT
# ============================================================

def export_outputs(
    con,
    batting_inputs,
    bowling_inputs,
):

    con.register(
        "batting_inputs_df",
        batting_inputs,
    )

    try:

        con.execute(f"""
            CREATE OR REPLACE TABLE {BATTER_OUTPUT_TABLE} AS
            SELECT *
            FROM batting_inputs_df
        """)

    finally:

        con.unregister("batting_inputs_df")

    con.register(
        "bowling_inputs_df",
        bowling_inputs,
    )

    try:

        con.execute(f"""
            CREATE OR REPLACE TABLE {BOWLER_OUTPUT_TABLE} AS
            SELECT *
            FROM bowling_inputs_df
        """)

    finally:

        con.unregister("bowling_inputs_df")

    batting_inputs.to_csv(
        OUTPUT_DIR / "batter_season_valuation_inputs.csv",
        index=False,
    )

    bowling_inputs.to_csv(
        OUTPUT_DIR / "bowler_season_valuation_inputs.csv",
        index=False,
    )

    print("\nOUTPUT TABLES")
    print("-" * 70)

    print(BATTER_OUTPUT_TABLE)
    print(BOWLER_OUTPUT_TABLE)

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_DIR)

    print("\nEXPORTED RECORDS")
    print("-" * 70)

    print(f"Batters: {len(batting_inputs):,}")
    print(f"Bowlers: {len(bowling_inputs):,}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PLAYER VALUATION INPUT PIPELINE")
    print("=" * 75)

    con = connect_database()

    try:

        (
            coverage,
            batting,
            bowling,
            dismissals,
            roles,
        ) = load_source_tables(con)

        validate_source_schemas(
            coverage,
            batting,
            bowling,
            dismissals,
            roles,
        )

        validate_source_keys(
            coverage,
            batting,
            bowling,
            dismissals,
            roles,
        )

        dismissal_summary = (
            build_actual_dismissal_summary(dismissals)
        )

        batter_inputs = build_batter_inputs(
            coverage,
            batting,
            dismissal_summary,
            roles,
        )

        bowler_inputs = build_bowler_inputs(
            coverage,
            bowling,
            roles,
        )

        validate_valuation_inputs(
            coverage,
            batter_inputs,
            bowler_inputs,
            dismissal_summary,
        )

        export_outputs(
            con,
            batter_inputs,
            bowler_inputs,
        )

        print("\n" + "=" * 75)
        print("PASS: PLAYER VALUATION INPUT PIPELINE COMPLETED.")
        print("=" * 75)

    finally:

        con.close()


if __name__ == "__main__":
    main()

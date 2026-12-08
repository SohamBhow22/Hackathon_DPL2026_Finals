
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
    / "player_role_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_TABLE = "PLAYER_SEASON_COVERAGE"
OUTPUT_TABLE = "PLAYER_SEASON_ROLE_CLASSIFICATION"

# Provisional classification thresholds
MIN_MATCHES = 2
MIN_BATTING_BALLS = 30
MIN_BOWLING_BALLS = 30

# Sensitivity analysis thresholds
MATCH_THRESHOLDS = [2, 3]
BATTING_BALL_THRESHOLDS = [30, 60, 90]
BOWLING_BALL_THRESHOLDS = [30, 60, 90]


# ============================================================
# DATABASE CONNECTION
# ============================================================

def connect_database():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    return duckdb.connect(str(DB_PATH))


# ============================================================
# LOAD SOURCE DATA
# ============================================================

def load_player_coverage(con):
    query = f"""
        SELECT
            player_id,
            player_name,
            season,

            matches_involved,

            batting_matches,
            batting_innings,
            batting_delivery_records,
            balls_faced,
            batting_runs,

            bowling_matches,
            bowling_innings,
            bowling_delivery_records,
            legal_balls_bowled,
            bowling_runs_conceded,
            credited_wickets

        FROM {SOURCE_TABLE}
        ORDER BY season, player_id
    """

    df = con.execute(query).df()

    if df.empty:
        raise ValueError(
            f"{SOURCE_TABLE} contains no records."
        )

    required_columns = [
        "player_id",
        "player_name",
        "season",
        "batting_matches",
        "balls_faced",
        "bowling_matches",
        "legal_balls_bowled",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["player_id"].isna().any():
        raise ValueError("NULL player_id found.")

    if df["season"].isna().any():
        raise ValueError("NULL season found.")

    if df.duplicated(
        subset=["season", "player_id"]
    ).any():
        raise ValueError(
            "Duplicate player-season records found."
        )

    exposure_columns = [
        "batting_matches",
        "batting_innings",
        "balls_faced",
        "batting_runs",
        "bowling_matches",
        "bowling_innings",
        "legal_balls_bowled",
        "bowling_runs_conceded",
        "credited_wickets",
    ]

    for column in exposure_columns:
        if df[column].isna().any():
            raise ValueError(
                f"NULL exposure values found in {column}."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative exposure values found in {column}."
            )

    print(f"Source records loaded: {len(df):,}")
    print(
        f"Unique players: {df['player_id'].nunique():,}"
    )
    print(
        f"Seasons: {sorted(df['season'].unique().tolist())}"
    )

    return df


# ============================================================
# ROLE CLASSIFICATION
# ============================================================

def classify_roles(
    df,
    min_matches,
    min_batting_balls,
    min_bowling_balls,
):
    result = df.copy()

    result["batting_active"] = (
        (result["batting_matches"] >= min_matches)
        & (result["balls_faced"] >= min_batting_balls)
    )

    result["bowling_active"] = (
        (result["bowling_matches"] >= min_matches)
        & (
            result["legal_balls_bowled"]
            >= min_bowling_balls
        )
    )

    conditions = [
        (
            result["batting_active"]
            & result["bowling_active"]
        ),
        (
            result["batting_active"]
            & ~result["bowling_active"]
        ),
        (
            ~result["batting_active"]
            & result["bowling_active"]
        ),
    ]

    choices = [
        "All-rounder",
        "Batter",
        "Bowler",
    ]

    result["player_role"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="string",
    )

    for condition, role in zip(conditions, choices):
        result.loc[condition, "player_role"] = role

    result.loc[
        result["player_role"].isna(),
        "player_role",
    ] = "Limited evidence"

    return result


# ============================================================
# FINAL CLASSIFICATION
# ============================================================

def build_final_classification(df):
    result = classify_roles(
        df=df,
        min_matches=MIN_MATCHES,
        min_batting_balls=MIN_BATTING_BALLS,
        min_bowling_balls=MIN_BOWLING_BALLS,
    )

    result["classification_min_matches"] = MIN_MATCHES
    result["classification_min_batting_balls"] = (
        MIN_BATTING_BALLS
    )
    result["classification_min_bowling_balls"] = (
        MIN_BOWLING_BALLS
    )

    result["role_definition_version"] = "v1"

    # Ensure one and only one role per player-season.
    valid_roles = [
        "Batter",
        "Bowler",
        "All-rounder",
        "Limited evidence",
    ]

    if result["player_role"].isna().any():
        raise AssertionError(
            "Some player-season records have no role."
        )

    if not result["player_role"].isin(valid_roles).all():
        raise AssertionError(
            "Unexpected player role found."
        )

    if result.duplicated(
        subset=["season", "player_id"]
    ).any():
        raise AssertionError(
            "Duplicate player-season role records."
        )

    return result


# ============================================================
# ROLE SUMMARY
# ============================================================

def build_role_summary(df):
    summary = (
        df.groupby(
            ["season", "player_role"],
            as_index=False,
        )
        .agg(
            players=("player_id", "nunique"),
        )
    )

    totals = (
        df.groupby("season")["player_id"]
        .nunique()
        .rename("total_players")
        .reset_index()
    )

    summary = summary.merge(
        totals,
        on="season",
        how="left",
    )

    summary["percentage"] = (
        summary["players"]
        / summary["total_players"]
        * 100
    )

    return summary.sort_values(
        ["season", "player_role"]
    )


# ============================================================
# THRESHOLD SENSITIVITY ANALYSIS
# ============================================================

def build_threshold_sensitivity(df):
    records = []

    for season in sorted(df["season"].unique()):

        season_df = df.loc[
            df["season"] == season
        ].copy()

        total_players = season_df["player_id"].nunique()

        for min_matches in MATCH_THRESHOLDS:

            for min_batting_balls in BATTING_BALL_THRESHOLDS:

                for min_bowling_balls in BOWLING_BALL_THRESHOLDS:

                    classified = classify_roles(
                        df=season_df,
                        min_matches=min_matches,
                        min_batting_balls=min_batting_balls,
                        min_bowling_balls=min_bowling_balls,
                    )

                    counts = (
                        classified["player_role"]
                        .value_counts()
                    )

                    batters = int(
                        counts.get("Batter", 0)
                    )

                    bowlers = int(
                        counts.get("Bowler", 0)
                    )

                    all_rounders = int(
                        counts.get("All-rounder", 0)
                    )

                    limited_evidence = int(
                        counts.get("Limited evidence", 0)
                    )

                    classified_total = (
                        batters
                        + bowlers
                        + all_rounders
                        + limited_evidence
                    )

                    if classified_total != total_players:
                        raise AssertionError(
                            "Sensitivity classification "
                            "does not reconcile."
                        )

                    records.append({
                        "season": int(season),
                        "minimum_matches_per_discipline": (
                            min_matches
                        ),
                        "minimum_batting_balls": (
                            min_batting_balls
                        ),
                        "minimum_bowling_legal_balls": (
                            min_bowling_balls
                        ),
                        "total_players": total_players,
                        "batters": batters,
                        "bowlers": bowlers,
                        "all_rounders": all_rounders,
                        "limited_evidence": limited_evidence,
                        "batter_pct": (
                            batters / total_players * 100
                        ),
                        "bowler_pct": (
                            bowlers / total_players * 100
                        ),
                        "all_rounder_pct": (
                            all_rounders / total_players * 100
                        ),
                        "limited_evidence_pct": (
                            limited_evidence
                            / total_players
                            * 100
                        ),
                    })

    return pd.DataFrame(records)


# ============================================================
# VALIDATION
# ============================================================

def validate_classification(source_df, role_df, summary_df):

    print("\nVALIDATION")
    print("-" * 65)

    # 1. Row count preservation
    assert len(source_df) == len(role_df)

    print("PASS: Player-season row count preserved.")

    # 2. Player-season uniqueness
    assert not role_df.duplicated(
        subset=["season", "player_id"]
    ).any()

    print("PASS: Player-season keys are unique.")

    # 3. Every record has exactly one role
    assert role_df["player_role"].notna().all()

    print("PASS: Every player-season has one role.")

    # 4. Role counts reconcile
    role_totals = (
        summary_df.groupby("season")["players"]
        .sum()
        .sort_index()
    )

    source_totals = (
        source_df.groupby("season")["player_id"]
        .nunique()
        .sort_index()
    )

    pd.testing.assert_series_equal(
        role_totals,
        source_totals,
        check_names=False,
    )

    print("PASS: Role counts reconcile by season.")

    # 5. Classification conditions
    expected_batting = (
        (role_df["batting_matches"] >= MIN_MATCHES)
        & (role_df["balls_faced"] >= MIN_BATTING_BALLS)
    )

    expected_bowling = (
        (role_df["bowling_matches"] >= MIN_MATCHES)
        & (
            role_df["legal_balls_bowled"]
            >= MIN_BOWLING_BALLS
        )
    )

    assert (
        role_df["batting_active"].values
        == expected_batting.values
    ).all()

    assert (
        role_df["bowling_active"].values
        == expected_bowling.values
    ).all()

    print("PASS: Role thresholds applied correctly.")

    # 6. All-rounder validation
    all_rounders = role_df.loc[
        role_df["player_role"] == "All-rounder"
    ]

    assert all_rounders["batting_active"].all()
    assert all_rounders["bowling_active"].all()

    print("PASS: All-rounders meet both thresholds.")

    # 7. Batter validation
    batters = role_df.loc[
        role_df["player_role"] == "Batter"
    ]

    assert batters["batting_active"].all()
    assert (~batters["bowling_active"]).all()

    print("PASS: Batter classification is consistent.")

    # 8. Bowler validation
    bowlers = role_df.loc[
        role_df["player_role"] == "Bowler"
    ]

    assert bowlers["bowling_active"].all()
    assert (~bowlers["batting_active"]).all()

    print("PASS: Bowler classification is consistent.")

    # 9. Limited evidence validation
    limited = role_df.loc[
        role_df["player_role"] == "Limited evidence"
    ]

    assert (~limited["batting_active"]).all()
    assert (~limited["bowling_active"]).all()

    print(
        "PASS: Limited-evidence classification is consistent."
    )


# ============================================================
# EXPORT RESULTS
# ============================================================

def export_results(
    con,
    role_df,
    summary_df,
    sensitivity_df,
):
    # Persist authoritative classification in DuckDB.
    con.register("role_classification_df", role_df)

    con.execute(f"""
        CREATE OR REPLACE TABLE {OUTPUT_TABLE} AS
        SELECT *
        FROM role_classification_df
    """)

    con.unregister("role_classification_df")

    # Export CSVs.
    role_df.to_csv(
        OUTPUT_DIR / "player_season_role_classification.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "player_role_summary.csv",
        index=False,
    )

    sensitivity_df.to_csv(
        OUTPUT_DIR / "player_role_threshold_sensitivity.csv",
        index=False,
    )

    print("\nOUTPUT FILES")
    print("-" * 65)
    print(f"DuckDB table: {OUTPUT_TABLE}")
    print(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FINAL PLAYER ROLE CLASSIFICATION")
    print("=" * 75)

    con = connect_database()

    try:
        # Load source
        source_df = load_player_coverage(con)

        # Build classification
        role_df = build_final_classification(source_df)

        # Build summaries
        summary_df = build_role_summary(role_df)

        sensitivity_df = build_threshold_sensitivity(
            source_df
        )

        # Validate
        validate_classification(
            source_df,
            role_df,
            summary_df,
        )

        # Display results
        print("\nFINAL PLAYER ROLE SUMMARY")
        print("-" * 65)
        print(
            summary_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.2f}",
            )
        )

        print("\nTHRESHOLD SENSITIVITY")
        print("-" * 65)
        print(
            sensitivity_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.2f}",
            )
        )

        # Export
        export_results(
            con,
            role_df,
            summary_df,
            sensitivity_df,
        )

        print("\nPASS: Player-role classification completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

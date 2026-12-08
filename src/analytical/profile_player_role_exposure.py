
from pathlib import Path

import duckdb
import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DB_PATH = Path("data/dpl.duckdb")

OUTPUT_DIR = Path(
    "data/processed/player_role_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# Candidate thresholds for diagnostic sensitivity analysis.
# These are not final classification rules.

MIN_MATCHES_OPTIONS = [2, 3]
MIN_BATTING_BALLS_OPTIONS = [30, 60, 90]
MIN_BOWLING_BALLS_OPTIONS = [30, 60, 90]


# ---------------------------------------------------------
# LOAD PLAYER-SEASON COVERAGE
# ---------------------------------------------------------

def load_player_coverage():

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True,
    )

    try:
        df = con.execute(
            """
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

            FROM PLAYER_SEASON_COVERAGE

            ORDER BY
                season,
                player_name
            """
        ).fetchdf()

    finally:
        con.close()

    numeric_columns = [
        "matches_involved",
        "batting_matches",
        "batting_innings",
        "batting_delivery_records",
        "balls_faced",
        "batting_runs",
        "bowling_matches",
        "bowling_innings",
        "bowling_delivery_records",
        "legal_balls_bowled",
        "bowling_runs_conceded",
        "credited_wickets",
    ]

    df[numeric_columns] = (
        df[numeric_columns].fillna(0)
    )

    print("\nPLAYER-SEASON COVERAGE")
    print("-" * 65)

    print(f"Records: {len(df):,}")

    print(
        "Unique players:",
        df["player_id"].nunique(),
    )

    print(
        "Seasons:",
        sorted(df["season"].unique()),
    )

    return df


# ---------------------------------------------------------
# EXPOSURE DISTRIBUTION
# ---------------------------------------------------------

def calculate_exposure_distribution(df):

    metrics = {
        "Batting matches": "batting_matches",
        "Batting innings": "batting_innings",
        "Balls faced": "balls_faced",
        "Batting runs": "batting_runs",
        "Bowling matches": "bowling_matches",
        "Bowling innings": "bowling_innings",
        "Legal balls bowled": "legal_balls_bowled",
        "Bowling runs conceded": "bowling_runs_conceded",
        "Credited wickets": "credited_wickets",
    }

    records = []

    for season, group in df.groupby("season"):

        for metric_name, column in metrics.items():

            values = group[column].astype(float)

            records.append({
                "season": int(season),
                "metric": metric_name,
                "players": len(values),
                "zero_exposure_players": int(
                    (values == 0).sum()
                ),
                "positive_exposure_players": int(
                    (values > 0).sum()
                ),
                "minimum": values.min(),
                "p10": values.quantile(0.10),
                "p25": values.quantile(0.25),
                "median": values.median(),
                "p75": values.quantile(0.75),
                "p90": values.quantile(0.90),
                "maximum": values.max(),
                "mean": values.mean(),
            })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "role_exposure_distribution.csv",
        index=False,
    )

    return result


# ---------------------------------------------------------
# PARTICIPATION PROFILE
# ---------------------------------------------------------

def calculate_participation_profile(df):

    records = []

    for season, group in df.groupby("season"):

        batting = group["balls_faced"] > 0
        bowling = group["legal_balls_bowled"] > 0

        both = batting & bowling

        records.append({
            "season": int(season),
            "total_players": len(group),

            "batting_participants": int(batting.sum()),
            "bowling_participants": int(bowling.sum()),
            "both_disciplines": int(both.sum()),

            "batting_only": int(
                (batting & ~bowling).sum()
            ),

            "bowling_only": int(
                (~batting & bowling).sum()
            ),

            "neither": int(
                (~batting & ~bowling).sum()
            ),

            "batting_and_bowling_reconciliation": (
                int(batting.sum())
                + int(bowling.sum())
                - int(both.sum())
            ),
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "role_participation_profile.csv",
        index=False,
    )

    return result


# ---------------------------------------------------------
# THRESHOLD SENSITIVITY ANALYSIS
# ---------------------------------------------------------

def calculate_threshold_sensitivity(df):

    records = []

    for season, group in df.groupby("season"):

        for min_matches in MIN_MATCHES_OPTIONS:

            for min_batting_balls in (
                MIN_BATTING_BALLS_OPTIONS
            ):

                for min_bowling_balls in (
                    MIN_BOWLING_BALLS_OPTIONS
                ):

                    # Meaningful batting participation.
                    batting_active = (
                        (group["batting_matches"] >= min_matches)
                        & (
                            group["balls_faced"]
                            >= min_batting_balls
                        )
                    )

                    # Meaningful bowling participation.
                    bowling_active = (
                        (group["bowling_matches"] >= min_matches)
                        & (
                            group["legal_balls_bowled"]
                            >= min_bowling_balls
                        )
                    )

                    all_rounder = (
                        batting_active & bowling_active
                    )

                    batter = (
                        batting_active & ~bowling_active
                    )

                    bowler = (
                        ~batting_active & bowling_active
                    )

                    limited_evidence = (
                        ~batting_active & ~bowling_active
                    )

                    total = len(group)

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

                        "total_players": total,

                        "batters": int(batter.sum()),
                        "bowlers": int(bowler.sum()),
                        "all_rounders": int(
                            all_rounder.sum()
                        ),
                        "limited_evidence": int(
                            limited_evidence.sum()
                        ),

                        "batter_pct": (
                            batter.sum() / total * 100
                        ),

                        "bowler_pct": (
                            bowler.sum() / total * 100
                        ),

                        "all_rounder_pct": (
                            all_rounder.sum() / total * 100
                        ),

                        "limited_evidence_pct": (
                            limited_evidence.sum()
                            / total * 100
                        ),
                    })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "role_threshold_sensitivity.csv",
        index=False,
    )

    return result


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 75)
    print("PLAYER ROLE EXPOSURE ANALYSIS")
    print("=" * 75)

    df = load_player_coverage()

    # -----------------------------------------------------
    # 1. EXPOSURE DISTRIBUTION
    # -----------------------------------------------------

    exposure = calculate_exposure_distribution(df)

    print("\nEXPOSURE DISTRIBUTION")
    print("-" * 75)

    print(
        exposure.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # -----------------------------------------------------
    # 2. PARTICIPATION PROFILE
    # -----------------------------------------------------

    participation = calculate_participation_profile(
        df
    )

    print("\nPARTICIPATION PROFILE")
    print("-" * 75)

    print(
        participation.to_string(
            index=False,
        )
    )

    # -----------------------------------------------------
    # 3. THRESHOLD SENSITIVITY
    # -----------------------------------------------------

    sensitivity = calculate_threshold_sensitivity(
        df
    )

    print("\nTHRESHOLD SENSITIVITY")
    print("-" * 75)

    print(
        sensitivity.to_string(
            index=False,
            float_format=lambda x: f"{x:.1f}",
        )
    )

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    role_columns = [
        "batters",
        "bowlers",
        "all_rounders",
        "limited_evidence",
    ]

    invalid = sensitivity[
        sensitivity[role_columns].sum(axis=1)
        != sensitivity["total_players"]
    ]

    if not invalid.empty:
        raise ValueError(
            "Role classification counts do not reconcile."
        )

    print("\nOUTPUT FILES")
    print(OUTPUT_DIR)

    print(
        "\nPASS: Player-role exposure analysis completed."
    )


if __name__ == "__main__":
    main()

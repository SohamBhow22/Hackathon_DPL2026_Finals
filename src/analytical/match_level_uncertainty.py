
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/match_level_uncertainty")

BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ratio(
    numerator,
    denominator,
    rng,
    replicates=BOOTSTRAP_REPLICATES,
):
    """
    Resample match-level observations with replacement.

    Returns percentile 95% confidence interval for:
        100 * sum(numerator) / sum(denominator)
    """

    n = len(numerator)

    if n < 2:
        return np.nan, np.nan

    sampled_indices = rng.integers(
        low=0,
        high=n,
        size=(replicates, n),
    )

    sampled_numerator = numerator[sampled_indices].sum(axis=1)
    sampled_denominator = denominator[sampled_indices].sum(axis=1)

    valid = sampled_denominator > 0

    estimates = (
        100.0
        * sampled_numerator[valid]
        / sampled_denominator[valid]
    )

    if len(estimates) == 0:
        return np.nan, np.nan

    lower, upper = np.percentile(
        estimates,
        [2.5, 97.5],
    )

    return lower, upper


def calculate_batter_uncertainty(df, rng, context_name):

    results = []

    grouping = [
        "season",
        "player_id",
        "player_name",
        "player_team",
        "context_value",
    ]

    for keys, group in df.groupby(grouping):

        balls = group["balls_faced"].to_numpy(dtype=float)
        runs = group["batting_runs"].to_numpy(dtype=float)

        total_balls = balls.sum()
        total_runs = runs.sum()
        matches = len(group)

        point_estimate = (
            100.0 * total_runs / total_balls
        )

        lower, upper = bootstrap_ratio(
            runs,
            balls,
            rng,
        )

        results.append({
            "season": keys[0],
            "player_id": keys[1],
            "player_name": keys[2],
            "player_team": keys[3],
            "context_type": context_name,
            "context_value": keys[4],
            "matches": matches,
            "balls_faced": total_balls,
            "batting_runs": total_runs,
            "scoring_rate_per_100_balls": point_estimate,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "ci_width": upper - lower
                if pd.notna(lower) else np.nan,
            "uncertainty_status": (
                "Insufficient matches for bootstrap interval"
                if matches < 2
                else "Bootstrap interval available"
            ),
        })

    return pd.DataFrame(results)


def calculate_bowler_uncertainty(df, rng):

    results = []

    grouping = [
        "season",
        "player_id",
        "player_name",
        "player_team",
        "context_value",
    ]

    for keys, group in df.groupby(grouping):

        balls = group["legal_balls"].to_numpy(dtype=float)
        runs = group["runs_conceded"].to_numpy(dtype=float)
        wickets = group["credited_wickets"].to_numpy(dtype=float)

        total_balls = balls.sum()
        total_runs = runs.sum()
        total_wickets = wickets.sum()
        matches = len(group)

        economy = 6.0 * total_runs / total_balls

        wicket_rate = (
            100.0 * total_wickets / total_balls
        )

        economy_lower, economy_upper = bootstrap_ratio(
            runs,
            balls,
            rng,
        )

        wicket_lower, wicket_upper = bootstrap_ratio(
            wickets,
            balls,
            rng,
        )

        # Economy uses runs per 100 balls from bootstrap_ratio.
        # Convert to the conventional runs-per-six-balls scale.
        economy_lower = economy_lower * 0.06
        economy_upper = economy_upper * 0.06

        results.append({
            "season": keys[0],
            "player_id": keys[1],
            "player_name": keys[2],
            "player_team": keys[3],
            "context_value": keys[4],
            "matches": matches,
            "legal_balls": total_balls,
            "runs_conceded": total_runs,
            "credited_wickets": total_wickets,

            "economy_rate": economy,
            "economy_ci_95_lower": economy_lower,
            "economy_ci_95_upper": economy_upper,
            "economy_ci_width": (
                economy_upper - economy_lower
                if pd.notna(economy_lower) else np.nan
            ),

            "wickets_per_100_balls": wicket_rate,
            "wicket_rate_ci_95_lower": wicket_lower,
            "wicket_rate_ci_95_upper": wicket_upper,
            "wicket_rate_ci_width": (
                wicket_upper - wicket_lower
                if pd.notna(wicket_lower) else np.nan
            ),

            "uncertainty_status": (
                "Insufficient matches for bootstrap interval"
                if matches < 2
                else "Bootstrap interval available"
            ),
        })

    return pd.DataFrame(results)


def validate_output(df, key_columns, lower_columns, upper_columns):

    if df.duplicated(key_columns).any():
        raise ValueError("Duplicate player-context records detected.")

    for lower_col, upper_col in zip(
        lower_columns,
        upper_columns,
    ):

        valid = df[lower_col].notna() & df[upper_col].notna()

        if (
            df.loc[valid, lower_col]
            > df.loc[valid, upper_col]
        ).any():
            raise ValueError("Invalid confidence interval ordering.")


def main():

    print("=" * 75)
    print("MATCH-LEVEL BOOTSTRAP UNCERTAINTY ANALYSIS")
    print("=" * 75)

    rng = np.random.default_rng(RANDOM_SEED)

    con = duckdb.connect(DB_PATH, read_only=True)

    try:

        batter_phase = con.execute("""
            SELECT *
            FROM BATTER_MATCH_PHASE_PERFORMANCE
        """).fetchdf()

        batter_position = con.execute("""
            SELECT *
            FROM BATTER_MATCH_POSITION_PERFORMANCE
        """).fetchdf()

        bowler_phase = con.execute("""
            SELECT *
            FROM BOWLER_MATCH_PHASE_PERFORMANCE
        """).fetchdf()

    finally:
        con.close()

    # Verify match-level uniqueness before resampling.
    if batter_phase.duplicated(
        ["season", "match_id", "player_id", "context_value"]
    ).any():
        raise ValueError("Duplicate batter-phase match records.")

    if batter_position.duplicated(
        ["season", "match_id", "player_id", "context_value"]
    ).any():
        raise ValueError("Duplicate batter-position match records.")

    if bowler_phase.duplicated(
        ["season", "match_id", "player_id", "context_value"]
    ).any():
        raise ValueError("Duplicate bowler-phase match records.")

    # Calculate uncertainty.
    batter_phase_results = calculate_batter_uncertainty(
        batter_phase,
        rng,
        "Match phase",
    )

    batter_position_results = calculate_batter_uncertainty(
        batter_position,
        rng,
        "Batting position",
    )

    bowler_results = calculate_bowler_uncertainty(
        bowler_phase,
        rng,
    )

    # Validate confidence intervals.
    common_batter_keys = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    validate_output(
        batter_phase_results,
        common_batter_keys,
        ["ci_95_lower"],
        ["ci_95_upper"],
    )

    validate_output(
        batter_position_results,
        common_batter_keys,
        ["ci_95_lower"],
        ["ci_95_upper"],
    )

    validate_output(
        bowler_results,
        [
            "season",
            "player_id",
            "context_value",
        ],
        [
            "economy_ci_95_lower",
            "wicket_rate_ci_95_lower",
        ],
        [
            "economy_ci_95_upper",
            "wicket_rate_ci_95_upper",
        ],
    )

    # Export.
    batter_phase_results.to_csv(
        OUTPUT_DIR / "batter_phase_uncertainty.csv",
        index=False,
    )

    batter_position_results.to_csv(
        OUTPUT_DIR / "batter_position_uncertainty.csv",
        index=False,
    )

    bowler_results.to_csv(
        OUTPUT_DIR / "bowler_phase_uncertainty.csv",
        index=False,
    )

    # Summary.
    for name, df in [
        ("Batter phase", batter_phase_results),
        ("Batter position", batter_position_results),
        ("Bowler phase", bowler_results),
    ]:

        print(f"\n{name.upper()}")
        print(f"Player-context records: {len(df):,}")

        print(
            "Records with fewer than 2 matches:",
            int((df["matches"] < 2).sum()),
        )

        print(
            "Median matches per player-context:",
            round(df["matches"].median(), 2),
        )

        print(
            "Median exposure:",
            round(
                (
                    df["balls_faced"].median()
                    if "balls_faced" in df.columns
                    else df["legal_balls"].median()
                ),
                2,
            ),
        )

    print("\nEXPORTED FILES")

    print(OUTPUT_DIR / "batter_phase_uncertainty.csv")
    print(OUTPUT_DIR / "batter_position_uncertainty.csv")
    print(OUTPUT_DIR / "bowler_phase_uncertainty.csv")

    print("\nPASS: Match-level bootstrap uncertainty completed.")


if __name__ == "__main__":
    main()


from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("data/processed/match_level_uncertainty")
MATCH_DIR = Path("data/processed/match_level_performance")
OUTPUT_DIR = Path("data/processed/empirical_shrinkage")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def estimate_between_player_variance(deviations, standard_errors):
    """
    Method-of-moments estimate:

    Between-player variance =
        observed variance of deviations
        - average measurement variance

    Negative estimates are constrained to zero.
    """

    valid = (
        deviations.notna()
        & standard_errors.notna()
        & np.isfinite(deviations)
        & np.isfinite(standard_errors)
    )

    d = deviations[valid].astype(float)
    se = standard_errors[valid].astype(float)

    if len(d) < 3:
        return np.nan

    observed_variance = d.var(ddof=1)
    average_measurement_variance = (se ** 2).mean()

    return max(
        0.0,
        observed_variance - average_measurement_variance,
    )


def apply_shrinkage(
    df,
    grouping_columns,
    deviation_column,
    se_column,
    output_prefix,
):
    """
    Estimate empirical shrinkage separately for each season/context.
    """

    df = df.copy()

    df[f"{output_prefix}_tau_squared"] = np.nan
    df[f"{output_prefix}_shrinkage_weight"] = np.nan
    df[f"{output_prefix}_adjusted_advantage"] = np.nan

    for _, indices in df.groupby(
        grouping_columns,
        dropna=False,
    ).groups.items():

        group = df.loc[indices]

        tau_squared = estimate_between_player_variance(
            group[deviation_column],
            group[se_column],
        )

        if pd.isna(tau_squared):
            continue

        df.loc[
            indices,
            f"{output_prefix}_tau_squared"
        ] = tau_squared

        valid = (
            group[deviation_column].notna()
            & group[se_column].notna()
            & np.isfinite(group[deviation_column])
            & np.isfinite(group[se_column])
        )

        valid_indices = group.index[valid]

        if len(valid_indices) == 0:
            continue

        measurement_variance = (
            group.loc[valid_indices, se_column] ** 2
        )

        if tau_squared == 0:
            weights = pd.Series(
                0.0,
                index=valid_indices,
            )
        else:
            weights = (
                tau_squared
                / (tau_squared + measurement_variance)
            )

        df.loc[
            valid_indices,
            f"{output_prefix}_shrinkage_weight"
        ] = weights

        df.loc[
            valid_indices,
            f"{output_prefix}_adjusted_advantage"
        ] = (
            df.loc[valid_indices, deviation_column]
            * weights
        )

    return df


def create_batter_dataset(
    uncertainty,
    match_data,
    context_type,
):
    """
    Create player-level deviations from leave-one-player-out
    population scoring-rate benchmarks.
    """

    keys = [
        "season",
        "player_id",
        "player_name",
        "player_team",
        "context_value",
    ]

    player_totals = (
        match_data.groupby(keys, as_index=False)
        .agg(
            player_runs=("batting_runs", "sum"),
            player_balls=("balls_faced", "sum"),
        )
    )

    population = (
        player_totals.groupby(
            ["season", "context_value"],
            as_index=False,
        )
        .agg(
            population_players=("player_id", "nunique"),
            population_runs=("player_runs", "sum"),
            population_balls=("player_balls", "sum"),
        )
    )

    result = uncertainty.merge(
        player_totals,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    result = result.merge(
        population,
        on=["season", "context_value"],
        how="left",
        validate="many_to_one",
    )

    result["benchmark_players"] = (
        result["population_players"] - 1
    )

    result["benchmark_runs"] = (
        result["population_runs"] - result["player_runs"]
    )

    result["benchmark_balls"] = (
        result["population_balls"] - result["player_balls"]
    )

    result["benchmark_rate_per_100"] = (
        100.0
        * result["benchmark_runs"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["observed_advantage"] = (
        result["scoring_rate_per_100_balls"]
        - result["benchmark_rate_per_100"]
    )

    result["standard_error"] = (
        result["ci_95_upper"] - result["ci_95_lower"]
    ) / (2 * 1.96)

    result["context_type"] = context_type

    if (result["benchmark_balls"] <= 0).any():
        raise ValueError("Invalid batter benchmark exposure.")

    return result


def create_bowler_dataset(uncertainty, match_data):

    keys = [
        "season",
        "player_id",
        "player_name",
        "player_team",
        "context_value",
    ]

    player_totals = (
        match_data.groupby(keys, as_index=False)
        .agg(
            player_balls=("legal_balls", "sum"),
            player_runs=("runs_conceded", "sum"),
            player_wickets=("credited_wickets", "sum"),
        )
    )

    population = (
        player_totals.groupby(
            ["season", "context_value"],
            as_index=False,
        )
        .agg(
            population_players=("player_id", "nunique"),
            population_balls=("player_balls", "sum"),
            population_runs=("player_runs", "sum"),
            population_wickets=("player_wickets", "sum"),
        )
    )

    result = uncertainty.merge(
        player_totals,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    result = result.merge(
        population,
        on=["season", "context_value"],
        how="left",
        validate="many_to_one",
    )

    result["benchmark_players"] = (
        result["population_players"] - 1
    )

    result["benchmark_balls"] = (
        result["population_balls"] - result["player_balls"]
    )

    result["benchmark_runs"] = (
        result["population_runs"] - result["player_runs"]
    )

    result["benchmark_wickets"] = (
        result["population_wickets"] - result["player_wickets"]
    )

    result["benchmark_economy"] = (
        6.0
        * result["benchmark_runs"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    result["benchmark_wickets_per_100"] = (
        100.0
        * result["benchmark_wickets"]
        / result["benchmark_balls"].replace(0, np.nan)
    )

    # Positive economy advantage means fewer runs conceded
    # than the leave-one-player-out benchmark.
    result["economy_advantage"] = (
        result["benchmark_economy"]
        - result["economy_rate"]
    )

    # Positive wicket advantage means more wickets per 100 balls.
    result["wicket_advantage"] = (
        result["wickets_per_100_balls"]
        - result["benchmark_wickets_per_100"]
    )

    result["economy_standard_error"] = (
        result["economy_ci_95_upper"]
        - result["economy_ci_95_lower"]
    ) / (2 * 1.96)

    result["wicket_standard_error"] = (
        result["wicket_rate_ci_95_upper"]
        - result["wicket_rate_ci_95_lower"]
    ) / (2 * 1.96)

    if (result["benchmark_balls"] <= 0).any():
        raise ValueError("Invalid bowler benchmark exposure.")

    return result


def main():

    print("=" * 75)
    print("EMPIRICAL BAYES SHRINKAGE")
    print("=" * 75)

    # Load bootstrap uncertainty outputs.
    batter_phase_uncertainty = pd.read_csv(
        INPUT_DIR / "batter_phase_uncertainty.csv"
    )

    batter_position_uncertainty = pd.read_csv(
        INPUT_DIR / "batter_position_uncertainty.csv"
    )

    bowler_uncertainty = pd.read_csv(
        INPUT_DIR / "bowler_phase_uncertainty.csv"
    )

    # Load match-level performance observations.
    batter_phase_matches = pd.read_csv(
        MATCH_DIR / "batter_match_phase.csv"
    )

    batter_position_matches = pd.read_csv(
        MATCH_DIR / "batter_match_position.csv"
    )

    bowler_phase_matches = pd.read_csv(
        MATCH_DIR / "bowler_match_phase.csv"
    )

    # Construct leave-one-player-out deviations.
    batter_phase = create_batter_dataset(
        batter_phase_uncertainty,
        batter_phase_matches,
        "Match phase",
    )

    batter_position = create_batter_dataset(
        batter_position_uncertainty,
        batter_position_matches,
        "Batting position",
    )

    bowler_phase = create_bowler_dataset(
        bowler_uncertainty,
        bowler_phase_matches,
    )

    # Apply shrinkage to batter scoring advantage.
    batter_grouping = [
        "season",
        "context_value",
    ]

    batter_phase = apply_shrinkage(
        batter_phase,
        batter_grouping,
        "observed_advantage",
        "standard_error",
        "scoring",
    )

    batter_position = apply_shrinkage(
        batter_position,
        batter_grouping,
        "observed_advantage",
        "standard_error",
        "scoring",
    )

    # Apply shrinkage to bowler economy and wicket advantages.
    bowler_grouping = [
        "season",
        "context_value",
    ]

    bowler_phase = apply_shrinkage(
        bowler_phase,
        bowler_grouping,
        "economy_advantage",
        "economy_standard_error",
        "economy",
    )

    bowler_phase = apply_shrinkage(
        bowler_phase,
        bowler_grouping,
        "wicket_advantage",
        "wicket_standard_error",
        "wicket",
    )

    # Validate output.
    if batter_phase["player_id"].isna().any():
        raise ValueError("Missing batter IDs.")

    if batter_position["player_id"].isna().any():
        raise ValueError("Missing batter position IDs.")

    if bowler_phase["player_id"].isna().any():
        raise ValueError("Missing bowler IDs.")

    # Export.
    batter_phase.to_csv(
        OUTPUT_DIR / "batter_phase_shrinkage.csv",
        index=False,
    )

    batter_position.to_csv(
        OUTPUT_DIR / "batter_position_shrinkage.csv",
        index=False,
    )

    bowler_phase.to_csv(
        OUTPUT_DIR / "bowler_phase_shrinkage.csv",
        index=False,
    )

    # Print summaries.
    
    # Print summaries.
    summaries = [
        (
            "BATTER PHASE",
            batter_phase,
            "scoring_shrinkage_weight",
            "observed_advantage",
            "scoring_adjusted_advantage",
        ),
        (
            "BATTER POSITION",
            batter_position,
            "scoring_shrinkage_weight",
            "observed_advantage",
            "scoring_adjusted_advantage",
        ),
        (
            "BOWLER ECONOMY",
            bowler_phase,
            "economy_shrinkage_weight",
            "economy_advantage",
            "economy_adjusted_advantage",
        ),
        (
            "BOWLER WICKETS",
            bowler_phase,
            "wicket_shrinkage_weight",
            "wicket_advantage",
            "wicket_adjusted_advantage",
        ),
    ]

    for (
        name,
        df,
        weight_col,
        observed_col,
        adjusted_col,
    ) in summaries:

        valid = (
            df[weight_col].notna()
            & df[observed_col].notna()
            & df[adjusted_col].notna()
        )

        print(f"\n{name}")
        print(f"Total records: {len(df):,}")
        print(f"Records with estimated shrinkage: {valid.sum():,}")
        print(f"Records without estimated shrinkage: {(~valid).sum():,}")

        if valid.any():

            print(
                "Median shrinkage weight:",
                round(df.loc[valid, weight_col].median(), 4),
            )

            print(
                "Median estimated between-player variance:",
                round(
                    df.loc[valid, weight_col.replace(
                        "shrinkage_weight",
                        "tau_squared"
                    )].median(),
                    4,
                ),
            )

            print(
                "Median observed advantage:",
                round(df.loc[valid, observed_col].median(), 4),
            )

            print(
                "Median adjusted advantage:",
                round(df.loc[valid, adjusted_col].median(), 4),
            )

    print("\nEXPORTED FILES")
    print(OUTPUT_DIR / "batter_phase_shrinkage.csv")
    print(OUTPUT_DIR / "batter_position_shrinkage.csv")
    print(OUTPUT_DIR / "bowler_phase_shrinkage.csv")

    print("\nPASS: Empirical shrinkage estimation completed.")



if __name__ == "__main__":
    main()

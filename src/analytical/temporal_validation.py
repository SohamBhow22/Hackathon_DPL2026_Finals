
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROCESSED = Path("data/processed")
OUTPUT_DIR = PROCESSED / "temporal_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_SEASON = 2025
TEST_SEASON = 2026


# ---------------------------------------------------------
# METRIC EVALUATION
# ---------------------------------------------------------

def calculate_metric_record(
    df,
    actual_col,
    prediction_col,
    weight_col,
    role,
    metric_name,
    prediction_method,
    scope,
):
    """
    Calculate prediction errors for one metric and evaluation scope.
    Spearman correlation is calculated within individual phases.
    """

    required = [
        "player_id",
        actual_col,
        prediction_col,
        weight_col,
    ]

    valid = (
        df[required].notna().all(axis=1)
        & (df[weight_col] > 0)
    )

    evaluated = df.loc[valid].copy()

    if evaluated.empty:
        return None

    actual = evaluated[actual_col].astype(float)
    predicted = evaluated[prediction_col].astype(float)
    weights = evaluated[weight_col].astype(float)

    errors = actual - predicted

    # Avoid pooled ranking across different match phases.
    spearman = np.nan

    if scope != "All phases":
        if actual.nunique() > 1 and predicted.nunique() > 1:
            spearman = actual.rank(
                method="average"
            ).corr(
                predicted.rank(method="average")
            )

    return {
        "role": role,
        "metric": metric_name,
        "scope": scope,
        "prediction_method": prediction_method,
        "records": len(evaluated),
        "unique_players": evaluated["player_id"].nunique(),
        "actual_exposure": weights.sum(),
        "mae": np.mean(np.abs(errors)),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "weighted_mae": np.average(
            np.abs(errors),
            weights=weights,
        ),
        "weighted_rmse": np.sqrt(
            np.average(
                errors ** 2,
                weights=weights,
            )
        ),
        "spearman_correlation": spearman,
    }



def evaluate_metric(
    df,
    role,
    metric_name,
    actual_col,
    prediction_columns,
    weight_col,
):
    """
    Evaluate all prediction methods on exactly the same observations.

    This prevents differences in evaluation population from
    influencing the comparison between prediction methods.
    """

    results = []

    # -----------------------------------------------------
    # COMMON EVALUATION POPULATION
    # -----------------------------------------------------

    required_columns = [
        "player_id",
        actual_col,
        weight_col,
    ]

    required_columns.extend(
        prediction_col
        for _, prediction_col in prediction_columns
    )

    common_df = df.dropna(
        subset=required_columns
    ).copy()

    common_df = common_df[
        common_df[weight_col] > 0
    ].copy()

    if common_df.empty:
        print(
            f"WARNING: No common observations for "
            f"{role} - {metric_name}"
        )
        return results

    print(
        f"\n{role} | {metric_name}"
        f"\nCommon evaluation records: {len(common_df)}"
        f"\nUnique players: {common_df['player_id'].nunique()}"
        f"\nEvaluation exposure: {common_df[weight_col].sum():.0f}"
    )

    # -----------------------------------------------------
    # OVERALL AND PHASE-SPECIFIC EVALUATION
    # -----------------------------------------------------

    scopes = [
        ("All phases", common_df)
    ]

    scopes.extend(
        (str(context), group)
        for context, group in common_df.groupby(
            "context_value",
            dropna=True,
        )
    )

    for scope, group in scopes:

        for method_name, prediction_col in prediction_columns:

            record = calculate_metric_record(
                group,
                actual_col,
                prediction_col,
                weight_col,
                role,
                metric_name,
                method_name,
                scope,
            )

            if record is not None:
                results.append(record)

    return results



# ---------------------------------------------------------
# BATTER TEMPORAL VALIDATION
# ---------------------------------------------------------

def validate_batters():

    training = pd.read_csv(
        PROCESSED
        / "empirical_shrinkage"
        / "batter_phase_shrinkage.csv"
    )

    testing = pd.read_csv(
        PROCESSED
        / "match_level_uncertainty"
        / "batter_phase_uncertainty.csv"
    )

    # 2025 training data.
    # Batter shrinkage file contains context_type.

    training = training[
        (training["season"] == TRAINING_SEASON)
        & (training["context_type"] == "Match phase")
    ].copy()

    # 2026 testing data.
    # Batter uncertainty file contains context_type.

    testing = testing[
        (testing["season"] == TEST_SEASON)
        & (testing["context_type"] == "Match phase")
    ].copy()

    # Retain records with an available shrinkage estimate.

    training = training[
        training["scoring_adjusted_advantage"].notna()
    ].copy()

    # Prediction 1: Conventional player estimate.

    training["conventional_prediction"] = (
        training["scoring_rate_per_100_balls"]
    )

    # Prediction 2: Context-only benchmark.

    training["context_benchmark_prediction"] = (
        training["benchmark_rate_per_100"]
    )

    # Prediction 3: Context benchmark + shrunk player advantage.

    training["adjusted_prediction"] = (
        training["benchmark_rate_per_100"]
        + training["scoring_adjusted_advantage"]
    )

    training = training[
        [
            "player_id",
            "context_value",
            "player_name",
            "scoring_shrinkage_weight",
            "conventional_prediction",
            "context_benchmark_prediction",
            "adjusted_prediction",
        ]
    ]

    testing = testing[
        [
            "player_id",
            "context_value",
            "scoring_rate_per_100_balls",
            "balls_faced",
            "matches",
        ]
    ].rename(
        columns={
            "scoring_rate_per_100_balls": "actual_2026",
            "balls_faced": "test_exposure",
            "matches": "test_matches",
        }
    )

    result = training.merge(
        testing,
        on=[
            "player_id",
            "context_value",
        ],
        how="inner",
        validate="one_to_one",
    )

    result = result.dropna(
        subset=[
            "actual_2026",
            "conventional_prediction",
            "context_benchmark_prediction",
            "adjusted_prediction",
        ]
    )

    print("\nBATTER TEMPORAL VALIDATION")

    print(
        "Matched player-context records:",
        len(result),
    )

    print(
        "Unique players:",
        result["player_id"].nunique(),
    )

    print(
        "2026 balls faced:",
        result["test_exposure"].sum(),
    )

    return result


# ---------------------------------------------------------
# BOWLER TEMPORAL VALIDATION
# ---------------------------------------------------------

def validate_bowlers():

    training = pd.read_csv(
        PROCESSED
        / "empirical_shrinkage"
        / "bowler_phase_shrinkage.csv"
    )

    testing = pd.read_csv(
        PROCESSED
        / "match_level_uncertainty"
        / "bowler_phase_uncertainty.csv"
    )

    # 2025 training data.
    #
    # IMPORTANT:
    # The bowler shrinkage file is already phase-level.
    # It does not contain context_type.
    # Therefore, filter by season only.

    training = training[
        training["season"] == TRAINING_SEASON
    ].copy()

    # 2026 testing data.
    #
    # IMPORTANT:
    # The bowler uncertainty file is also already phase-level.
    # It does not contain context_type.
    # Therefore, filter by season only.

    testing = testing[
        testing["season"] == TEST_SEASON
    ].copy()

    # -----------------------------------------------------
    # ECONOMY RATE PREDICTIONS
    # -----------------------------------------------------

    training["conventional_economy"] = (
        training["economy_rate"]
    )

    training["context_benchmark_economy"] = (
        training["benchmark_economy"]
    )

    training["adjusted_economy"] = (
        training["benchmark_economy"]
        - training["economy_adjusted_advantage"]
    )

    # -----------------------------------------------------
    # WICKET RATE PREDICTIONS
    # -----------------------------------------------------

    training["conventional_wickets"] = (
        training["wickets_per_100_balls"]
    )

    training["context_benchmark_wickets"] = (
        training["benchmark_wickets_per_100"]
    )

    training["adjusted_wickets"] = (
        training["benchmark_wickets_per_100"]
        + training["wicket_adjusted_advantage"]
    )

    # Keep all records here.
    # Economy and wicket-rate eligibility is evaluated separately.

    training = training[
        [
            "player_id",
            "context_value",
            "player_name",
            "economy_shrinkage_weight",
            "wicket_shrinkage_weight",
            "conventional_economy",
            "context_benchmark_economy",
            "adjusted_economy",
            "conventional_wickets",
            "context_benchmark_wickets",
            "adjusted_wickets",
        ]
    ]

    testing = testing[
        [
            "player_id",
            "context_value",
            "economy_rate",
            "wickets_per_100_balls",
            "legal_balls",
            "matches",
        ]
    ].rename(
        columns={
            "economy_rate": "actual_2026_economy",
            "wickets_per_100_balls": "actual_2026_wickets",
            "legal_balls": "test_exposure",
            "matches": "test_matches",
        }
    )

    result = training.merge(
        testing,
        on=[
            "player_id",
            "context_value",
        ],
        how="inner",
        validate="one_to_one",
    )

    # Separate availability checks for economy and wicket rate.

    economy_valid = result[
        [
            "actual_2026_economy",
            "conventional_economy",
            "context_benchmark_economy",
            "adjusted_economy",
        ]
    ].notna().all(axis=1)

    wicket_valid = result[
        [
            "actual_2026_wickets",
            "conventional_wickets",
            "context_benchmark_wickets",
            "adjusted_wickets",
        ]
    ].notna().all(axis=1)

    print("\nBOWLER TEMPORAL VALIDATION")

    print(
        "Matched player-context records:",
        len(result),
    )

    print(
        "Economy evaluable records:",
        int(economy_valid.sum()),
    )

    print(
        "Economy unique players:",
        result.loc[
            economy_valid,
            "player_id",
        ].nunique(),
    )

    print(
        "Wicket-rate evaluable records:",
        int(wicket_valid.sum()),
    )

    print(
        "Wicket-rate unique players:",
        result.loc[
            wicket_valid,
            "player_id",
        ].nunique(),
    )

    print(
        "2026 legal balls (all matched records):",
        result["test_exposure"].sum(),
    )

    return result


# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------

def evaluate_models(
    batter_df,
    bowler_df,
):

    metrics = []

    # -----------------------------------------------------
    # BATTER SCORING RATE
    # -----------------------------------------------------

    metrics.extend(
        evaluate_metric(
            batter_df,
            "Batter",
            "Scoring rate per 100 balls",
            "actual_2026",
            [
                (
                    "Conventional player estimate",
                    "conventional_prediction",
                ),
                (
                    "Context-only benchmark",
                    "context_benchmark_prediction",
                ),
                (
                    "Context-adjusted + shrinkage",
                    "adjusted_prediction",
                ),
            ],
            "test_exposure",
        )
    )

    # -----------------------------------------------------
    # BOWLER ECONOMY RATE
    # -----------------------------------------------------

    metrics.extend(
        evaluate_metric(
            bowler_df,
            "Bowler",
            "Economy rate",
            "actual_2026_economy",
            [
                (
                    "Conventional player estimate",
                    "conventional_economy",
                ),
                (
                    "Context-only benchmark",
                    "context_benchmark_economy",
                ),
                (
                    "Context-adjusted + shrinkage",
                    "adjusted_economy",
                ),
            ],
            "test_exposure",
        )
    )

    # -----------------------------------------------------
    # BOWLER WICKET RATE
    # -----------------------------------------------------

    metrics.extend(
        evaluate_metric(
            bowler_df,
            "Bowler",
            "Wickets per 100 balls",
            "actual_2026_wickets",
            [
                (
                    "Conventional player estimate",
                    "conventional_wickets",
                ),
                (
                    "Context-only benchmark",
                    "context_benchmark_wickets",
                ),
                (
                    "Context-adjusted + shrinkage",
                    "adjusted_wickets",
                ),
            ],
            "test_exposure",
        )
    )

    return pd.DataFrame(metrics)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 75)

    print(
        "TEMPORAL VALIDATION: "
        "2025 TRAINING / 2026 HOLDOUT"
    )

    print("=" * 75)

    batter_results = validate_batters()

    bowler_results = validate_bowlers()

    metrics = evaluate_models(
        batter_results,
        bowler_results,
    )

    # -----------------------------------------------------
    # EXPORT PLAYER-LEVEL PREDICTIONS AND OUTCOMES
    # -----------------------------------------------------

    batter_results.to_csv(
        OUTPUT_DIR / "batter_temporal_predictions.csv",
        index=False,
    )

    bowler_results.to_csv(
        OUTPUT_DIR / "bowler_temporal_predictions.csv",
        index=False,
    )

    metrics.to_csv(
        OUTPUT_DIR / "temporal_validation_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\nMODEL COMPARISON")

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_DIR)

    print("\nPASS: Temporal validation completed.")


if __name__ == "__main__":
    main()

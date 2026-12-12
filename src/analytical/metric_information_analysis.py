
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"

BATTER_SOURCE = "BATTER_PLAYER_CONTEXT_METRICS"
BOWLER_SOURCE = "BOWLER_PLAYER_CONTEXT_METRICS"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "metric_information"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORRELATION_TABLE = "METRIC_CORRELATION_DIAGNOSTICS"
REDUNDANCY_TABLE = "METRIC_REDUNDANCY_DIAGNOSTICS"
PREDICTION_TABLE = "METRIC_INCREMENTAL_PREDICTION"
SUMMARY_TABLE = "METRIC_INFORMATION_SUMMARY"

TRAIN_SEASON = 2025
TEST_SEASON = 2026

N_FOLDS = 5
RIDGE_ALPHA = 1.0
MIN_CORRELATION_RECORDS = 15
MIN_PREDICTION_RECORDS = 25


# ============================================================
# METRIC DEFINITIONS
# ============================================================

BATTER_METRICS = [
    "scoring_rate",
    "boundary_ball_pct",
    "non_dot_ball_pct",
    "batting_dot_ball_pct",
    "boundary_run_pct",
]

BOWLER_METRICS = [
    "economy_rate",
    "dot_ball_pct",
    "wickets_per_100_balls",
]

BATTER_PRIMARY = "scoring_rate"
BATTER_SUPPORTING = [
    "boundary_ball_pct",
    "boundary_run_pct",
]

BOWLER_PRIMARY = "economy_rate"
BOWLER_SUPPORTING = ["dot_ball_pct"]

BOWLER_WICKET_METRIC = "wickets_per_100_balls"


# ============================================================
# DATABASE
# ============================================================

def connect_database():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    return duckdb.connect(str(DB_PATH))


def table_exists(con, table_name):
    return con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE lower(table_name) = lower(?)
        """,
        [table_name],
    ).fetchone()[0] > 0


def get_columns(con, table_name):
    if not table_exists(con, table_name):
        raise ValueError(
            f"Required table not found: {table_name}"
        )

    return con.execute(
        f"DESCRIBE SELECT * FROM {table_name}"
    ).df()["column_name"].tolist()


def validate_source_tables(con):
    required_common = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ]

    required_batter = required_common + BATTER_METRICS
    required_bowler = required_common + BOWLER_METRICS

    for table_name, required in [
        (BATTER_SOURCE, required_batter),
        (BOWLER_SOURCE, required_bowler),
    ]:
        columns = get_columns(con, table_name)

        missing = [
            col for col in required
            if col not in columns
        ]

        if missing:
            raise ValueError(
                f"{table_name} is missing required columns: {missing}"
            )

        count = con.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        print(f"{table_name}: {count:,} records")
        print("  Required columns validated.")


# ============================================================
# LOAD METRICS
# ============================================================

def load_metrics(con, table_name, metric_columns):
    selected = [
        "season",
        "player_id",
        "context_type",
        "context_value",
    ] + metric_columns

    columns_sql = ", ".join(
        f'"{column}"' for column in selected
    )

    df = con.execute(
        f"""
        SELECT {columns_sql}
        FROM {table_name}
        WHERE season IN (?, ?)
        """,
        [TRAIN_SEASON, TEST_SEASON],
    ).df()

    for column in metric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["season"] = pd.to_numeric(
        df["season"],
        errors="coerce",
    )

    df["player_id"] = pd.to_numeric(
        df["player_id"],
        errors="coerce",
    )

    return df


# ============================================================
# CORRELATION DIAGNOSTICS
# ============================================================

def calculate_correlations(
    df,
    discipline,
    metric_columns,
):
    results = []

    for season in [TRAIN_SEASON, TEST_SEASON]:
        season_df = df[df["season"] == season]

        for context_type, group in season_df.groupby(
            "context_type",
            dropna=False,
        ):
            for i, metric_a in enumerate(metric_columns):
                for metric_b in metric_columns[i + 1:]:
                    valid = group[
                        [metric_a, metric_b]
                    ].dropna()

                    n = len(valid)

                    if n < 3:
                        continue

                    pearson = valid[
                        metric_a
                    ].corr(
                        valid[metric_b],
                        method="pearson",
                    )

                    spearman = valid[
                        metric_a
                    ].corr(
                        valid[metric_b],
                        method="spearman",
                    )

                    results.append({
                        "discipline": discipline,
                        "season": season,
                        "context_type": context_type,
                        "metric_a": metric_a,
                        "metric_b": metric_b,
                        "observations": n,
                        "pearson_correlation": pearson,
                        "spearman_correlation": spearman,
                        "absolute_pearson": (
                            abs(pearson)
                            if pd.notna(pearson)
                            else np.nan
                        ),
                    })

    return pd.DataFrame(results)


def classify_redundancy(
    correlations,
    discipline,
):
    results = []

    for _, row in correlations.iterrows():
        r = row["pearson_correlation"]
        n = row["observations"]

        if pd.isna(r):
            classification = "Not estimable"
        elif n < MIN_CORRELATION_RECORDS:
            classification = "Insufficient sample"
        elif abs(r) >= 0.95:
            classification = "Very high correlation"
        elif abs(r) >= 0.85:
            classification = "High correlation"
        elif abs(r) >= 0.65:
            classification = "Moderate correlation"
        else:
            classification = "Lower correlation"

        results.append({
            "discipline": discipline,
            "season": row["season"],
            "context_type": row["context_type"],
            "metric_a": row["metric_a"],
            "metric_b": row["metric_b"],
            "observations": n,
            "pearson_correlation": r,
            "spearman_correlation": row["spearman_correlation"],
            "redundancy_classification": classification,
        })

    return pd.DataFrame(results)


# ============================================================
# MATHEMATICAL REDUNDANCY CHECKS
# ============================================================

def calculate_identity_diagnostics(
    batter_df,
    bowler_df,
):
    results = []

    # Batter dot-ball and non-dot-ball percentages
    # should be complementary when denominators agree.

    batter = batter_df.dropna(
        subset=[
            "batting_dot_ball_pct",
            "non_dot_ball_pct",
        ]
    ).copy()

    if not batter.empty:
        error = (
            batter["batting_dot_ball_pct"]
            + batter["non_dot_ball_pct"]
            - 100
        ).abs()

        results.append({
            "discipline": "Batting",
            "identity": "dot_ball_pct + non_dot_ball_pct = 100",
            "observations": len(error),
            "mean_absolute_identity_error": error.mean(),
            "maximum_absolute_identity_error": error.max(),
            "identity_status": (
                "PASS" if error.max() < 0.01 else "REVIEW"
            ),
        })

    # Boundary balls are a subset of non-dot balls.
    # This is a subset relationship, not an identity.

    subset = batter.dropna(
        subset=[
            "boundary_ball_pct",
            "non_dot_ball_pct",
        ]
    )

    if not subset.empty:
        violation = (
            subset["boundary_ball_pct"]
            > subset["non_dot_ball_pct"] + 0.01
        )

        results.append({
            "discipline": "Batting",
            "identity": "boundary_ball_pct <= non_dot_ball_pct",
            "observations": len(subset),
            "mean_absolute_identity_error": np.nan,
            "maximum_absolute_identity_error": np.nan,
            "identity_status": (
                "PASS" if not violation.any() else "REVIEW"
            ),
        })

    # Bowling dot-ball percentage and economy are related,
    # but not mathematically interchangeable.

    results.append({
        "discipline": "Bowling",
        "identity": "Economy and dot-ball rate are distinct outcomes",
        "observations": len(bowler_df),
        "mean_absolute_identity_error": np.nan,
        "maximum_absolute_identity_error": np.nan,
        "identity_status": "DESCRIPTIVE",
    })

    return pd.DataFrame(results)


# ============================================================
# PLAYER-HELD-OUT TEMPORAL VALIDATION
# ============================================================

def build_temporal_pairs(
    df,
    metric_columns,
    target_metric,
):
    train = df[
        df["season"] == TRAIN_SEASON
    ].copy()

    test = df[
        df["season"] == TEST_SEASON
    ].copy()

    keys = [
        "player_id",
        "context_type",
        "context_value",
    ]

    train = train[
        keys + metric_columns
    ].copy()

    test = test[
        keys + [target_metric]
    ].copy()

    train = train.rename(
        columns={
            metric: f"train_{metric}"
            for metric in metric_columns
        }
    )

    test = test.rename(
        columns={
            target_metric: "actual_2026"
        }
    )

    paired = train.merge(
        test,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    return paired


def ridge_predict(
    x_train,
    y_train,
    x_test,
    alpha=RIDGE_ALPHA,
):
    """
    Standardised ridge regression with an unpenalised intercept.
    Scaling parameters are calculated from training data only.
    """

    x_train = np.asarray(x_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)

    y_train = np.asarray(y_train, dtype=float)

    means = np.nanmean(x_train, axis=0)
    stds = np.nanstd(x_train, axis=0)

    stds[stds == 0] = 1.0

    x_train_scaled = (x_train - means) / stds
    x_test_scaled = (x_test - means) / stds

    x_train_design = np.column_stack([
        np.ones(len(x_train_scaled)),
        x_train_scaled,
    ])

    x_test_design = np.column_stack([
        np.ones(len(x_test_scaled)),
        x_test_scaled,
    ])

    penalty = np.eye(
        x_train_design.shape[1]
    ) * alpha

    penalty[0, 0] = 0.0

    coefficients = np.linalg.solve(
        x_train_design.T @ x_train_design + penalty,
        x_train_design.T @ y_train,
    )

    return x_test_design @ coefficients


def evaluate_temporal_models(
    paired,
    discipline,
    target_metric,
    baseline_features,
    expanded_features,
):
    records = []

    feature_names = list(dict.fromkeys(
        baseline_features + expanded_features
    ))

    required = (
        [f"train_{feature}" for feature in feature_names]
        + ["actual_2026", "player_id"]
    )

    data = paired.dropna(subset=required).copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna(subset=required)

    n = len(data)
    unique_players = data["player_id"].nunique()

    if (
        n < MIN_PREDICTION_RECORDS
        or unique_players < N_FOLDS
    ):
        return records

    # Deterministic player-level folds.
    # A player's contexts cannot be split across train/test folds.

    player_fold = (
        data["player_id"].astype("int64") % N_FOLDS
    )

    data["_fold"] = player_fold

    model_definitions = {
        "Baseline": baseline_features,
        "Expanded": expanded_features,
    }

    predictions = {
        name: np.full(len(data), np.nan)
        for name in model_definitions
    }

    for fold in range(N_FOLDS):
        train_mask = data["_fold"] != fold
        test_mask = data["_fold"] == fold

        if (
            train_mask.sum() < 10
            or test_mask.sum() == 0
        ):
            continue

        y_train = data.loc[
            train_mask,
            "actual_2026",
        ].to_numpy(dtype=float)

        for model_name, features in model_definitions.items():
            feature_columns = [
                f"train_{feature}"
                for feature in features
            ]

            x_train = data.loc[
                train_mask,
                feature_columns,
            ].to_numpy(dtype=float)

            x_test = data.loc[
                test_mask,
                feature_columns,
            ].to_numpy(dtype=float)

            predictions[model_name][
                np.where(test_mask)[0]
            ] = ridge_predict(
                x_train,
                y_train,
                x_test,
            )

    actual = data["actual_2026"].to_numpy(
        dtype=float
    )

    for model_name, pred in predictions.items():
        valid = (
            np.isfinite(actual)
            & np.isfinite(pred)
        )

        if not valid.any():
            continue

        errors = actual[valid] - pred[valid]

        records.append({
            "discipline": discipline,
            "target_metric": target_metric,
            "model": model_name,
            "observations": int(valid.sum()),
            "players": int(
                data.loc[valid, "player_id"].nunique()
            ),
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
        })

    return records


# ============================================================
# ANALYSIS ORCHESTRATION
# ============================================================

def run_analysis(con):
    print("\nLOADING PLAYER CONTEXT METRICS")
    print("-" * 70)

    batter_df = load_metrics(
        con,
        BATTER_SOURCE,
        BATTER_METRICS,
    )

    bowler_df = load_metrics(
        con,
        BOWLER_SOURCE,
        BOWLER_METRICS,
    )

    print(
        f"Batting records: {len(batter_df):,}"
    )
    print(
        f"Bowling records: {len(bowler_df):,}"
    )

    # --------------------------------------------------------
    # Correlations
    # --------------------------------------------------------

    print("\nCALCULATING CORRELATIONS")

    batter_corr = calculate_correlations(
        batter_df,
        "Batting",
        BATTER_METRICS,
    )

    bowler_corr = calculate_correlations(
        bowler_df,
        "Bowling",
        BOWLER_METRICS,
    )

    correlations = pd.concat(
        [batter_corr, bowler_corr],
        ignore_index=True,
    )

    redundancy = pd.concat([
        classify_redundancy(
            batter_corr,
            "Batting",
        ),
        classify_redundancy(
            bowler_corr,
            "Bowling",
        ),
    ], ignore_index=True)

    # --------------------------------------------------------
    # Mathematical identities
    # --------------------------------------------------------

    identity_diagnostics = calculate_identity_diagnostics(
        batter_df,
        bowler_df,
    )

    # --------------------------------------------------------
    # Temporal prediction
    # --------------------------------------------------------

    print("\nBUILDING TEMPORAL PLAYER PAIRS")

    batter_pairs = build_temporal_pairs(
        batter_df,
        BATTER_METRICS,
        BATTER_PRIMARY,
    )

    # Economy-rate target pairs
    bowler_pairs = build_temporal_pairs(
        bowler_df,
        BOWLER_METRICS,
        "economy_rate",
    )

    # Wicket-rate target pairs
    bowler_wicket_pairs = build_temporal_pairs(
        bowler_df,
        BOWLER_METRICS,
        BOWLER_WICKET_METRIC,
    )

    prediction_results = []

    # Batting:
    # Baseline: scoring rate.
    # Expanded: scoring rate + boundary-ball percentage
    #           + boundary-run percentage.
    #
    # Non-dot-ball percentage is excluded from the expanded
    # model because it is the complement of dot-ball percentage.

    prediction_results.extend(
        evaluate_temporal_models(
            batter_pairs,
            "Batting",
            "scoring_rate",
            baseline_features=[
                "scoring_rate",
            ],
            expanded_features=[
                "scoring_rate",
                "boundary_ball_pct",
                "boundary_run_pct",
            ],
        )
    )

    # Bowling economy:
    # Test whether dot-ball percentage adds information
    # beyond economy and wicket rate.

    prediction_results.extend(
        evaluate_temporal_models(
            bowler_pairs,
            "Bowling",
            "economy_rate",
            baseline_features=[
                "economy_rate",
                "wickets_per_100_balls",
            ],
            expanded_features=[
                "economy_rate",
                "wickets_per_100_balls",
                "dot_ball_pct",
            ],
        )
    )

    # Bowling wicket rate:
    # Test whether dot-ball percentage adds information
    # when wicket rate is the target.

    prediction_results.extend(
        evaluate_temporal_models(
            bowler_wicket_pairs,
            "Bowling",
            "wickets_per_100_balls",
            baseline_features=[
                "economy_rate",
                "wickets_per_100_balls",
            ],
            expanded_features=[
                "economy_rate",
                "wickets_per_100_balls",
                "dot_ball_pct",
            ],
        )
    )

    predictions = pd.DataFrame(
        prediction_results
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_rows = []

    if not predictions.empty:
        for (discipline, target), group in predictions.groupby(
            ["discipline", "target_metric"]
        ):
            baseline = group[
                group["model"] == "Baseline"
            ]

            expanded = group[
                group["model"] == "Expanded"
            ]

            if baseline.empty or expanded.empty:
                continue

            base = baseline.iloc[0]
            full = expanded.iloc[0]

            mae_change = (
                base["mae"] - full["mae"]
            )

            rmse_change = (
                base["rmse"] - full["rmse"]
            )

            summary_rows.append({
                "discipline": discipline,
                "target_metric": target,
                "baseline_mae": base["mae"],
                "expanded_mae": full["mae"],
                "mae_improvement": mae_change,
                "mae_improvement_pct": (
                    mae_change / base["mae"] * 100
                    if base["mae"] != 0 else np.nan
                ),
                "baseline_rmse": base["rmse"],
                "expanded_rmse": full["rmse"],
                "rmse_improvement": rmse_change,
                "rmse_improvement_pct": (
                    rmse_change / base["rmse"] * 100
                    if base["rmse"] != 0 else np.nan
                ),
                "observations": full["observations"],
                "players": full["players"],
            })

    summary = pd.DataFrame(summary_rows)

    # --------------------------------------------------------
    # Persist outputs in DuckDB
    # --------------------------------------------------------

    outputs = {
        CORRELATION_TABLE: correlations,
        REDUNDANCY_TABLE: redundancy,
        PREDICTION_TABLE: predictions,
        SUMMARY_TABLE: summary,
        "METRIC_IDENTITY_DIAGNOSTICS": identity_diagnostics,
    }

    for table_name, df in outputs.items():
        con.register("output_df", df)

        con.execute(
            f"DROP TABLE IF EXISTS {table_name}"
        )

        con.execute(
            f"CREATE TABLE {table_name} AS "
            "SELECT * FROM output_df"
        )

        con.unregister("output_df")

        print(
            f"Created {table_name}: {len(df):,} rows"
        )

    # --------------------------------------------------------
    # External diagnostic exports
    # --------------------------------------------------------

    correlations.to_csv(
        OUTPUT_DIR / "metric_correlations.csv",
        index=False,
    )

    redundancy.to_csv(
        OUTPUT_DIR / "metric_redundancy.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR / "metric_incremental_prediction.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "metric_information_summary.csv",
        index=False,
    )

    identity_diagnostics.to_csv(
        OUTPUT_DIR / "metric_identity_diagnostics.csv",
        index=False,
    )

    return {
        "correlations": correlations,
        "redundancy": redundancy,
        "predictions": predictions,
        "summary": summary,
        "identity": identity_diagnostics,
    }


# ============================================================
# REPORT
# ============================================================

def print_report(results):
    print("\n" + "=" * 75)
    print("METRIC REDUNDANCY AND INCREMENTAL INFORMATION REPORT")
    print("=" * 75)

    print("\n1. MATHEMATICAL IDENTITY CHECKS")
    print("-" * 75)

    if results["identity"].empty:
        print("No identity diagnostics available.")
    else:
        print(
            results["identity"].to_string(
                index=False
            )
        )

    print("\n2. STRONG CORRELATIONS")
    print("-" * 75)

    strong = results["redundancy"][
        results["redundancy"][
            "redundancy_classification"
        ].isin([
            "Very high correlation",
            "High correlation",
        ])
    ]

    if strong.empty:
        print("No high-correlation pairs identified.")
    else:
        print(
            strong.sort_values(
                "pearson_correlation",
                key=lambda x: x.abs(),
                ascending=False,
            ).head(25).to_string(index=False)
        )

    print("\n3. INCREMENTAL PREDICTIVE VALUE")
    print("-" * 75)

    if results["summary"].empty:
        print(
            "No eligible temporal prediction comparisons. "
            "Inspect paired-player coverage and sample requirements."
        )
    else:
        print(
            results["summary"].round(4).to_string(
                index=False
            )
        )

    print("\n4. OUTPUT TABLES")
    print("-" * 75)

    print(CORRELATION_TABLE)
    print(REDUNDANCY_TABLE)
    print(PREDICTION_TABLE)
    print(SUMMARY_TABLE)
    print("METRIC_IDENTITY_DIAGNOSTICS")

    print("\nAnalysis completed.")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("METRIC REDUNDANCY AND INCREMENTAL INFORMATION ANALYSIS")
    print("=" * 75)

    print(f"DuckDB: {DB_PATH}")
    print(f"Reference season: {TRAIN_SEASON}")
    print(f"Evaluation season: {TEST_SEASON}")

    con = connect_database()

    try:
        validate_source_tables(con)

        results = run_analysis(con)

        print_report(results)

    finally:
        con.close()


if __name__ == "__main__":
    main()

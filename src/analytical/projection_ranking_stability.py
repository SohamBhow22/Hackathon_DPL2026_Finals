
from pathlib import Path
from itertools import combinations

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
    / "retention"
    / "projection_stability"
)

SOURCE_TABLE = "RETENTION_PROJECTION_SENSITIVITY"

METHODS = [
    "observed_pvar",
    "uncapped_projection",
    "capped_2x",
    "capped_3x",
]

PRIMARY_METHOD = "capped_2x"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# The corrected comparison grain.
COMPARISON_KEYS = [
    "season",
    "discipline",
    "metric",
    "context_type",
    "context_value",
    "player_role",
    "focal_player_id",
    "observed_striker_order_group",
]

CANDIDATE_KEY = COMPARISON_KEYS + [
    "alternative_player_id"
]


# ============================================================
# HELPERS
# ============================================================

def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"{filename}: {len(df):,} rows")
    return path


def spearman_correlation(series_a, series_b):
    """Calculate Spearman rank correlation using pandas."""

    if len(series_a) < 2:
        return float("nan")

    if series_a.nunique() < 2 or series_b.nunique() < 2:
        return float("nan")

    return series_a.corr(series_b, method="spearman")


def exposure_bucket(value):
    if pd.isna(value):
        return "Unknown"
    if value <= 1.5:
        return "Up to 1.5x"
    if value <= 2:
        return "1.5x–2x"
    if value <= 3:
        return "2x–3x"
    if value <= 5:
        return "3x–5x"
    return "Above 5x"


def comparison_label(row):
    """Readable identifier for an individual comparison."""

    return (
        f"{row['season']} | "
        f"{row['discipline']} | "
        f"{row['metric']} | "
        f"{row['context_value']} | "
        f"{row['focal_player_id']} | "
        f"{row['observed_striker_order_group']}"
    )


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data(con):

    print("\nLoading projection sensitivity data...")

    query = f"""
        SELECT
            season,
            discipline,
            metric,
            context_type,
            context_value,
            player_role,

            focal_player_id,
            focal_player_name,

            observed_striker_order_group,

            alternative_player_id,
            alternative_player_name,

            projection_method,
            sensitivity_rank,
            sensitivity_pvar,

            alternative_observed_pvar,

            focal_phase_exposure_balls,
            alternative_phase_exposure_balls,

            raw_exposure_multiplier,
            effective_multiplier,

            alternative_shrinkage_weight,
            alternative_uncertainty_status

        FROM {SOURCE_TABLE}

        WHERE projection_method IN (
            'observed_pvar',
            'uncapped_projection',
            'capped_2x',
            'capped_3x'
        )
    """

    df = con.execute(query).df()

    print(f"Loaded records: {len(df):,}")

    return df


def validate_data(df):

    print("\n" + "=" * 75)
    print("DATA VALIDATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. Required values
    # --------------------------------------------------------

    required = [
        "focal_player_id",
        "alternative_player_id",
        "projection_method",
        "sensitivity_rank",
        "sensitivity_pvar",
    ]

    missing = df[required].isna().sum()

    if missing.any():
        raise ValueError(
            "Missing values in required fields:\n"
            f"{missing[missing > 0]}"
        )

    # --------------------------------------------------------
    # 2. Expected projection methods
    # --------------------------------------------------------

    actual_methods = set(df["projection_method"].unique())

    if actual_methods != set(METHODS):
        raise ValueError(
            f"Unexpected projection methods: {actual_methods}"
        )

    # --------------------------------------------------------
    # 3. Duplicate candidate records at corrected grain
    # --------------------------------------------------------

    duplicate_mask = df.duplicated(
        subset=CANDIDATE_KEY + ["projection_method"],
        keep=False,
    )

    duplicate_rows = int(duplicate_mask.sum())

    print(
        f"Duplicate candidate-method rows: {duplicate_rows:,}"
    )

    if duplicate_rows:
        duplicates = df.loc[duplicate_mask].sort_values(
            CANDIDATE_KEY + ["projection_method"]
        )

        save_csv(
            duplicates,
            "validation_duplicate_candidates.csv",
        )

        raise ValueError(
            "Duplicate candidate records remain at the "
            "corrected comparison grain."
        )

    # --------------------------------------------------------
    # 4. Candidate population consistency
    # --------------------------------------------------------

    pool_counts = (
        df.groupby(
            COMPARISON_KEYS + ["projection_method"],
            dropna=False,
        )["alternative_player_id"]
        .nunique()
        .reset_index(name="candidate_count")
    )

    pool_pivot = pool_counts.pivot(
        index=COMPARISON_KEYS,
        columns="projection_method",
        values="candidate_count",
    )

    incomplete = pool_pivot.isna().any(axis=1)

    inconsistent = (
        pool_pivot.nunique(axis=1, dropna=False) > 1
    )

    invalid_pools = incomplete | inconsistent

    print(
        f"Comparison groups: {len(pool_pivot):,}"
    )

    print(
        f"Incomplete candidate pools: {int(incomplete.sum()):,}"
    )

    print(
        f"Inconsistent candidate pools: {int(inconsistent.sum()):,}"
    )

    if invalid_pools.any():

        invalid = pool_pivot.loc[invalid_pools].reset_index()

        save_csv(
            invalid,
            "validation_inconsistent_candidate_pools.csv",
        )

        raise ValueError(
            "Candidate populations differ across projection "
            "methods. Ranking stability cannot be calculated."
        )

    # --------------------------------------------------------
    # 5. Rank uniqueness within each comparison
    # --------------------------------------------------------

    rank_duplicate_mask = df.duplicated(
        subset=COMPARISON_KEYS
        + ["projection_method", "sensitivity_rank"],
        keep=False,
    )

    rank_duplicate_rows = int(rank_duplicate_mask.sum())

    print(
        f"Rows involved in repeated ranks: {rank_duplicate_rows:,}"
    )

    if rank_duplicate_rows:

        save_csv(
            df.loc[rank_duplicate_mask].sort_values(
                COMPARISON_KEYS
                + ["projection_method", "sensitivity_rank"]
            ),
            "validation_repeated_ranks.csv",
        )

        raise ValueError(
            "Repeated ranks detected within a comparison. "
            "Resolve ranking ties before proceeding."
        )

    print("\nAll validation checks passed.")

    return pool_pivot


# ============================================================
# BUILD CANDIDATE RANK MATRIX
# ============================================================

def build_rank_matrix(df):

    print("\nBuilding candidate rank matrix...")

    ranks = df.pivot(
        index=CANDIDATE_KEY,
        columns="projection_method",
        values="sensitivity_rank",
    ).reset_index()

    if ranks[METHODS].isna().any().any():
        raise ValueError(
            "Missing candidate ranks after pivot."
        )

    return ranks


# ============================================================
# PAIRWISE RANKING STABILITY
# ============================================================

def calculate_pairwise_stability(ranks):

    print("\nCalculating pairwise ranking stability...")

    results = []

    for comparison_values, group in ranks.groupby(
        COMPARISON_KEYS,
        dropna=False,
        sort=False,
    ):

        group = group.copy()

        candidate_count = len(group)

        if candidate_count == 0:
            continue

        comparison = dict(
            zip(COMPARISON_KEYS, comparison_values)
        )

        for method_a, method_b in combinations(METHODS, 2):

            a = group[
                ["alternative_player_id", method_a]
            ].rename(columns={method_a: "rank_a"})

            b = group[
                ["alternative_player_id", method_b]
            ].rename(columns={method_b: "rank_b"})

            paired = a.merge(
                b,
                on="alternative_player_id",
                how="inner",
                validate="one_to_one",
            )

            if len(paired) != candidate_count:
                raise ValueError(
                    "Candidate count changed during pairwise comparison."
                )

            # Rank 1 candidate.
            top_a = set(
                paired.loc[
                    paired["rank_a"] == 1,
                    "alternative_player_id",
                ]
            )

            top_b = set(
                paired.loc[
                    paired["rank_b"] == 1,
                    "alternative_player_id",
                ]
            )

            top1_agreement = bool(top_a == top_b)

            # Top-K overlap.
            top3_a = set(
                paired.loc[
                    paired["rank_a"] <= 3,
                    "alternative_player_id",
                ]
            )

            top3_b = set(
                paired.loc[
                    paired["rank_b"] <= 3,
                    "alternative_player_id",
                ]
            )

            top5_a = set(
                paired.loc[
                    paired["rank_a"] <= 5,
                    "alternative_player_id",
                ]
            )

            top5_b = set(
                paired.loc[
                    paired["rank_b"] <= 5,
                    "alternative_player_id",
                ]
            )

            top3_intersection = len(top3_a & top3_b)
            top5_intersection = len(top5_a & top5_b)

            top3_union = len(top3_a | top3_b)
            top5_union = len(top5_a | top5_b)

            top3_jaccard = (
                top3_intersection / top3_union
                if top3_union else float("nan")
            )

            top5_jaccard = (
                top5_intersection / top5_union
                if top5_union else float("nan")
            )

            # Full-ranking Spearman correlation.
            rho = spearman_correlation(
                paired["rank_a"],
                paired["rank_b"],
            )

            mean_absolute_rank_change = (
                paired["rank_a"] - paired["rank_b"]
            ).abs().mean()

            results.append({
                **comparison,

                "method_a": method_a,
                "method_b": method_b,

                "candidate_count": candidate_count,

                "top1_agreement": top1_agreement,

                "top3_overlap_count": top3_intersection,
                "top3_jaccard": top3_jaccard,

                "top5_overlap_count": top5_intersection,
                "top5_jaccard": top5_jaccard,

                "spearman_rank_correlation": rho,

                "mean_absolute_rank_change":
                    mean_absolute_rank_change,
            })

    result_df = pd.DataFrame(results)

    save_csv(
        result_df,
        "pairwise_ranking_stability.csv",
    )

    return result_df


# ============================================================
# 2X CAP — PRIMARY COMPARISON
# ============================================================

def calculate_primary_stability(pairwise):

    print("\nSummarising 2x cap against other methods...")

    primary = pairwise[
        (pairwise["method_a"] == PRIMARY_METHOD)
        | (pairwise["method_b"] == PRIMARY_METHOD)
    ].copy()

    primary["comparison_method"] = primary.apply(
        lambda row: (
            row["method_b"]
            if row["method_a"] == PRIMARY_METHOD
            else row["method_a"]
        ),
        axis=1,
    )

    summary = (
        primary.groupby(
            [
                "discipline",
                "metric",
                "context_type",
                "context_value",
                "observed_striker_order_group",
                "comparison_method",
            ],
            dropna=False,
        )
        .agg(
            comparison_groups=("top1_agreement", "count"),

            top1_agreement_rate=("top1_agreement", "mean"),

            mean_top3_overlap=("top3_overlap_count", "mean"),
            mean_top3_jaccard=("top3_jaccard", "mean"),

            mean_top5_overlap=("top5_overlap_count", "mean"),
            mean_top5_jaccard=("top5_jaccard", "mean"),

            mean_spearman=("spearman_rank_correlation", "mean"),

            median_spearman=("spearman_rank_correlation", "median"),

            mean_absolute_rank_change=(
                "mean_absolute_rank_change",
                "mean",
            ),
        )
        .reset_index()
    )

    save_csv(
        primary,
        "capped_2x_comparison_detail.csv",
    )

    save_csv(
        summary,
        "capped_2x_stability_summary.csv",
    )

    return primary, summary


# ============================================================
# CANDIDATE-LEVEL RANK MOVEMENT
# ============================================================

def calculate_rank_movement(ranks):

    print("\nCalculating candidate-level rank movement...")

    output = ranks.copy()

    for method in METHODS:

        output[f"rank_change_{method}_vs_2x"] = (
            output[method] - output[PRIMARY_METHOD]
        )

        output[f"abs_rank_change_{method}_vs_2x"] = (
            output[f"rank_change_{method}_vs_2x"].abs()
        )

    output["raw_exposure_bucket"] = (
        output["raw_exposure_multiplier"]
        .apply(exposure_bucket)
    )

    # Raw exposure multiplier is common across projection
    # methods, so retrieve it from the source separately.
    # This avoids accidentally selecting a method-specific
    # sensitivity field during the pivot.
    return output



def attach_exposure_information(ranks, df):

    # Explicitly select the 2x method. Do not use "first"
    # across all projection methods for effective_multiplier.
    exposure = (
        df.loc[
            df["projection_method"] == "capped_2x"
        ]
        .groupby(
            CANDIDATE_KEY,
            dropna=False,
        )
        .agg(
            raw_exposure_multiplier=(
                "raw_exposure_multiplier",
                "first",
            ),

            effective_multiplier_2x=(
                "effective_multiplier",
                "first",
            ),

            alternative_phase_exposure_balls=(
                "alternative_phase_exposure_balls",
                "first",
            ),

            focal_phase_exposure_balls=(
                "focal_phase_exposure_balls",
                "first",
            ),

            alternative_shrinkage_weight=(
                "alternative_shrinkage_weight",
                "first",
            ),

            alternative_uncertainty_status=(
                "alternative_uncertainty_status",
                "first",
            ),

            alternative_player_name=(
                "alternative_player_name",
                "first",
            ),

            focal_player_name=(
                "focal_player_name",
                "first",
            ),
        )
        .reset_index()
    )

    output = ranks.merge(
        exposure,
        on=CANDIDATE_KEY,
        how="left",
        validate="one_to_one",
    )

    if output["effective_multiplier_2x"].isna().any():
        raise ValueError(
            "Missing effective 2x exposure multipliers."
        )

    # Validate that the cap has actually been applied.
    invalid_cap = (
        output["effective_multiplier_2x"] > 2.0 + 1e-9
    )

    if invalid_cap.any():
        raise ValueError(
            "The 2x effective multiplier exceeds the cap."
        )

    # Rank movement against the primary 2x methodology.
    for method in METHODS:

        output[f"rank_change_{method}_vs_2x"] = (
            output[method] - output[PRIMARY_METHOD]
        )

        output[f"abs_rank_change_{method}_vs_2x"] = (
            output[f"rank_change_{method}_vs_2x"].abs()
        )

    output["raw_exposure_bucket"] = (
        output["raw_exposure_multiplier"]
        .apply(exposure_bucket)
    )

    save_csv(
        output,
        "candidate_rank_movement.csv",
    )

    return output



# ============================================================
# EXPOSURE SENSITIVITY
# ============================================================


def calculate_exposure_sensitivity(movement):

    print("\nCalculating final exposure sensitivity...")

    methods_to_compare = [
        "observed_pvar",
        "uncapped_projection",
        "capped_3x",
    ]

    results = []

    for method in methods_to_compare:

        change_column = (
            f"abs_rank_change_{method}_vs_2x"
        )

        summary = (
            movement.groupby(
                [
                    "discipline",
                    "metric",
                    "raw_exposure_bucket",
                ],
                dropna=False,
            )
            .agg(
                candidate_records=(change_column, "count"),

                mean_absolute_rank_change=(
                    change_column,
                    "mean",
                ),

                median_absolute_rank_change=(
                    change_column,
                    "median",
                ),

                p90_absolute_rank_change=(
                    change_column,
                    lambda x: x.quantile(0.90),
                ),

                maximum_absolute_rank_change=(
                    change_column,
                    "max",
                ),

                mean_raw_exposure_multiplier=(
                    "raw_exposure_multiplier",
                    "mean",
                ),

                median_raw_exposure_multiplier=(
                    "raw_exposure_multiplier",
                    "median",
                ),
            )
            .reset_index()
        )

        summary["comparison_method"] = method

        results.append(summary)

    result = pd.concat(
        results,
        ignore_index=True,
    )

    save_csv(
        result,
        "exposure_rank_sensitivity.csv",
    )

    return result



# ============================================================
# TOP-1 CANDIDATE CONSISTENCY
# ============================================================

def calculate_top1_candidates(ranks):

    print("\nCalculating top-ranked candidate consistency...")

    top1 = []

    for comparison_values, group in ranks.groupby(
        COMPARISON_KEYS,
        dropna=False,
        sort=False,
    ):

        comparison = dict(
            zip(COMPARISON_KEYS, comparison_values)
        )

        row = comparison.copy()

        for method in METHODS:

            winner = group.loc[
                group[method] == 1
            ]

            if len(winner) != 1:
                raise ValueError(
                    f"Expected one top-ranked candidate for {method}."
                )

            winner = winner.iloc[0]

            row[f"top1_{method}_player_id"] = (
                winner["alternative_player_id"]
            )

        row["all_methods_same_top1"] = len({
            row[f"top1_{method}_player_id"]
            for method in METHODS
        }) == 1

        row["capped_2x_same_as_observed"] = (
            row["top1_capped_2x_player_id"]
            == row["top1_observed_pvar_player_id"]
        )

        row["capped_2x_same_as_uncapped"] = (
            row["top1_capped_2x_player_id"]
            == row["top1_uncapped_projection_player_id"]
        )

        row["capped_2x_same_as_capped_3x"] = (
            row["top1_capped_2x_player_id"]
            == row["top1_capped_3x_player_id"]
        )

        top1.append(row)

    result = pd.DataFrame(top1)

    save_csv(
        result,
        "top1_candidate_consistency.csv",
    )

    return result



# ============================================================
# TOP-5 CANDIDATE CONSISTENCY
# ============================================================

def calculate_top5_consistency(ranks):

    print("\nCalculating four-method top-five consistency...")

    results = []

    for comparison_values, group in ranks.groupby(
        COMPARISON_KEYS,
        dropna=False,
        sort=False,
    ):

        comparison = dict(
            zip(COMPARISON_KEYS, comparison_values)
        )

        top5_sets = {}

        for method in METHODS:

            top5_sets[method] = set(
                group.loc[
                    group[method] <= 5,
                    "alternative_player_id",
                ]
            )

        common_candidates = set.intersection(
            *top5_sets.values()
        )

        union_candidates = set.union(
            *top5_sets.values()
        )

        results.append({
            **comparison,

            "candidate_count": len(group),

            "common_top5_candidates": len(
                common_candidates
            ),

            "four_method_top5_jaccard": (
                len(common_candidates) / len(union_candidates)
                if union_candidates else float("nan")
            ),

            "common_top5_player_ids": "|".join(
                str(x) for x in sorted(common_candidates)
            ),

            "capped_2x_top5_count": len(
                top5_sets["capped_2x"]
            ),
        })

    result = pd.DataFrame(results)

    save_csv(
        result,
        "four_method_top5_consistency.csv",
    )

    print(
        "\nMean number of common top-five candidates: "
        f"{result['common_top5_candidates'].mean():.2f}"
    )

    print(
        "Mean four-method top-five Jaccard: "
        f"{result['four_method_top5_jaccard'].mean():.1%}"
    )

    return result


# ============================================================
# SUMMARY DIAGNOSTICS
# ============================================================


def print_summary(
    pairwise,
    primary_summary,
    top1,
    movement,
):

    print("\n" + "=" * 75)
    print("RANKING STABILITY SUMMARY")
    print("=" * 75)

    print(
        f"\nComparison groups: {top1.shape[0]:,}"
    )

    print(
        "All four methods select the same top candidate: "
        f"{top1['all_methods_same_top1'].mean():.1%}"
    )

    print(
        "2x and observed PVAR select the same top candidate: "
        f"{top1['capped_2x_same_as_observed'].mean():.1%}"
    )

    print(
        "2x and uncapped select the same top candidate: "
        f"{top1['capped_2x_same_as_uncapped'].mean():.1%}"
    )

    print(
        "2x and 3x select the same top candidate: "
        f"{top1['capped_2x_same_as_capped_3x'].mean():.1%}"
    )

    # --------------------------------------------------------
    # A. Comparison-weighted ranking movement
    # --------------------------------------------------------

    comparison_weighted = (
        pairwise.groupby(
            ["method_a", "method_b"],
        )
        .agg(
            comparison_count=(
                "mean_absolute_rank_change",
                "count",
            ),

            mean_comparison_rank_change=(
                "mean_absolute_rank_change",
                "mean",
            ),

            median_comparison_rank_change=(
                "mean_absolute_rank_change",
                "median",
            ),

            mean_spearman=(
                "spearman_rank_correlation",
                "mean",
            ),

            mean_top5_jaccard=(
                "top5_jaccard",
                "mean",
            ),
        )
        .reset_index()
    )

    save_csv(
        comparison_weighted,
        "rank_movement_comparison_weighted.csv",
    )

    # --------------------------------------------------------
    # B. Candidate-weighted ranking movement
    # --------------------------------------------------------

    candidate_results = []

    for method in [
        "observed_pvar",
        "uncapped_projection",
        "capped_3x",
    ]:

        column = f"abs_rank_change_{method}_vs_2x"

        candidate_results.append({
            "comparison_method": method,

            "candidate_records": len(movement),

            "mean_absolute_rank_change": (
                movement[column].mean()
            ),

            "median_absolute_rank_change": (
                movement[column].median()
            ),

            "p90_absolute_rank_change": (
                movement[column].quantile(0.90)
            ),

            "maximum_absolute_rank_change": (
                movement[column].max()
            ),
        })

    candidate_weighted = pd.DataFrame(
        candidate_results
    )

    save_csv(
        candidate_weighted,
        "rank_movement_candidate_weighted.csv",
    )

    print("\nComparison-weighted rank movement:")
    print(comparison_weighted.to_string(index=False))

    print("\nCandidate-weighted rank movement:")
    print(candidate_weighted.to_string(index=False))

    print("\nPrimary 2x comparison summary:")
    print(primary_summary.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    print("=" * 75)
    print("PROJECTION RANKING STABILITY ANALYSIS")
    print("=" * 75)

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True,
    )

    try:

        df = load_data(con)

        validate_data(df)

    finally:
        con.close()

    ranks = build_rank_matrix(df)

    pairwise = calculate_pairwise_stability(ranks)

    primary_detail, primary_summary = (
        calculate_primary_stability(pairwise)
    )

    movement = attach_exposure_information(
        ranks,
        df,
    )

    exposure_summary = calculate_exposure_sensitivity(
        movement
    )

    top1 = calculate_top1_candidates(ranks)

    top5 = calculate_top5_consistency(ranks)

    print_summary(
        pairwise,
        primary_summary,
        top1,
        movement,
    )

    print_summary(
        pairwise,
        primary_summary,
        top1,
        movement,
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETE")
    print("=" * 75)

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated outputs:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()

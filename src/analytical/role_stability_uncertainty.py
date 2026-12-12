
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

BOOTSTRAP_REPS = 5000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95
MINIMUM_PLAYERS = 5


def spearman_correlation(x, y):
    """Calculate Spearman correlation without requiring SciPy."""
    x = pd.Series(x, dtype="float64")
    y = pd.Series(y, dtype="float64")

    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan

    return x.rank(method="average").corr(
        y.rank(method="average"),
        method="pearson",
    )


def bootstrap_spearman(x, y, rng):
    """
    Paired player-level bootstrap for Spearman correlation.

    Each sampled index selects both the 2025 and 2026 value
    belonging to the same player.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)
    observed = spearman_correlation(x, y)

    if n < MINIMUM_PLAYERS or not np.isfinite(observed):
        return {
            "observed_spearman": observed,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "probability_positive": np.nan,
            "valid_reps": 0,
            "failed_reps": BOOTSTRAP_REPS,
        }

    bootstrap_values = []

    for _ in range(BOOTSTRAP_REPS):
        indices = rng.integers(0, n, size=n)

        estimate = spearman_correlation(
            x[indices],
            y[indices],
        )

        if np.isfinite(estimate):
            bootstrap_values.append(estimate)

    bootstrap_values = np.asarray(bootstrap_values)

    if len(bootstrap_values) == 0:
        lower = np.nan
        upper = np.nan
        probability_positive = np.nan
    else:
        alpha = 1 - CONFIDENCE_LEVEL

        lower, upper = np.quantile(
            bootstrap_values,
            [alpha / 2, 1 - alpha / 2],
        )

        probability_positive = np.mean(
            bootstrap_values > 0
        )

    return {
        "observed_spearman": observed,
        "ci_lower": lower,
        "ci_upper": upper,
        "probability_positive": probability_positive,
        "valid_reps": len(bootstrap_values),
        "failed_reps": BOOTSTRAP_REPS - len(bootstrap_values),
    }


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    con = duckdb.connect(str(DB_PATH))

    try:
        table_exists = con.execute("""
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_schema = 'main'
              AND table_name = 'PLAYER_ROLE_STABILITY'
        """).fetchone()[0]

        if not table_exists:
            raise RuntimeError(
                "PLAYER_ROLE_STABILITY does not exist. "
                "Run role_stability_analysis.py first."
            )

        required_columns = {
            "player_id",
            "discipline",
            "role_2025",
            "metric",
            "exposure_threshold",
            "value_2025",
            "value_2026",
        }

        available_columns = {
            row[0]
            for row in con.execute("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'main'
                  AND table_name = 'PLAYER_ROLE_STABILITY'
            """).fetchall()
        }

        missing = required_columns - available_columns

        if missing:
            raise RuntimeError(
                f"PLAYER_ROLE_STABILITY missing columns: {sorted(missing)}"
            )

        data = con.execute("""
            SELECT
                player_id,
                discipline,
                role_2025,
                metric,
                exposure_threshold,
                value_2025,
                value_2026
            FROM PLAYER_ROLE_STABILITY
            WHERE value_2025 IS NOT NULL
              AND value_2026 IS NOT NULL
        """).fetchdf()

        rng = np.random.default_rng(RANDOM_SEED)

        results = []

        group_columns = [
            "discipline",
            "metric",
            "exposure_threshold",
            "role_2025",
        ]

        for keys, group in data.groupby(
            group_columns,
            dropna=False,
            sort=True,
        ):
            discipline, metric, threshold, role = keys

            result = bootstrap_spearman(
                group["value_2025"].to_numpy(),
                group["value_2026"].to_numpy(),
                rng,
            )

            n = group["player_id"].nunique()

            results.append({
                "discipline": discipline,
                "metric": metric,
                "exposure_threshold": int(threshold),
                "baseline_role": role,
                "players": n,
                **result,
                "confidence_level": CONFIDENCE_LEVEL,
                "bootstrap_repetitions": BOOTSTRAP_REPS,
                "random_seed": RANDOM_SEED,
                "sample_size_warning": (
                    "Small sample: interpret cautiously"
                    if n < 20
                    else " "
                ),
                "ci_excludes_zero": (
                    bool(
                        result["ci_lower"] > 0
                        or result["ci_upper"] < 0
                    )
                    if np.isfinite(result["ci_lower"])
                    and np.isfinite(result["ci_upper"])
                    else None
                ),
            })

        output = pd.DataFrame(results)

        con.register("bootstrap_results_input", output)
        con.execute("""
            DROP TABLE IF EXISTS ROLE_STABILITY_CORRELATION_UNCERTAINTY
        """)
        con.execute("""
            CREATE TABLE ROLE_STABILITY_CORRELATION_UNCERTAINTY AS
            SELECT *
            FROM bootstrap_results_input
        """)
        con.unregister("bootstrap_results_input")

        print("=" * 80)
        print("ROLE STABILITY: BOOTSTRAP UNCERTAINTY ANALYSIS")
        print("=" * 80)

        print(f"\nInput player-metric records: {len(data):,}")
        print(f"Bootstrap repetitions: {BOOTSTRAP_REPS:,}")
        print(f"Random seed: {RANDOM_SEED}")
        print(
            f"Confidence level: {CONFIDENCE_LEVEL:.0%}"
        )

        primary = output.loc[
            output["exposure_threshold"] == 30
        ].copy()

        print("\nPRIMARY ANALYSIS: 30-BALL EXPOSURE")
        print(
            primary[
                [
                    "discipline",
                    "metric",
                    "baseline_role",
                    "players",
                    "observed_spearman",
                    "ci_lower",
                    "ci_upper",
                    "valid_reps",
                    "sample_size_warning",
                    "ci_excludes_zero",
                ]
            ].to_string(index=False)
        )

        print("\nEXPOSURE SENSITIVITY: ALL THRESHOLDS")
        print(
            output[
                [
                    "discipline",
                    "metric",
                    "baseline_role",
                    "exposure_threshold",
                    "players",
                    "observed_spearman",
                    "ci_lower",
                    "ci_upper",
                ]
            ].sort_values(
                [
                    "discipline",
                    "metric",
                    "baseline_role",
                    "exposure_threshold",
                ]
            ).to_string(index=False)
        )

        print("\nBOOTSTRAP VALIDATION")
        print(
            "Total bootstrap attempts:",
            len(output) * BOOTSTRAP_REPS,
        )
        print(
            "Valid bootstrap estimates:",
            int(output["valid_reps"].sum()),
        )
        print(
            "Failed/degenerate estimates:",
            int(output["failed_reps"].sum()),
        )

        print("\nOUTPUT TABLE")
        print(
            "ROLE_STABILITY_CORRELATION_UNCERTAINTY:",
            len(output),
            "rows",
        )

        print("\nPASS: Bootstrap uncertainty analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

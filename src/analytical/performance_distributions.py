
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd


DB_PATH = Path("data/dpl.duckdb")
OUTPUT_DIR = Path("data/processed/distributions")
FIGURE_DIR = Path("reports/figures")

BATTING_METRICS = [
    "batting_runs",
    "balls_faced",
    "dismissals",
    "batting_average",
    "strike_rate",
    "boundary_frequency_pct",
    "dot_ball_pct",
    "boundary_runs_pct",
]

BOWLING_METRICS = [
    "credited_wickets",
    "legal_balls_bowled",
    "bowling_runs_conceded",
    "economy_rate",
    "bowling_strike_rate",
    "bowling_average",
    "dot_ball_pct",
]


def load_profiles(con, table_name):
    """Load and validate a player-season profile table."""

    df = con.execute(f"SELECT * FROM {table_name}").fetchdf()

    required = {"season", "player_id", "player_name"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{table_name}: missing columns {missing}")

    if df.duplicated(["season", "player_id"]).any():
        raise ValueError(f"{table_name}: duplicate player-season records")

    return df


def calculate_distributions(df, metrics, discipline):
    """Calculate descriptive statistics and IQR bounds."""

    summaries = []
    outliers = []

    for metric in metrics:

        for season, group in df.groupby("season"):

            values = pd.to_numeric(
                group[metric], errors="coerce"
            ).dropna()

            if values.empty:
                continue

            q1 = values.quantile(0.25)
            median = values.quantile(0.50)
            q3 = values.quantile(0.75)

            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            metric_outliers = group.loc[
                group[metric].notna()
                & (
                    (group[metric] < lower_bound)
                    | (group[metric] > upper_bound)
                )
            ].copy()

            summaries.append({
                "discipline": discipline,
                "season": int(season),
                "metric": metric,
                "observations": len(values),
                "mean": values.mean(),
                "median": median,
                "std_dev": values.std(),
                "minimum": values.min(),
                "q1": q1,
                "q3": q3,
                "p90": values.quantile(0.90),
                "p95": values.quantile(0.95),
                "maximum": values.max(),
                "skewness": values.skew(),
                "iqr": iqr,
                "lower_iqr_bound": lower_bound,
                "upper_iqr_bound": upper_bound,
                "outlier_count": len(metric_outliers),
                "outlier_pct": (
                    len(metric_outliers) / len(values) * 100
                ),
            })

            for _, row in metric_outliers.iterrows():

                value = row[metric]

                outliers.append({
                    "discipline": discipline,
                    "season": int(season),
                    "player_id": row["player_id"],
                    "player_name": row["player_name"],
                    "metric": metric,
                    "value": value,
                    "outlier_direction": (
                        "Below lower bound"
                        if value < lower_bound
                        else "Above upper bound"
                    ),
                    "lower_iqr_bound": lower_bound,
                    "upper_iqr_bound": upper_bound,
                })

    return pd.DataFrame(summaries), pd.DataFrame(outliers)


def save_table(con, df, table_name):
    """Replace a DuckDB table with the supplied DataFrame."""

    if df.empty:
        raise ValueError(f"{table_name}: no records generated")

    con.register("temp_output", df)

    con.execute(
        f"CREATE OR REPLACE TABLE {table_name} AS "
        "SELECT * FROM temp_output"
    )

    con.unregister("temp_output")


def create_distribution_plot(df, metric, discipline, filename):
    """Create a season-wise histogram for a performance metric."""

    fig, ax = plt.subplots(figsize=(9, 5))

    for season in sorted(df["season"].dropna().unique()):

        values = pd.to_numeric(
            df.loc[df["season"] == season, metric],
            errors="coerce"
        ).dropna()

        if not values.empty:
            ax.hist(
                values,
                bins=25,
                alpha=0.45,
                label=str(season)
            )

    ax.set_title(f"{discipline}: {metric.replace('_', ' ').title()}")
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_ylabel("Number of player-season records")
    ax.legend(title="Season")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH))

    try:
        print("Loading validated player-season profiles...")

        batting = load_profiles(
            con, "PLAYER_SEASON_BATTING_PROFILE"
        )

        bowling = load_profiles(
            con, "PLAYER_SEASON_BOWLING_PROFILE"
        )

        print(f"Batting records: {len(batting):,}")
        print(f"Bowling records: {len(bowling):,}")

        print("\nCalculating batting distributions...")

        batting_summary, batting_outliers = calculate_distributions(
            batting, BATTING_METRICS, "Batting"
        )

        print("Calculating bowling distributions...")

        bowling_summary, bowling_outliers = calculate_distributions(
            bowling, BOWLING_METRICS, "Bowling"
        )

        all_outliers = pd.concat(
            [batting_outliers, bowling_outliers],
            ignore_index=True
        )

        save_table(
            con,
            batting_summary,
            "PLAYER_SEASON_BATTING_DISTRIBUTION"
        )

        save_table(
            con,
            bowling_summary,
            "PLAYER_SEASON_BOWLING_DISTRIBUTION"
        )

        if not all_outliers.empty:
            save_table(
                con,
                all_outliers,
                "PLAYER_SEASON_PERFORMANCE_OUTLIERS"
            )

        batting_summary.to_csv(
            OUTPUT_DIR / "batting_distributions.csv",
            index=False
        )

        bowling_summary.to_csv(
            OUTPUT_DIR / "bowling_distributions.csv",
            index=False
        )

        all_outliers.to_csv(
            OUTPUT_DIR / "player_performance_outliers.csv",
            index=False
        )

        print("\nCreating distribution plots...")

        plot_metrics = [
            (batting, "batting_runs", "Batting", "batting_runs.png"),
            (batting, "strike_rate", "Batting", "batting_strike_rate.png"),
            (bowling, "credited_wickets", "Bowling", "bowling_wickets.png"),
            (bowling, "economy_rate", "Bowling", "bowling_economy.png"),
        ]

        for df, metric, discipline, filename in plot_metrics:
            create_distribution_plot(
                df,
                metric,
                discipline,
                FIGURE_DIR / filename
            )

        print("\nDISTRIBUTION SUMMARY")
        print("-" * 60)

        print(
            batting_summary[
                ["season", "metric", "observations",
                 "median", "p90", "skewness", "outlier_count"]
            ].to_string(index=False)
        )

        print("\nBOWLING DISTRIBUTIONS")
        print("-" * 60)

        print(
            bowling_summary[
                ["season", "metric", "observations",
                 "median", "p90", "skewness", "outlier_count"]
            ].to_string(index=False)
        )

        print("\nOUTLIER RECORDS:", len(all_outliers))

        print("\nPASS: Performance distribution analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

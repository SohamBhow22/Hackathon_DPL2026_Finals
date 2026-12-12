
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd


DB_PATH = Path("data/dpl.duckdb")
OUTPUT_DIR = Path("data/processed/venue_analysis")
FIGURE_DIR = Path("reports/figures")


def save_table(con, table_name):
    """Export a DuckDB table to CSV."""
    df = con.execute(
        f"SELECT * FROM {table_name}"
    ).fetchdf()

    df.to_csv(OUTPUT_DIR / f"{table_name.lower()}.csv", index=False)

    return df


def build_innings_profile(con):
    """
    Aggregate delivery records into one row per match innings.

    Source score is used for observed team runs.
    Validated wicket and legal-delivery flags are used
    for wicket and legal-ball calculations.
    """

    con.execute("""
        CREATE OR REPLACE TABLE VENUE_INNINGS_PROFILE AS

        SELECT
            p_match,
            year AS season,
            ground,
            country,
            inns,

            COUNT(*) AS delivery_records,

            COUNT(DISTINCT team_bat) AS batting_team_count,

            MIN(date) AS match_date,

            SUM(score) AS innings_runs,

            SUM(CASE
                WHEN is_wicket THEN 1
                ELSE 0
            END) AS innings_wickets,

            SUM(CASE
                WHEN is_legal_delivery THEN 1
                ELSE 0
            END) AS legal_balls,

            SUM(CASE
                WHEN is_run_reconciliation_anomaly THEN 1
                ELSE 0
            END) AS scoring_anomaly_records,

            SUM(CASE
                WHEN is_source_legal_ball_state_anomaly THEN 1
                ELSE 0
            END) AS legal_ball_state_anomaly_records,

            SUM(CASE
                WHEN is_bowler_runs_anomaly THEN 1
                ELSE 0
            END) AS bowler_runs_anomaly_records

        FROM IPL_ANALYTICAL_DELIVERIES

        GROUP BY
            p_match,
            year,
            ground,
            country,
            inns
    """)

    con.execute("""
        ALTER TABLE VENUE_INNINGS_PROFILE
        ADD COLUMN IF NOT EXISTS innings_run_rate DOUBLE
    """)

    con.execute("""
        UPDATE VENUE_INNINGS_PROFILE
        SET innings_run_rate =
            CASE
                WHEN legal_balls > 0
                THEN innings_runs * 6.0 / legal_balls
                ELSE NULL
            END
    """)


def build_venue_season_profile(con):

    con.execute("""
        CREATE OR REPLACE TABLE VENUE_SEASON_PROFILE AS

        SELECT
            season,
            ground,
            country,

            COUNT(DISTINCT p_match) AS matches,

            COUNT(*) AS innings,

            SUM(innings_runs) AS total_runs,

            SUM(innings_wickets) AS total_wickets,

            SUM(legal_balls) AS total_legal_balls,

            AVG(innings_runs) AS avg_runs_per_innings,

            MEDIAN(innings_runs) AS median_runs_per_innings,

            AVG(innings_wickets) AS avg_wickets_per_innings,

            SUM(innings_runs) * 6.0
                / NULLIF(SUM(legal_balls), 0)
                AS avg_innings_run_rate,

            MEDIAN(innings_run_rate) AS median_innings_run_rate,

            AVG(legal_balls) AS avg_legal_balls_per_innings,

            SUM(scoring_anomaly_records) AS scoring_anomaly_records,

            SUM(legal_ball_state_anomaly_records)
                AS legal_ball_state_anomaly_records

        FROM VENUE_INNINGS_PROFILE

        GROUP BY season, ground, country
    """)


def build_venue_phase_profile(con):

    con.execute("""
        CREATE OR REPLACE TABLE VENUE_PHASE_PROFILE AS

        SELECT
            year AS season,
            ground,
            country,
            match_phase,

            COUNT(*) AS delivery_records,

            COUNT(DISTINCT p_match) AS matches,

            COUNT(DISTINCT
                CAST(p_match AS VARCHAR)
                || '|'
                || CAST(inns AS VARCHAR)
            ) AS innings,

            SUM(score) AS total_runs,

            SUM(CASE
                WHEN is_wicket THEN 1
                ELSE 0
            END) AS total_wickets,

            SUM(CASE
                WHEN is_legal_delivery THEN 1
                ELSE 0
            END) AS legal_balls,

            AVG(score) AS avg_runs_per_delivery,

            SUM(score) * 6.0
                / NULLIF(
                    SUM(CASE
                        WHEN is_legal_delivery THEN 1
                        ELSE 0
                    END),
                    0
                ) AS phase_run_rate

        FROM IPL_ANALYTICAL_DELIVERIES

        WHERE match_phase IS NOT NULL

        GROUP BY
            year,
            ground,
            country,
            match_phase
    """)


def validate_outputs(con):

    innings_checks = con.execute("""
        SELECT
            COUNT(*) AS innings_records,

            COUNT(DISTINCT
                CAST(p_match AS VARCHAR)
                || '|'
                || CAST(inns AS VARCHAR)
            ) AS unique_match_innings,

            SUM(CASE
                WHEN innings_runs < 0 THEN 1
                ELSE 0
            END) AS negative_run_records,

            SUM(CASE
                WHEN innings_wickets > 10 THEN 1
                ELSE 0
            END) AS excess_wicket_records,

            SUM(CASE
                WHEN legal_balls < 0 THEN 1
                ELSE 0
            END) AS negative_ball_records,

            SUM(CASE
                WHEN batting_team_count != 1 THEN 1
                ELSE 0
            END) AS batting_team_consistency_failures

        FROM VENUE_INNINGS_PROFILE
    """).fetchdf()

    result = innings_checks.iloc[0]

    print("\nVENUE ANALYSIS VALIDATION")
    print("-" * 55)
    print(innings_checks.to_string(index=False))

    if result["innings_records"] != result["unique_match_innings"]:
        raise ValueError("Duplicate match-innings records detected")

    if result["negative_run_records"] > 0:
        raise ValueError("Negative innings runs detected")

    if result["excess_wicket_records"] > 0:
        raise ValueError("More than 10 wickets detected")

    if result["negative_ball_records"] > 0:
        raise ValueError("Negative legal-ball counts detected")

    if result["batting_team_consistency_failures"] > 0:
        raise ValueError("Batting-team consistency failures detected")

    print("\nPASS: Venue aggregation validation completed.")


def create_venue_charts(venue_df, innings_df, phase_df):

    # Select the ten most represented venues.
    top_venues = (
        venue_df.groupby("ground")["matches"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    # Pool season totals before calculating venue-level rates. A simple
    # mean of season averages would give small and large seasons equal weight.
    chart_totals = (
        venue_df[venue_df["ground"].isin(top_venues)]
        .groupby("ground", as_index=False)
        .agg(
            matches=("matches", "sum"),
            innings=("innings", "sum"),
            total_runs=("total_runs", "sum"),
            total_wickets=("total_wickets", "sum"),
            total_legal_balls=("total_legal_balls", "sum"),
        )
    )
    chart_data = chart_totals.assign(
        avg_runs=lambda x: x["total_runs"] / x["innings"].where(x["innings"].ne(0)),
        avg_wickets=lambda x: x["total_wickets"] / x["innings"].where(x["innings"].ne(0)),
        avg_run_rate=lambda x: (
            x["total_runs"] * 6.0
            / x["total_legal_balls"].where(x["total_legal_balls"].ne(0))
        ),
    )

    # Chart 1: Average innings runs by venue.
    fig, ax = plt.subplots(figsize=(11, 6))

    data = chart_data.sort_values("avg_runs")

    ax.barh(data["ground"], data["avg_runs"])
    ax.set_title("Average Innings Runs by Venue")
    ax.set_xlabel("Average runs per innings")
    ax.set_ylabel("Venue")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "venue_average_runs.png", dpi=150)
    plt.close(fig)

    # Chart 2: Average wickets by venue.
    fig, ax = plt.subplots(figsize=(11, 6))

    data = chart_data.sort_values("avg_wickets")

    ax.barh(data["ground"], data["avg_wickets"])
    ax.set_title("Average Wickets by Venue")
    ax.set_xlabel("Average wickets per innings")
    ax.set_ylabel("Venue")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "venue_average_wickets.png", dpi=150)
    plt.close(fig)

    # Chart 3: First innings versus second innings.
    innings_order = (
        innings_df.groupby("inns", as_index=False)
        .agg(
            innings_count=("p_match", "count"),
            avg_runs=("innings_runs", "mean"),
            avg_wickets=("innings_wickets", "mean"),
            total_runs=("innings_runs", "sum"),
            total_legal_balls=("legal_balls", "sum"),
        )
    )

    innings_order["avg_run_rate"] = (
        innings_order["total_runs"] * 6.0
        / innings_order["total_legal_balls"].where(innings_order["total_legal_balls"].ne(0))
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        innings_order["inns"].astype(str),
        innings_order["avg_runs"]
    )

    ax.set_title("Average Runs by Innings Order")
    ax.set_xlabel("Innings")
    ax.set_ylabel("Average runs")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "venue_innings_order.png", dpi=150)
    plt.close(fig)

    # Chart 4: Phase scoring by venue.
    phase_data = phase_df[
        phase_df["ground"].isin(top_venues)
    ]

    # Re-pool across seasons for each venue/phase before computing run rate.
    phase_totals = (
        phase_data.groupby(["ground", "match_phase"], as_index=False)
        .agg(
            total_runs=("total_runs", "sum"),
            legal_balls=("legal_balls", "sum"),
        )
    )
    phase_totals["pooled_phase_run_rate"] = (
        phase_totals["total_runs"] * 6.0
        / phase_totals["legal_balls"].where(phase_totals["legal_balls"].ne(0))
    )
    pivot = phase_totals.pivot(
        index="ground",
        columns="match_phase",
        values="pooled_phase_run_rate"
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    pivot.plot(kind="bar", ax=ax)

    ax.set_title("Venue Run Rates by Match Phase")
    ax.set_xlabel("Venue")
    ax.set_ylabel("Run rate")
    ax.legend(title="Match phase")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "venue_phase_run_rates.png", dpi=150)
    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH))

    try:

        print("Building innings-level venue profile...")
        build_innings_profile(con)

        print("Building venue-season profile...")
        build_venue_season_profile(con)

        print("Building venue-phase profile...")
        build_venue_phase_profile(con)

        validate_outputs(con)

        print("\nExporting analytical tables...")

        innings_df = save_table(
            con, "VENUE_INNINGS_PROFILE"
        )

        venue_df = save_table(
            con, "VENUE_SEASON_PROFILE"
        )

        phase_df = save_table(
            con, "VENUE_PHASE_PROFILE"
        )

        print("\nVENUE SUMMARY")
        print("-" * 65)

        print(
            venue_df.sort_values(
                ["season", "matches"],
                ascending=[True, False]
            ).to_string(index=False)
        )

        print("\nCreating visualisations...")

        create_venue_charts(
            venue_df,
            innings_df,
            phase_df
        )

        print("\nVenue count:", venue_df["ground"].nunique())
        print("Innings records:", len(innings_df))
        print("Venue-season records:", len(venue_df))
        print("Venue-phase records:", len(phase_df))

        print("\nPASS: Venue analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

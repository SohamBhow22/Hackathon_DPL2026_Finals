
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

EXPOSURE_THRESHOLDS = (30, 60, 90)
SEASONS = (2025, 2026)


def require_columns(con, table, required):
    available = {
        row[0]
        for row in con.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [table],
        ).fetchall()
    }

    missing = set(required) - available
    if missing:
        raise RuntimeError(
            f"{table} is missing required columns: {sorted(missing)}"
        )


def replace_table(con, table_name, dataframe):
    view_name = f"_{table_name.lower()}_input"

    con.register(view_name, dataframe)
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(
        f"CREATE TABLE {table_name} AS SELECT * FROM {view_name}"
    )
    con.unregister(view_name)


def load_source_tables(con):
    required = {
        "PLAYER_SEASON_BATTING_PROFILE": [
            "player_id", "player_name", "season", "matches_batted",
            "batting_runs", "balls_faced", "dismissals",
            "batting_average", "strike_rate",
            "boundary_frequency_pct", "dot_ball_pct",
        ],
        "PLAYER_SEASON_BOWLING_PROFILE": [
            "player_id", "player_name", "season", "matches_bowled",
            "legal_balls_bowled", "bowling_runs_conceded",
            "credited_wickets", "economy_rate",
            "dot_ball_pct",
        ],
        "PLAYER_SEASON_ROLE_CLASSIFICATION": [
            "player_id", "player_name", "season", "player_role",
            "batting_active", "bowling_active",
        ],
    }

    for table, columns in required.items():
        require_columns(con, table, columns)

    batting = con.execute("""
        SELECT *
        FROM PLAYER_SEASON_BATTING_PROFILE
        WHERE season IN (2025, 2026)
    """).fetchdf()

    bowling = con.execute("""
        SELECT *
        FROM PLAYER_SEASON_BOWLING_PROFILE
        WHERE season IN (2025, 2026)
    """).fetchdf()

    roles = con.execute("""
        SELECT
            player_id,
            player_name,
            season,
            player_role,
            batting_active,
            bowling_active
        FROM PLAYER_SEASON_ROLE_CLASSIFICATION
        WHERE season IN (2025, 2026)
    """).fetchdf()

    return batting, bowling, roles


def prepare_role_transitions(roles):
    role_wide = roles.pivot(
        index="player_id",
        columns="season",
        values="player_role",
    ).reset_index()

    role_wide = role_wide.dropna(subset=[2025, 2026]).copy()
    role_wide = role_wide.rename(
        columns={
            2025: "role_2025",
            2026: "role_2026",
        }
    )

    role_wide["role_changed"] = (
        role_wide["role_2025"] != role_wide["role_2026"]
    )

    role_wide["transition"] = (
        role_wide["role_2025"].astype(str)
        + " -> "
        + role_wide["role_2026"].astype(str)
    )

    return role_wide


def prepare_batting(batting, roles):
    metrics = [
        "strike_rate",
        "batting_average",
        "boundary_frequency_pct",
        "dot_ball_pct",
    ]

    exposure = batting.pivot(
        index="player_id",
        columns="season",
        values=["balls_faced", "matches_batted"] + metrics,
    )

    exposure.columns = [
        f"{metric}_{season}"
        for metric, season in exposure.columns
    ]

    exposure = exposure.reset_index()

    role_wide = roles.pivot(
        index="player_id",
        columns="season",
        values="player_role",
    ).reset_index()

    role_wide = role_wide.dropna(subset=[2025, 2026]).rename(
        columns={2025: "role_2025", 2026: "role_2026"}
    )

    result = exposure.merge(role_wide, on="player_id", how="inner")
    result["discipline"] = "Batting"
    result["exposure_2025"] = result["balls_faced_2025"]
    result["exposure_2026"] = result["balls_faced_2026"]
    result["matches_2025"] = result["matches_batted_2025"]
    result["matches_2026"] = result["matches_batted_2026"]

    return result, metrics


def prepare_bowling(bowling, roles):
    bowling = bowling.copy()

    bowling["wickets_per_100_balls"] = np.where(
        bowling["legal_balls_bowled"] > 0,
        bowling["credited_wickets"]
        / bowling["legal_balls_bowled"] * 100,
        np.nan,
    )

    metrics = [
        "economy_rate",
        "wickets_per_100_balls",
        "dot_ball_pct",
    ]

    exposure = bowling.pivot(
        index="player_id",
        columns="season",
        values=[
            "legal_balls_bowled",
            "matches_bowled",
        ] + metrics,
    )

    exposure.columns = [
        f"{metric}_{season}"
        for metric, season in exposure.columns
    ]

    exposure = exposure.reset_index()

    role_wide = roles.pivot(
        index="player_id",
        columns="season",
        values="player_role",
    ).reset_index()

    role_wide = role_wide.dropna(subset=[2025, 2026]).rename(
        columns={2025: "role_2025", 2026: "role_2026"}
    )

    result = exposure.merge(role_wide, on="player_id", how="inner")
    result["discipline"] = "Bowling"
    result["exposure_2025"] = result["legal_balls_bowled_2025"]
    result["exposure_2026"] = result["legal_balls_bowled_2026"]
    result["matches_2025"] = result["matches_bowled_2025"]
    result["matches_2026"] = result["matches_bowled_2026"]

    return result, metrics


def calculate_stability(data, metrics):
    detail_rows = []
    summary_rows = []

    for threshold in EXPOSURE_THRESHOLDS:
        eligible = data.loc[
            (data["exposure_2025"] >= threshold)
            & (data["exposure_2026"] >= threshold)
            & (data["matches_2025"] >= 2)
            & (data["matches_2026"] >= 2)
        ].copy()

        for metric in metrics:
            value_2025 = f"{metric}_2025"
            value_2026 = f"{metric}_2026"

            valid = eligible.dropna(
                subset=[value_2025, value_2026]
            ).copy()

            valid = valid.loc[
                np.isfinite(valid[value_2025])
                & np.isfinite(valid[value_2026])
            ].copy()

            valid["metric"] = metric
            valid["exposure_threshold"] = threshold
            valid["value_2025"] = valid[value_2025]
            valid["value_2026"] = valid[value_2026]
            valid["change_2026_vs_2025"] = (
                valid["value_2026"] - valid["value_2025"]
            )

            detail_rows.append(
                valid[
                    [
                        "player_id",
                        "discipline",
                        "role_2025",
                        "role_2026",
                        "metric",
                        "exposure_threshold",
                        "exposure_2025",
                        "exposure_2026",
                        "matches_2025",
                        "matches_2026",
                        "value_2025",
                        "value_2026",
                        "change_2026_vs_2025",
                    ]
                ]
            )

            for role_group, group in [
                ("All eligible", valid),
                *list(valid.groupby("role_2025")),
            ]:
                if len(group) == 0:
                    continue

                x = group["value_2025"]
                y = group["value_2026"]

                summary_rows.append({
                    "discipline": data["discipline"].iloc[0],
                    "metric": metric,
                    "baseline_role": role_group,
                    "exposure_threshold": threshold,
                    "players": len(group),
                    "mean_2025": x.mean(),
                    "mean_2026": y.mean(),
                    "mean_change": (y - x).mean(),
                    "median_change": (y - x).median(),
                    "mean_absolute_change": (y - x).abs().mean(),
                    "std_change": (y - x).std(ddof=1),
                    "pearson_correlation": x.corr(y, method="pearson"),
                    "spearman_correlation": x.corr(y, method="spearman"),
                })

    detail = (
        pd.concat(detail_rows, ignore_index=True)
        if detail_rows else pd.DataFrame()
    )
    summary = pd.DataFrame(summary_rows)

    return detail, summary


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        batting, bowling, roles = load_source_tables(con)

        role_transitions = prepare_role_transitions(roles)

        batting_data, batting_metrics = prepare_batting(
            batting, roles
        )
        bowling_data, bowling_metrics = prepare_bowling(
            bowling, roles
        )

        batting_detail, batting_summary = calculate_stability(
            batting_data, batting_metrics
        )
        bowling_detail, bowling_summary = calculate_stability(
            bowling_data, bowling_metrics
        )

        detail = pd.concat(
            [batting_detail, bowling_detail],
            ignore_index=True,
        )

        summary = pd.concat(
            [batting_summary, bowling_summary],
            ignore_index=True,
        )

        replace_table(con, "PLAYER_ROLE_STABILITY", detail)
        replace_table(con, "ROLE_STABILITY_SUMMARY", summary)
        replace_table(con, "PLAYER_ROLE_TRANSITIONS", role_transitions)

        print("=" * 75)
        print("PLAYER ROLE AND PERFORMANCE STABILITY")
        print("=" * 75)

        print(f"\nReturning players with role classifications: {len(role_transitions)}")
        print(
            "Unchanged roles:",
            int((~role_transitions["role_changed"]).sum()),
        )
        print(
            "Changed roles:",
            int(role_transitions["role_changed"].sum()),
        )

        print("\nROLE TRANSITIONS")
        print(
            role_transitions["transition"]
            .value_counts()
            .to_string()
        )

        print("\nPERFORMANCE STABILITY SUMMARY")
        if not summary.empty:
            print(
                summary.sort_values(
                    ["discipline", "metric", "exposure_threshold", "baseline_role"]
                ).to_string(index=False)
            )

        print("\nOUTPUT TABLES")
        for table in [
            "PLAYER_ROLE_STABILITY",
            "ROLE_STABILITY_SUMMARY",
            "PLAYER_ROLE_TRANSITIONS",
        ]:
            count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            print(f"{table}: {count:,} rows")

        print("\nPASS: Role stability analysis completed.")

    finally:
        con.close()


if __name__ == "__main__":
    main()

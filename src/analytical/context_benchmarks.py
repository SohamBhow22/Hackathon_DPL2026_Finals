
from pathlib import Path

import duckdb
import pandas as pd


DB_PATH = "data/dpl.duckdb"
OUTPUT_DIR = Path("data/processed/context_benchmarks")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 75)
    print("CONTEXT-SPECIFIC PERFORMANCE BENCHMARKS")
    print("=" * 75)

    con = duckdb.connect(DB_PATH, read_only=True)

    try:
        batter = con.execute("""
            SELECT
                season,
                context_type,
                context_value,
                COUNT(DISTINCT player_id) AS players,
                SUM(matches) AS player_match_involvements,
                SUM(innings) AS player_innings,
                SUM(balls_faced) AS total_balls,
                SUM(batting_runs) AS total_runs,
                SUM(striker_dismissals) AS striker_dismissals,

                100.0 * SUM(batting_runs)
                    / NULLIF(SUM(balls_faced), 0)
                    AS runs_per_100_balls,

                100.0 * SUM(striker_dismissals)
                    / NULLIF(SUM(balls_faced), 0)
                    AS striker_dismissals_per_100_balls

            FROM BATTER_CONTEXT_EXPOSURE

            GROUP BY
                season,
                context_type,
                context_value

            ORDER BY
                season,
                context_type,
                context_value
        """).fetchdf()

        bowler = con.execute("""
            SELECT
                season,
                context_type,
                context_value,
                COUNT(DISTINCT player_id) AS players,
                SUM(matches) AS player_match_involvements,
                SUM(innings) AS player_innings,
                SUM(legal_balls) AS total_legal_balls,
                SUM(runs_conceded) AS total_runs_conceded,
                SUM(credited_wickets) AS total_credited_wickets,

                6.0 * SUM(runs_conceded)
                    / NULLIF(SUM(legal_balls), 0)
                    AS economy_rate,

                100.0 * SUM(credited_wickets)
                    / NULLIF(SUM(legal_balls), 0)
                    AS wickets_per_100_balls

            FROM BOWLER_CONTEXT_EXPOSURE

            GROUP BY
                season,
                context_type,
                context_value

            ORDER BY
                season,
                context_type,
                context_value
        """).fetchdf()

    finally:
        con.close()

    # Basic validation
    if batter.empty or bowler.empty:
        raise ValueError("One or both benchmark datasets are empty.")

    if (batter["total_balls"] <= 0).any():
        raise ValueError("Invalid batting benchmark exposure.")

    if (bowler["total_legal_balls"] <= 0).any():
        raise ValueError("Invalid bowling benchmark exposure.")

    if batter["runs_per_100_balls"].isna().any():
        raise ValueError("Missing batting run-rate benchmark.")

    if bowler["economy_rate"].isna().any():
        raise ValueError("Missing bowling economy benchmark.")

    # Export detailed benchmarks
    batter.to_csv(
        OUTPUT_DIR / "batter_context_benchmarks.csv",
        index=False,
    )

    bowler.to_csv(
        OUTPUT_DIR / "bowler_context_benchmarks.csv",
        index=False,
    )

    print("\nBATTER CONTEXT BENCHMARKS")
    print(f"Benchmark records: {len(batter):,}")

    print(
        batter[
            [
                "season",
                "context_type",
                "context_value",
                "players",
                "total_balls",
                "runs_per_100_balls",
                "striker_dismissals_per_100_balls",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nBOWLER CONTEXT BENCHMARKS")
    print(f"Benchmark records: {len(bowler):,}")

    print(
        bowler[
            [
                "season",
                "context_type",
                "context_value",
                "players",
                "total_legal_balls",
                "economy_rate",
                "wickets_per_100_balls",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nEXPORTED FILES")
    print(OUTPUT_DIR / "batter_context_benchmarks.csv")
    print(OUTPUT_DIR / "bowler_context_benchmarks.csv")

    print("\nPASS: Context benchmark analysis completed.")


if __name__ == "__main__":
    main()

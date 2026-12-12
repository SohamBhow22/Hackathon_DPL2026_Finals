
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

EXPOSURE_THRESHOLDS = (30, 60, 90)


def print_section(title, dataframe):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    if dataframe.empty:
        print("No records.")
    else:
        print(dataframe.to_string(index=False))


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        # ---------------------------------------------------------
        # 1. Role population by season
        # ---------------------------------------------------------
        roles = con.execute("""
            SELECT
                season,
                player_role,
                COUNT(DISTINCT player_id) AS players,
                SUM(batting_active::INTEGER) AS batting_participants,
                SUM(bowling_active::INTEGER) AS bowling_participants,
                SUM(balls_faced) AS balls_faced,
                SUM(legal_balls_bowled) AS legal_balls
            FROM PLAYER_SEASON_ROLE_CLASSIFICATION
            GROUP BY season, player_role
            ORDER BY season, player_role
        """).fetchdf()

        print_section("ROLE POPULATION", roles)

        # ---------------------------------------------------------
        # 2. Batting-position population and exposure
        # ---------------------------------------------------------
        position = con.execute("""
            SELECT
                season,
                observed_striker_order_group AS position_group,
                COUNT(DISTINCT player_id) AS players,
                SUM(balls_faced) AS total_balls,
                QUANTILE_CONT(balls_faced, 0.25) AS p25_player_balls,
                MEDIAN(balls_faced) AS median_player_balls,
                QUANTILE_CONT(balls_faced, 0.75) AS p75_player_balls,
                SUM(batting_runs) AS total_runs,
                ROUND(
                    100.0 * SUM(batting_runs)
                    / NULLIF(SUM(balls_faced), 0),
                    2
                ) AS pooled_scoring_rate
            FROM PLAYER_SEASON_BATTING_POSITION
            GROUP BY season, observed_striker_order_group
            ORDER BY season, position_group
        """).fetchdf()

        print_section("BATTING POSITION POPULATION", position)

        position_exposure = con.execute("""
            SELECT
                season,
                observed_striker_order_group AS position_group,
                COUNT(DISTINCT player_id) AS total_players,
                COUNT(DISTINCT CASE WHEN balls_faced >= 30
                    THEN player_id END) AS players_30_balls,
                COUNT(DISTINCT CASE WHEN balls_faced >= 60
                    THEN player_id END) AS players_60_balls,
                COUNT(DISTINCT CASE WHEN balls_faced >= 90
                    THEN player_id END) AS players_90_balls,
                COUNT(DISTINCT CASE WHEN balls_faced >= 120
                    THEN player_id END) AS players_120_balls
            FROM PLAYER_SEASON_BATTING_POSITION
            GROUP BY season, observed_striker_order_group
            ORDER BY season, position_group
        """).fetchdf()

        print_section("BATTING POSITION EXPOSURE ELIGIBILITY", position_exposure)

        # ---------------------------------------------------------
        # 3. Batting phase population
        # ---------------------------------------------------------
        batting_phase = con.execute("""
            WITH player_phase AS (
                SELECT
                    season,
                    match_phase,
                    player_id,
                    SUM(balls_faced) AS balls,
                    SUM(batting_runs) AS runs,
                    SUM(dismissals_in_phase) AS dismissals,
                    100.0 * SUM(batting_runs)
                        / NULLIF(SUM(balls_faced), 0) AS scoring_rate
                FROM PLAYER_SEASON_PHASE_BATTING
                GROUP BY season, match_phase, player_id
            )
            SELECT
                season,
                match_phase,
                COUNT(*) AS players,
                SUM(balls) AS total_balls,
                QUANTILE_CONT(balls, 0.25) AS p25_player_balls,
                MEDIAN(balls) AS median_player_balls,
                QUANTILE_CONT(balls, 0.75) AS p75_player_balls,
                ROUND(AVG(scoring_rate), 2) AS mean_player_scoring_rate,
                ROUND(MEDIAN(scoring_rate), 2) AS median_player_scoring_rate,
                ROUND(QUANTILE_CONT(scoring_rate, 0.25), 2) AS p25_scoring_rate,
                ROUND(QUANTILE_CONT(scoring_rate, 0.75), 2) AS p75_scoring_rate
            FROM player_phase
            WHERE balls > 0
            GROUP BY season, match_phase
            ORDER BY season, match_phase
        """).fetchdf()

        print_section("BATTING PHASE PLAYER DISTRIBUTIONS", batting_phase)

        batting_phase_exposure = con.execute("""
            SELECT
                season,
                match_phase,
                COUNT(DISTINCT player_id) AS total_players,
                COUNT(DISTINCT CASE WHEN balls_faced >= 30
                    THEN player_id END) AS players_30_balls,
                COUNT(DISTINCT CASE WHEN balls_faced >= 60
                    THEN player_id END) AS players_60_balls,
                COUNT(DISTINCT CASE WHEN balls_faced >= 90
                    THEN player_id END) AS players_90_balls
            FROM PLAYER_SEASON_PHASE_BATTING
            GROUP BY season, match_phase
            ORDER BY season, match_phase
        """).fetchdf()

        print_section("BATTING PHASE EXPOSURE ELIGIBILITY", batting_phase_exposure)

        # ---------------------------------------------------------
        # 4. Bowling phase population
        # ---------------------------------------------------------
        bowling_phase = con.execute("""
            WITH player_phase AS (
                SELECT
                    season,
                    match_phase,
                    player_id,
                    SUM(legal_balls) AS balls,
                    SUM(runs_conceded) AS runs,
                    SUM(credited_wickets) AS wickets,
                    6.0 * SUM(runs_conceded)
                        / NULLIF(SUM(legal_balls), 0) AS economy,
                    100.0 * SUM(credited_wickets)
                        / NULLIF(SUM(legal_balls), 0) AS wickets_per_100
                FROM PLAYER_SEASON_PHASE_BOWLING
                GROUP BY season, match_phase, player_id
            )
            SELECT
                season,
                match_phase,
                COUNT(*) AS players,
                SUM(balls) AS total_legal_balls,
                QUANTILE_CONT(balls, 0.25) AS p25_player_balls,
                MEDIAN(balls) AS median_player_balls,
                QUANTILE_CONT(balls, 0.75) AS p75_player_balls,
                ROUND(AVG(economy), 2) AS mean_player_economy,
                ROUND(MEDIAN(economy), 2) AS median_player_economy,
                ROUND(QUANTILE_CONT(economy, 0.25), 2) AS p25_economy,
                ROUND(QUANTILE_CONT(economy, 0.75), 2) AS p75_economy,
                ROUND(AVG(wickets_per_100), 2) AS mean_player_wickets_per_100,
                ROUND(MEDIAN(wickets_per_100), 2) AS median_player_wickets_per_100
            FROM player_phase
            WHERE balls > 0
            GROUP BY season, match_phase
            ORDER BY season, match_phase
        """).fetchdf()

        print_section("BOWLING PHASE PLAYER DISTRIBUTIONS", bowling_phase)

        bowling_phase_exposure = con.execute("""
            SELECT
                season,
                match_phase,
                COUNT(DISTINCT player_id) AS total_players,
                COUNT(DISTINCT CASE WHEN legal_balls >= 30
                    THEN player_id END) AS players_30_balls,
                COUNT(DISTINCT CASE WHEN legal_balls >= 60
                    THEN player_id END) AS players_60_balls,
                COUNT(DISTINCT CASE WHEN legal_balls >= 90
                    THEN player_id END) AS players_90_balls
            FROM PLAYER_SEASON_PHASE_BOWLING
            GROUP BY season, match_phase
            ORDER BY season, match_phase
        """).fetchdf()

        print_section("BOWLING PHASE EXPOSURE ELIGIBILITY", bowling_phase_exposure)

        # ---------------------------------------------------------
        # 5. Existing contextual benchmark coverage
        # ---------------------------------------------------------
        batter_context = con.execute("""
            SELECT
                season,
                context_type,
                context_value,
                COUNT(*) AS player_context_records,
                COUNT(DISTINCT player_id) AS players,
                MIN(benchmark_player_count) AS min_benchmark_players,
                MEDIAN(benchmark_player_count) AS median_benchmark_players,
                MAX(benchmark_player_count) AS max_benchmark_players,
                COUNT(DISTINCT benchmark_method) AS benchmark_methods,
                COUNT(DISTINCT benchmark_status) AS benchmark_statuses
            FROM BATTER_CONTEXT_EXPECTATIONS
            GROUP BY season, context_type, context_value
            ORDER BY season, context_type, context_value
        """).fetchdf()

        print_section("BATTER CONTEXT BENCHMARK COVERAGE", batter_context)

        bowler_context = con.execute("""
            SELECT
                season,
                context_type,
                context_value,
                COUNT(*) AS player_context_records,
                COUNT(DISTINCT player_id) AS players,
                MIN(benchmark_player_count) AS min_benchmark_players,
                MEDIAN(benchmark_player_count) AS median_benchmark_players,
                MAX(benchmark_player_count) AS max_benchmark_players,
                COUNT(DISTINCT benchmark_method) AS benchmark_methods,
                COUNT(DISTINCT benchmark_status) AS benchmark_statuses
            FROM BOWLER_CONTEXT_EXPECTATIONS
            GROUP BY season, context_type, context_value
            ORDER BY season, context_type, context_value
        """).fetchdf()

        print_section("BOWLER CONTEXT BENCHMARK COVERAGE", bowler_context)

        # ---------------------------------------------------------
        # 6. Context benchmark status distribution
        # ---------------------------------------------------------
        batter_status = con.execute("""
            SELECT
                season,
                context_type,
                benchmark_method,
                benchmark_status,
                COUNT(*) AS records,
                MEDIAN(benchmark_player_count) AS median_population
            FROM BATTER_CONTEXT_EXPECTATIONS
            GROUP BY season, context_type, benchmark_method, benchmark_status
            ORDER BY season, context_type, benchmark_method, benchmark_status
        """).fetchdf()

        print_section("BATTER BENCHMARK STATUS", batter_status)

        bowler_status = con.execute("""
            SELECT
                season,
                context_type,
                benchmark_method,
                benchmark_status,
                COUNT(*) AS records,
                MEDIAN(benchmark_player_count) AS median_population
            FROM BOWLER_CONTEXT_EXPECTATIONS
            GROUP BY season, context_type, benchmark_method, benchmark_status
            ORDER BY season, context_type, benchmark_method, benchmark_status
        """).fetchdf()

        print_section("BOWLER BENCHMARK STATUS", bowler_status)

        # ---------------------------------------------------------
        # 7. Candidate replacement pool exposure counts
        # ---------------------------------------------------------
        candidate_exposure = con.execute("""
            WITH candidates AS (
                SELECT
                    r.season,
                    r.player_id,
                    r.player_role,
                    r.balls_faced,
                    r.legal_balls_bowled
                FROM PLAYER_SEASON_ROLE_CLASSIFICATION r
                WHERE r.season IN (2025, 2026)
            )
            SELECT
                season,
                player_role,
                COUNT(*) AS players,
                COUNT(*) FILTER (WHERE balls_faced >= 30)
                    AS batters_30_balls,
                COUNT(*) FILTER (WHERE balls_faced >= 60)
                    AS batters_60_balls,
                COUNT(*) FILTER (WHERE balls_faced >= 90)
                    AS batters_90_balls,
                COUNT(*) FILTER (WHERE legal_balls_bowled >= 30)
                    AS bowlers_30_balls,
                COUNT(*) FILTER (WHERE legal_balls_bowled >= 60)
                    AS bowlers_60_balls,
                COUNT(*) FILTER (WHERE legal_balls_bowled >= 90)
                    AS bowlers_90_balls
            FROM candidates
            GROUP BY season, player_role
            ORDER BY season, player_role
        """).fetchdf()

        print_section("ROLE-BASED CANDIDATE EXPOSURE", candidate_exposure)

        print("\n" + "=" * 110)
        print("PASS: Replacement population diagnostics completed.")
        print("No replacement benchmark has been calculated or overwritten.")
        print("=" * 110)

    finally:
        con.close()


if __name__ == "__main__":
    main()

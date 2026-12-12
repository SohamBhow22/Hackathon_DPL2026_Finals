from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

DB = Path("data/dpl.duckdb")
UNCERTAINTY = Path("data/processed/match_level_uncertainty")
OUT = Path("data/processed/frozen_reference_shrinkage")
REFERENCE_SEASON = 2025
EVALUATION_SEASON = 2026

def require(df, columns, label):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")

def read_table(con, name):
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
    ).fetchone()[0]
    if not exists:
        raise ValueError(f"Required table not found: {name}")
    return con.execute(f'SELECT * FROM "{name}"').fetchdf()

def frozen_tau(original_2025, column):
    rows = []
    for context, group in original_2025.groupby("context_value", dropna=False):
        values = pd.to_numeric(group[column], errors="coerce").dropna().unique()
        if len(values) > 1 and not np.allclose(values, values[0]):
            raise ValueError(f"Inconsistent 2025 {column} for {context}: {values}")
        rows.append({
            "context_value": context,
            "frozen_tau_squared": float(values[0]) if len(values) else np.nan,
        })
    return pd.DataFrame(rows)

def player_and_population(match, season, discipline):
    d = match.loc[match.season == season].copy()
    keys = ["season", "player_id", "player_name", "player_team", "context_value"]
    if discipline == "batting":
        player = d.groupby(keys, as_index=False, dropna=False).agg(
            player_runs=("batting_runs", "sum"),
            player_balls=("balls_faced", "sum"),
            matches=("match_id", "nunique"),
        )
        pop = player.groupby(["season", "context_value"], as_index=False).agg(
            population_players=("player_id", "nunique"),
            population_runs=("player_runs", "sum"),
            population_balls=("player_balls", "sum"),
        )
    else:
        player = d.groupby(keys, as_index=False, dropna=False).agg(
            player_balls=("legal_balls", "sum"),
            player_runs=("runs_conceded", "sum"),
            player_wickets=("credited_wickets", "sum"),
            matches=("match_id", "nunique"),
        )
        pop = player.groupby(["season", "context_value"], as_index=False).agg(
            population_players=("player_id", "nunique"),
            population_balls=("player_balls", "sum"),
            population_runs=("player_runs", "sum"),
            population_wickets=("player_wickets", "sum"),
        )
    return player, pop

def check_match_keys(df, label):
    keys = ["season", "match_id", "player_id", "context_value"]
    require(df, keys, label)
    if df.duplicated(keys).any():
        raise ValueError(f"Duplicate match-level keys in {label}")

def ci_se(lower, upper):
    return (upper - lower) / 3.92

def build_batter_2026(match, uncertainty, reference_pop, tau):
    keys = ["season", "player_id", "player_name", "player_team", "context_value"]
    required = keys + [
        "matches", "balls_faced", "batting_runs", "scoring_rate_per_100_balls",
        "ci_95_lower", "ci_95_upper", "uncertainty_status",
    ]
    require(uncertainty, required, "batter_phase_uncertainty.csv")
    player, _ = player_and_population(match, 2026, "batting")
    u = uncertainty.loc[uncertainty.season == 2026].copy()
    x = u.merge(player, on=keys, how="inner", suffixes=("", "_match"), validate="one_to_one")
    ref = reference_pop.loc[reference_pop.season == 2025].drop(columns="season")
    x = x.merge(ref, on="context_value", how="left", validate="many_to_one")
    x = x.merge(tau, on="context_value", how="left", validate="many_to_one")
    x["benchmark_players"] = x["population_players"]
    x["benchmark_runs"] = x["population_runs"]
    x["benchmark_balls"] = x["population_balls"]
    x["benchmark_rate_per_100"] = 100 * x.benchmark_runs / x.benchmark_balls.replace(0, np.nan)
    x["observed_advantage"] = x.scoring_rate_per_100_balls - x.benchmark_rate_per_100
    x["standard_error"] = ci_se(x.ci_95_lower, x.ci_95_upper)
    x["scoring_tau_squared"] = x.frozen_tau_squared
    valid = (
        x.observed_advantage.notna() & x.standard_error.notna()
        & np.isfinite(x.observed_advantage) & np.isfinite(x.standard_error)
        & x.scoring_tau_squared.notna() & np.isfinite(x.scoring_tau_squared)
    )
    x["scoring_shrinkage_weight"] = np.nan
    x["scoring_adjusted_advantage"] = np.nan
    t = x.loc[valid, "scoring_tau_squared"]
    se2 = x.loc[valid, "standard_error"] ** 2
    x.loc[valid, "scoring_shrinkage_weight"] = np.where(t == 0, 0.0, t / (t + se2))
    x.loc[valid, "scoring_adjusted_advantage"] = (
        x.loc[valid, "observed_advantage"] * x.loc[valid, "scoring_shrinkage_weight"]
    )
    x["context_type"] = "Match phase"
    add_frozen_metadata(x)
    return x

def build_bowler_2026(match, uncertainty, reference_pop, tau_econ, tau_wicket):
    keys = ["season", "player_id", "player_name", "player_team", "context_value"]
    required = keys + [
        "matches", "legal_balls", "runs_conceded", "credited_wickets",
        "economy_rate", "economy_ci_95_lower", "economy_ci_95_upper",
        "wickets_per_100_balls", "wicket_rate_ci_95_lower",
        "wicket_rate_ci_95_upper", "uncertainty_status",
    ]
    require(uncertainty, required, "bowler_phase_uncertainty.csv")
    player, _ = player_and_population(match, 2026, "bowling")
    u = uncertainty.loc[uncertainty.season == 2026].copy()
    x = u.merge(player, on=keys, how="inner", suffixes=("", "_match"), validate="one_to_one")
    ref = reference_pop.loc[reference_pop.season == 2025].drop(columns="season")
    x = x.merge(ref, on="context_value", how="left", validate="many_to_one")
    x = x.merge(tau_econ.rename(columns={"frozen_tau_squared": "frozen_economy_tau_squared"}),
                on="context_value", how="left", validate="many_to_one")
    x = x.merge(tau_wicket.rename(columns={"frozen_tau_squared": "frozen_wicket_tau_squared"}),
                on="context_value", how="left", validate="many_to_one")
    x["benchmark_players"] = x.population_players
    x["benchmark_balls"] = x.population_balls
    x["benchmark_runs"] = x.population_runs
    x["benchmark_wickets"] = x.population_wickets
    x["benchmark_economy"] = 6 * x.benchmark_runs / x.benchmark_balls.replace(0, np.nan)
    x["benchmark_wickets_per_100"] = 100 * x.benchmark_wickets / x.benchmark_balls.replace(0, np.nan)
    x["economy_advantage"] = x.benchmark_economy - x.economy_rate
    x["wicket_advantage"] = x.wickets_per_100_balls - x.benchmark_wickets_per_100
    x["economy_standard_error"] = ci_se(x.economy_ci_95_lower, x.economy_ci_95_upper)
    x["wicket_standard_error"] = ci_se(x.wicket_rate_ci_95_lower, x.wicket_rate_ci_95_upper)
    x["economy_tau_squared"] = x.frozen_economy_tau_squared
    x["wicket_tau_squared"] = x.frozen_wicket_tau_squared
    for prefix, advantage, se, tau in [
        ("economy", "economy_advantage", "economy_standard_error", "economy_tau_squared"),
        ("wicket", "wicket_advantage", "wicket_standard_error", "wicket_tau_squared"),
    ]:
        weight = f"{prefix}_shrinkage_weight"
        adjusted = f"{prefix}_adjusted_advantage"
        valid = (
            x[advantage].notna() & x[se].notna() & np.isfinite(x[advantage])
            & np.isfinite(x[se]) & x[tau].notna() & np.isfinite(x[tau])
        )
        x[weight] = np.nan
        x[adjusted] = np.nan
        t, se2 = x.loc[valid, tau], x.loc[valid, se] ** 2
        x.loc[valid, weight] = np.where(t == 0, 0.0, t / (t + se2))
        x.loc[valid, adjusted] = x.loc[valid, advantage] * x.loc[valid, weight]
    add_frozen_metadata(x)
    return x

def add_frozen_metadata(df):
    df["reference_season"] = 2025
    df["reference_method"] = "Frozen full-season 2025 context population"
    df["shrinkage_prior_season"] = 2025
    df["benchmark_rate_is_frozen"] = True
    df["shrinkage_prior_is_frozen"] = True
    df["uncertainty_source"] = "2026 match-level bootstrap CI"

def write_table(con, name, df):
    con.register("df_to_write", df)
    try:
        con.execute(f'DROP TABLE IF EXISTS "{name}"')
        con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM df_to_write')
    finally:
        con.unregister("df_to_write")

def diagnostics(df, discipline, metric, adjusted, weight, exposure):
    rows = []
    for season, g in df.groupby("season"):
        valid = g[adjusted].notna() & g[weight].notna()
        total_exposure = g[exposure].sum()
        covered_exposure = g.loc[valid, exposure].sum()
        rows.append({
            "discipline": discipline, "metric": metric, "season": int(season),
            "total_player_contexts": len(g),
            "adjusted_estimates_available": int(valid.sum()),
            "adjusted_estimates_missing": int((~valid).sum()),
            "player_context_coverage_pct": 100 * valid.mean() if len(g) else np.nan,
            "total_exposure": total_exposure,
            "exposure_with_adjusted_estimate": covered_exposure,
            "exposure_coverage_pct": 100 * covered_exposure / total_exposure if total_exposure else np.nan,
            "median_shrinkage_weight": g.loc[valid, weight].median() if valid.any() else np.nan,
        })
    return rows

def comparison(original, frozen, metric, adjusted, weight):
    keys = ["season", "player_id", "player_team", "context_value"]
    a = original.loc[original.season == 2026, keys + [adjusted, weight]].copy()
    b = frozen.loc[frozen.season == 2026, keys + [adjusted, weight]].copy()
    a = a.rename(columns={adjusted: "season_specific_adjusted_advantage",
                          weight: "season_specific_shrinkage_weight"})
    b = b.rename(columns={adjusted: "frozen_adjusted_advantage",
                          weight: "frozen_shrinkage_weight"})
    out = a.merge(b, on=keys, how="outer", validate="one_to_one")
    out["metric"] = metric
    out["adjusted_advantage_difference"] = (
        out.frozen_adjusted_advantage - out.season_specific_adjusted_advantage
    )
    out["shrinkage_weight_difference"] = (
        out.frozen_shrinkage_weight - out.season_specific_shrinkage_weight
    )
    return out

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [DB, UNCERTAINTY / "batter_phase_uncertainty.csv",
             UNCERTAINTY / "bowler_phase_uncertainty.csv"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    bu = pd.read_csv(UNCERTAINTY / "batter_phase_uncertainty.csv")
    wu = pd.read_csv(UNCERTAINTY / "bowler_phase_uncertainty.csv")
    con = duckdb.connect(str(DB))
    try:
        bm = read_table(con, "BATTER_MATCH_PHASE_PERFORMANCE")
        wm = read_table(con, "BOWLER_MATCH_PHASE_PERFORMANCE")
        bo = read_table(con, "BATTER_PHASE_SHRINKAGE")
        wo = read_table(con, "BOWLER_PHASE_SHRINKAGE")

        check_match_keys(bm, "BATTER_MATCH_PHASE_PERFORMANCE")
        check_match_keys(wm, "BOWLER_MATCH_PHASE_PERFORMANCE")

        bo25 = bo.loc[bo.season == 2025].copy()
        wo25 = wo.loc[wo.season == 2025].copy()
        btau = frozen_tau(bo25, "scoring_tau_squared")
        wetau = frozen_tau(wo25, "economy_tau_squared")
        wwtau = frozen_tau(wo25, "wicket_tau_squared")

        _, bref = player_and_population(bm, 2025, "batting")
        _, wref = player_and_population(wm, 2025, "bowling")

        b26 = build_batter_2026(bm, bu, bref, btau)
        w26 = build_bowler_2026(wm, wu, wref, wetau, wwtau)

        # Output tables contain original 2025 descriptive rows plus new frozen 2026 rows.
        b25 = bo25.copy()
        b25["reference_season"] = 2025
        b25["reference_method"] = "Original 2025 leave-one-player-out benchmark"
        b25["shrinkage_prior_season"] = 2025
        b25["benchmark_rate_is_frozen"] = False
        b25["shrinkage_prior_is_frozen"] = False
        b25["uncertainty_source"] = "Original season-specific bootstrap CI"
        b25["valuation_method"] = "Original 2025 descriptive"
        b26["valuation_method"] = "Frozen 2025 reference evaluation"
        batter_out = pd.concat([b25, b26], ignore_index=True, sort=False)

        w25 = wo25.copy()
        w25["reference_season"] = 2025
        w25["reference_method"] = "Original 2025 leave-one-player-out benchmark"
        w25["shrinkage_prior_season"] = 2025
        w25["benchmark_rate_is_frozen"] = False
        w25["shrinkage_prior_is_frozen"] = False
        w25["uncertainty_source"] = "Original season-specific bootstrap CI"
        w25["valuation_method"] = "Original 2025 descriptive"
        w26["valuation_method"] = "Frozen 2025 reference evaluation"
        bowler_out = pd.concat([w25, w26], ignore_index=True, sort=False)

        diag = []
        diag += diagnostics(batter_out, "Batting", "scoring_rate",
                            "scoring_adjusted_advantage", "scoring_shrinkage_weight", "balls_faced")
        diag += diagnostics(bowler_out, "Bowling", "economy_rate",
                            "economy_adjusted_advantage", "economy_shrinkage_weight", "legal_balls")
        diag += diagnostics(bowler_out, "Bowling", "wickets_per_100_balls",
                            "wicket_adjusted_advantage", "wicket_shrinkage_weight", "legal_balls")
        diag = pd.DataFrame(diag)

        comp = pd.concat([
            comparison(wo, w26, "bowling_economy",
                       "economy_adjusted_advantage", "economy_shrinkage_weight"),
            comparison(wo, w26, "bowling_wickets",
                       "wicket_adjusted_advantage", "wicket_shrinkage_weight"),
            comparison(bo, b26, "batting_scoring_rate",
                       "scoring_adjusted_advantage", "scoring_shrinkage_weight"),
        ], ignore_index=True, sort=False)

        # Temporal-leakage and missing-SE guards.
        for frame in (b26, w26):
            if not (frame.reference_season == 2025).all():
                raise ValueError("Incorrect reference season in 2026 output.")
            if not frame.benchmark_rate_is_frozen.all() or not frame.shrinkage_prior_is_frozen.all():
                raise ValueError("Frozen-reference metadata validation failed.")
        if b26.loc[b26.standard_error.isna(), "scoring_adjusted_advantage"].notna().any():
            raise ValueError("Batter estimate created despite missing SE.")
        for se, adjusted in [
            ("economy_standard_error", "economy_adjusted_advantage"),
            ("wicket_standard_error", "wicket_adjusted_advantage"),
        ]:
            if w26.loc[w26[se].isna(), adjusted].notna().any():
                raise ValueError(f"Bowler estimate created despite missing {se}.")

        write_table(con, "BATTER_PHASE_SHRINKAGE_FROZEN", batter_out)
        write_table(con, "BOWLER_PHASE_SHRINKAGE_FROZEN", bowler_out)
        write_table(con, "FROZEN_SHRINKAGE_DIAGNOSTICS", diag)
        write_table(con, "FROZEN_SHRINKAGE_COMPARISON", comp)

        print("PASS: Frozen-reference shrinkage completed.")
        print("Original shrinkage tables were not modified.")
        print("PVAR was not calculated.")
        print("\nDiagnostics:")
        print(diag.to_string(index=False))
        print("\nCreated DuckDB tables:")
        print("  BATTER_PHASE_SHRINKAGE_FROZEN")
        print("  BOWLER_PHASE_SHRINKAGE_FROZEN")
        print("  FROZEN_SHRINKAGE_DIAGNOSTICS")
        print("  FROZEN_SHRINKAGE_COMPARISON")
    finally:
        con.close()

if __name__ == "__main__":
    main()

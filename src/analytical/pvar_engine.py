"""
DPL IPL Player Value Above Replacement (PVAR) engine.

Run from project root:
    python src/analytical/pvar_engine.py

DuckDB is the source of truth. CSVs are exports only.

Creates:
  PVAR_PLAYER_CONTEXT
  PVAR_PLAYER_SEASON
  PVAR_DIAGNOSTICS

Method:
  Batting adjusted rate = 2025 average phase SR + frozen shrinkage advantage.
  Batting PVAR runs = balls / 100 * (adjusted SR - replacement SR).

  Bowling adjusted economy = 2025 average phase economy - adjusted economy advantage.
  Bowling runs saved = legal balls / 6 * (replacement economy - adjusted economy).

  Bowling adjusted wicket rate = 2025 average phase wicket rate + adjusted wicket
  advantage.
  Additional wickets = legal balls / 100 * (adjusted wicket rate - replacement rate).

Runs saved and additional wickets remain separate. No arbitrary wicket-to-runs
conversion or combined cross-discipline score is calculated.

The source bootstrap intervals are carried through as source fields; this script
does not claim to calculate a complete PVAR confidence interval. Replacement
benchmark uncertainty is not included.
"""
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"
EXPORT_DIR = ROOT / "data" / "processed" / "pvar"

BATTER = "BATTER_PHASE_SHRINKAGE_FROZEN"
BOWLER = "BOWLER_PHASE_SHRINKAGE_FROZEN"
BENCHMARKS = "REPLACEMENT_BENCHMARK_SENSITIVITY"

REFERENCE_SEASON = 2025
MIN_EXPOSURE = 30
REPLACEMENT_PERCENTILE = 25.0
ECONOMY_ACTUAL_PERCENTILE = 75.0
PHASE_TYPE = "Match phase"


def die(message):
    raise RuntimeError(message)


def columns(con, table):
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE lower(table_name)=lower(?)",
        [table],
    ).fetchone()[0]
    if not exists:
        die(f"Required DuckDB table not found: {table}")
    return {r[0].lower() for r in con.execute(f'DESCRIBE "{table}"').fetchall()}


def require(table, actual, required):
    missing = sorted(set(required) - actual)
    if missing:
        die(f"{table} missing columns {missing}. Available: {sorted(actual)}")


def optional_select(actual, col, alias, cast="DOUBLE"):
    return f'"{col}" AS "{alias}"' if col in actual else f"NULL::{cast} AS \"{alias}\""


def get_benchmarks(con):
    cols = columns(con, BENCHMARKS)
    require(BENCHMARKS, cols, [
        "season", "discipline", "metric", "context_type", "context_value",
        "benchmark_value", "replacement_percentile", "actual_rate_percentile",
        "minimum_exposure", "unique_players",
    ])
    df = con.execute(f"""
        SELECT season, discipline, metric, context_type, context_value,
               benchmark_value, replacement_percentile, actual_rate_percentile,
               minimum_exposure, unique_players
        FROM "{BENCHMARKS}"
        WHERE season = ?
          AND minimum_exposure = ?
          AND replacement_percentile = ?
          AND context_type = ?
    """, [REFERENCE_SEASON, MIN_EXPOSURE, REPLACEMENT_PERCENTILE, PHASE_TYPE]).df()

    expected = {
        ("Batting", "scoring_rate", "Powerplay"),
        ("Batting", "scoring_rate", "Middle"),
        ("Batting", "scoring_rate", "Death"),
        ("Bowling", "economy_rate", "Powerplay"),
        ("Bowling", "economy_rate", "Middle"),
        ("Bowling", "economy_rate", "Death"),
        ("Bowling", "wickets_per_100_balls", "Powerplay"),
        ("Bowling", "wickets_per_100_balls", "Middle"),
        ("Bowling", "wickets_per_100_balls", "Death"),
    }
    actual = set(zip(df.discipline, df.metric, df.context_value))
    missing = expected - actual
    if missing:
        die(f"Missing replacement benchmarks: {sorted(missing)}")
    economy = df[df.metric == "economy_rate"]
    other = df[df.metric != "economy_rate"]
    if not (economy.actual_rate_percentile == ECONOMY_ACTUAL_PERCENTILE).all():
        die("Economy benchmark must use actual_rate_percentile=75.")
    if not (other.actual_rate_percentile == REPLACEMENT_PERCENTILE).all():
        die("Batting/wicket benchmarks must use actual_rate_percentile=25.")
    if df.duplicated(["discipline", "metric", "context_type", "context_value"]).any():
        die("Duplicate replacement benchmark rows.")
    return df


def get_batting(con, bm):
    c = columns(con, BATTER)
    require(BATTER, c, [
        "season", "player_id", "player_name", "context_type", "context_value",
        "balls_faced", "scoring_adjusted_advantage", "benchmark_rate_per_100",
        "scoring_shrinkage_weight",
    ])
    fields = [
        "season", "player_id", "player_name", "context_type", "context_value",
        "balls_faced", "scoring_adjusted_advantage", "benchmark_rate_per_100",
        "scoring_shrinkage_weight",
    ]
    select = [f'"{x}"' for x in fields]
    select += [
        optional_select(c, "player_team", "player_team", "VARCHAR"),
        optional_select(c, "matches", "matches", "BIGINT"),
        optional_select(c, "uncertainty_status", "uncertainty_status", "VARCHAR"),
        optional_select(c, "standard_error", "source_standard_error"),
        optional_select(c, "ci_95_lower", "source_ci_95_lower"),
        optional_select(c, "ci_95_upper", "source_ci_95_upper"),
    ]
    src = con.execute(f'SELECT {", ".join(select)} FROM "{BATTER}"').df()
    rep = bm[(bm.discipline == "Batting") & (bm.metric == "scoring_rate")][
        ["context_value", "benchmark_value", "unique_players"]
    ].rename(columns={
        "benchmark_value": "replacement_rate",
        "unique_players": "replacement_population",
    })
    d = src.merge(rep, on="context_value", how="left", validate="many_to_one")
    d["discipline"] = "Batting"
    d["metric"] = "batting_runs_above_replacement"
    d["exposure_balls"] = d["balls_faced"]
    d["average_context_rate"] = d["benchmark_rate_per_100"]
    d["adjusted_advantage"] = d["scoring_adjusted_advantage"]
    d["adjusted_player_rate"] = d["average_context_rate"] + d["adjusted_advantage"]
    d["rate_advantage_vs_replacement"] = d["adjusted_player_rate"] - d["replacement_rate"]
    d["pvar_value"] = d["exposure_balls"] / 100.0 * d["rate_advantage_vs_replacement"]
    d["pvar_unit"] = "runs"
    d["shrinkage_weight"] = d["scoring_shrinkage_weight"]
    return d


def get_bowling(con, bm):
    c = columns(con, BOWLER)
    require(BOWLER, c, [
        "season", "player_id", "player_name", "context_value",
        "legal_balls", "economy_adjusted_advantage", "wicket_adjusted_advantage",
        "benchmark_economy", "benchmark_wickets_per_100",
        "economy_shrinkage_weight", "wicket_shrinkage_weight",
    ])
    fields = [
        "season", "player_id", "player_name", "context_value",
        "legal_balls", "economy_adjusted_advantage", "wicket_adjusted_advantage",
        "benchmark_economy", "benchmark_wickets_per_100",
        "economy_shrinkage_weight", "wicket_shrinkage_weight",
    ]
    select = [f'"{x}"' for x in fields]
    select += [
        optional_select(c, "player_team", "player_team", "VARCHAR"),
        optional_select(c, "matches", "matches", "BIGINT"),
        optional_select(c, "uncertainty_status", "uncertainty_status", "VARCHAR"),
        optional_select(c, "economy_standard_error", "economy_source_standard_error"),
        optional_select(c, "wicket_standard_error", "wicket_source_standard_error"),
        optional_select(c, "economy_ci_95_lower", "economy_source_ci_95_lower"),
        optional_select(c, "economy_ci_95_upper", "economy_source_ci_95_upper"),
        optional_select(c, "wicket_rate_ci_95_lower", "wicket_source_ci_95_lower"),
        optional_select(c, "wicket_rate_ci_95_upper", "wicket_source_ci_95_upper"),
    ]
    src = con.execute(f'SELECT {", ".join(select)} FROM "{BOWLER}"').df()
    # The bowler source is phase-level; context type is implicit in the table.
    src["context_type"] = PHASE_TYPE

    econ = bm[(bm.discipline == "Bowling") & (bm.metric == "economy_rate")][
        ["context_value", "benchmark_value", "unique_players"]
    ].rename(columns={
        "benchmark_value": "replacement_economy",
        "unique_players": "economy_replacement_population",
    })
    wkts = bm[(bm.discipline == "Bowling") & (bm.metric == "wickets_per_100_balls")][
        ["context_value", "benchmark_value", "unique_players"]
    ].rename(columns={
        "benchmark_value": "replacement_wickets_per_100",
        "unique_players": "wicket_replacement_population",
    })
    d = src.merge(econ, on="context_value", how="left", validate="many_to_one")
    d = d.merge(wkts, on="context_value", how="left", validate="many_to_one")
    d["discipline"] = "Bowling"
    d["exposure_balls"] = d["legal_balls"]

    # Positive economy advantage means fewer runs conceded than the average.
    d["adjusted_player_economy"] = d["benchmark_economy"] - d["economy_adjusted_advantage"]
    d["economy_advantage_vs_replacement"] = (
        d["replacement_economy"] - d["adjusted_player_economy"]
    )
    d["pvar_runs_saved"] = d["exposure_balls"] / 6.0 * d["economy_advantage_vs_replacement"]

    # Positive wicket advantage means more wickets per 100 balls than average.
    d["adjusted_player_wickets_per_100"] = (
        d["benchmark_wickets_per_100"] + d["wicket_adjusted_advantage"]
    )
    d["wicket_advantage_vs_replacement"] = (
        d["adjusted_player_wickets_per_100"] - d["replacement_wickets_per_100"]
    )
    d["pvar_additional_wickets"] = (
        d["exposure_balls"] / 100.0 * d["wicket_advantage_vs_replacement"]
    )
    return d


def build_context_output(bat, bowl):
    common = [
        "season", "player_id", "player_name", "player_team", "discipline",
        "context_type", "context_value", "matches", "exposure_balls",
        "average_context_rate", "replacement_rate", "adjusted_advantage",
        "adjusted_player_rate", "rate_advantage_vs_replacement",
        "pvar_value", "pvar_unit", "shrinkage_weight", "uncertainty_status",
        "replacement_population", "source_standard_error",
        "source_ci_95_lower", "source_ci_95_upper", "metric",
    ]
    b = bat.copy()
    b["adjusted_player_rate"] = b["adjusted_player_rate"]
    b["source_standard_error"] = b["source_standard_error"]
    b["source_ci_95_lower"] = b["source_ci_95_lower"]
    b["source_ci_95_upper"] = b["source_ci_95_upper"]
    b = b[common]

    e = pd.DataFrame({
        "season": bowl.season, "player_id": bowl.player_id,
        "player_name": bowl.player_name, "player_team": bowl.player_team,
        "discipline": "Bowling", "context_type": bowl.context_type,
        "context_value": bowl.context_value, "matches": bowl.matches,
        "exposure_balls": bowl.exposure_balls,
        "average_context_rate": bowl.benchmark_economy,
        "replacement_rate": bowl.replacement_economy,
        "adjusted_advantage": bowl.economy_adjusted_advantage,
        "adjusted_player_rate": bowl.adjusted_player_economy,
        "rate_advantage_vs_replacement": bowl.economy_advantage_vs_replacement,
        "pvar_value": bowl.pvar_runs_saved, "pvar_unit": "runs saved",
        "shrinkage_weight": bowl.economy_shrinkage_weight,
        "uncertainty_status": bowl.uncertainty_status,
        "replacement_population": bowl.economy_replacement_population,
        "source_standard_error": bowl.economy_source_standard_error,
        "source_ci_95_lower": bowl.economy_source_ci_95_lower,
        "source_ci_95_upper": bowl.economy_source_ci_95_upper,
        "metric": "bowling_runs_saved_above_replacement",
    })
    w = pd.DataFrame({
        "season": bowl.season, "player_id": bowl.player_id,
        "player_name": bowl.player_name, "player_team": bowl.player_team,
        "discipline": "Bowling", "context_type": bowl.context_type,
        "context_value": bowl.context_value, "matches": bowl.matches,
        "exposure_balls": bowl.exposure_balls,
        "average_context_rate": bowl.benchmark_wickets_per_100,
        "replacement_rate": bowl.replacement_wickets_per_100,
        "adjusted_advantage": bowl.wicket_adjusted_advantage,
        "adjusted_player_rate": bowl.adjusted_player_wickets_per_100,
        "rate_advantage_vs_replacement": bowl.wicket_advantage_vs_replacement,
        "pvar_value": bowl.pvar_additional_wickets, "pvar_unit": "additional wickets",
        "shrinkage_weight": bowl.wicket_shrinkage_weight,
        "uncertainty_status": bowl.uncertainty_status,
        "replacement_population": bowl.wicket_replacement_population,
        "source_standard_error": bowl.wicket_source_standard_error,
        "source_ci_95_lower": bowl.wicket_source_ci_95_lower,
        "source_ci_95_upper": bowl.wicket_source_ci_95_upper,
        "metric": "bowling_additional_wickets_above_replacement",
    })
    out = pd.concat([b, e, w], ignore_index=True)
    out["reference_season"] = REFERENCE_SEASON
    out["replacement_minimum_exposure"] = MIN_EXPOSURE
    out["replacement_percentile"] = REPLACEMENT_PERCENTILE
    out["valuation_note"] = (
        "2026 uses frozen 2025 context reference; 2025 is descriptive. "
        "Components are separate and not additive across disciplines."
    )
    return out


def season_summary(ctx):
    rows = []
    keys = ["season", "player_id", "player_name", "player_team"]
    for key, g in ctx.groupby(keys, dropna=False):
        r = dict(zip(keys, key))
        for metric, out_col in [
            ("batting_runs_above_replacement", "batting_pvar_runs"),
            ("bowling_runs_saved_above_replacement", "bowling_pvar_runs_saved"),
            ("bowling_additional_wickets_above_replacement", "bowling_pvar_additional_wickets"),
        ]:
            x = g.loc[g.metric == metric, "pvar_value"]
            r[out_col] = x.sum(min_count=1)
            r[out_col.replace("pvar_", "valued_contexts_")] = int(x.notna().sum())
        r["combined_pvar"] = pd.NA
        r["combined_pvar_status"] = "Not calculated: no defensible wicket-to-runs conversion"
        rows.append(r)
    return pd.DataFrame(rows)


def diagnostics(ctx):
    rows = []
    for (season, metric), g in ctx.groupby(["season", "metric"], dropna=False):
        rows.append({
            "season": season, "metric": metric, "records": len(g),
            "valued_records": int(g.pvar_value.notna().sum()),
            "missing_pvar_records": int(g.pvar_value.isna().sum()),
            "missing_replacement_records": int(g.replacement_rate.isna().sum()),
            "negative_pvar_records": int((g.pvar_value < 0).sum()),
            "positive_pvar_records": int((g.pvar_value > 0).sum()),
            "median_shrinkage_weight": g.shrinkage_weight.median(),
        })
    return pd.DataFrame(rows)


def write_table(con, name, df):
    con.execute(f'DROP TABLE IF EXISTS "{name}"')
    con.register("pvar_df", df)
    con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM pvar_df')
    con.unregister("pvar_df")


def main():
    if not DB_PATH.exists():
        die(f"DuckDB database not found: {DB_PATH}")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    try:
        bm = get_benchmarks(con)
        bat = get_batting(con, bm)
        bowl = get_bowling(con, bm)
        ctx = build_context_output(bat, bowl)

        if ctx.empty:
            die("PVAR output is empty.")
        if ctx.replacement_rate.isna().any():
            bad = ctx.loc[ctx.replacement_rate.isna(),
                          ["season", "discipline", "context_value", "metric"]].drop_duplicates()
            die("Missing replacement benchmark match(es):\n" + bad.to_string(index=False))
        if ctx.pvar_value.notna().sum() == 0:
            die("All PVAR values are null.")
        if not (ctx.reference_season == REFERENCE_SEASON).all():
            die("Unexpected reference season in output.")

        season = season_summary(ctx)
        diag = diagnostics(ctx)

        write_table(con, "PVAR_PLAYER_CONTEXT", ctx)
        write_table(con, "PVAR_PLAYER_SEASON", season)
        write_table(con, "PVAR_DIAGNOSTICS", diag)

        bm.to_csv(EXPORT_DIR / "replacement_benchmarks_used.csv", index=False)
        ctx.to_csv(EXPORT_DIR / "pvar_player_context.csv", index=False)
        season.to_csv(EXPORT_DIR / "pvar_player_season.csv", index=False)
        diag.to_csv(EXPORT_DIR / "pvar_diagnostics.csv", index=False)

        print("PASS: PVAR engine completed.")
        print(f"Context rows: {len(ctx):,}")
        print(f"Player-season rows: {len(season):,}")
        print(f"DuckDB tables: PVAR_PLAYER_CONTEXT, PVAR_PLAYER_SEASON, PVAR_DIAGNOSTICS")
        print(f"CSV exports: {EXPORT_DIR}")
        print("\nDiagnostics:")
        print(diag.to_string(index=False))
        print("\nNo combined batting/bowling score or wicket-to-runs conversion was created.")
    finally:
        con.close()


if __name__ == "__main__":
    main()

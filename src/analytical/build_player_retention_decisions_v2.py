"""Player-level retention decision engine v2.

Inputs expected under <project_root>/data/processed/retention/:
  retention_context_decisions.csv
  retention_player_assessment.csv

Outputs written to the same folder:
  player_retention_decision_v2.csv
  player_retention_decision_v2_audit.csv

Rule philosophy:
- Do not combine batting runs, bowling runs saved, and wickets into an
  unsupported common score.
- A discipline must have at least one eligible context assessment.
- RETAIN: at least one active discipline is positive; no active discipline is
  below replacement or mixed; all active disciplines have some eligible evidence.
- RELEASE CONSIDERATION: every active discipline is below replacement.
- Otherwise MARGINAL.

An INCONCLUSIVE discipline is not treated as negative. A positive contribution
in another discipline can therefore support RETAIN, but the inconclusive
component is explicitly disclosed in the rationale. This is a performance
recommendation, not a franchise-specific auction verdict.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "retention"
CTX_PATH = DATA_DIR / "retention_context_decisions.csv"
PLAYER_PATH = DATA_DIR / "retention_player_assessment.csv"
OUT_PATH = DATA_DIR / "player_retention_decision_v2.csv"
AUDIT_PATH = DATA_DIR / "player_retention_decision_v2_audit.csv"

for path in (CTX_PATH, PLAYER_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input not found: {path}\n"
            "Check that both upstream CSVs are in data/processed/retention/."
        )

ctx = pd.read_csv(CTX_PATH)
players = pd.read_csv(PLAYER_PATH)

keys = ["season", "player_id", "player_name", "player_team"]
required_ctx = keys + ["discipline", "metric", "matches", "exposure_balls",
                       "pvar_ci_95_lower", "pvar_ci_95_upper", "decision_category"]
required_players = keys + ["player_role", "batting_active", "bowling_active"]
for label, frame, required in (("context", ctx, required_ctx), ("player", players, required_players)):
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} input missing columns: {missing}")

# Use the same evidence gate as v1. Thresholds are operational, not optimized.
ctx["eligible"] = (
    ctx["pvar_ci_95_lower"].notna()
    & ctx["pvar_ci_95_upper"].notna()
    & (pd.to_numeric(ctx["matches"], errors="coerce") >= 3)
    & (pd.to_numeric(ctx["exposure_balls"], errors="coerce") >= 30)
)
ctx["positive_evidence"] = ctx["eligible"] & ctx["decision_category"].eq("RETAIN")
ctx["negative_evidence"] = ctx["eligible"] & ctx["decision_category"].eq("RELEASE CONSIDERATION")
ctx["uncertain_evidence"] = ctx["eligible"] & ctx["decision_category"].eq("MARGINAL")


def summarize(group):
    eligible = group[group["eligible"]]
    pos = int(group["positive_evidence"].sum())
    neg = int(group["negative_evidence"].sum())
    inconclusive = int(group["uncertain_evidence"].sum())
    if eligible.empty:
        status = "INSUFFICIENT EVIDENCE"
    elif pos and neg:
        status = "MIXED"
    elif pos:
        status = "POSITIVE"
    elif neg:
        status = "BELOW REPLACEMENT"
    else:
        status = "INCONCLUSIVE"
    return pd.Series({
        "eligible_context_assessments": len(eligible),
        "positive_context_assessments": pos,
        "negative_context_assessments": neg,
        "inconclusive_context_assessments": inconclusive,
        "discipline_assessment": status,
    })

bat = (ctx[ctx.discipline.eq("Batting")].groupby(keys, dropna=False)
       .apply(summarize, include_groups=False).reset_index())
bat = bat.rename(columns={c: "batting_" + c for c in bat.columns if c not in keys})
bowl = (ctx[ctx.discipline.eq("Bowling")].groupby(keys, dropna=False)
        .apply(summarize, include_groups=False).reset_index())
bowl = bowl.rename(columns={c: "bowling_" + c for c in bowl.columns if c not in keys})

# Keep the two bowling value dimensions separate in the audit.
for metric, prefix in [
    ("bowling_runs_saved_above_replacement", "bowling_run_prevention"),
    ("bowling_additional_wickets_above_replacement", "bowling_wicket_contribution"),
]:
    part = (ctx[ctx.metric.eq(metric)].groupby(keys, dropna=False)
            .apply(summarize, include_groups=False).reset_index())
    part = part.rename(columns={c: prefix + "_" + c for c in part.columns if c not in keys})
    bowl = bowl.merge(part, on=keys, how="outer")

out = players.merge(bat, on=keys, how="left").merge(bowl, on=keys, how="left")


def active_statuses(row):
    statuses = []
    if bool(row["batting_active"]):
        statuses.append(("Batting", row.get("batting_discipline_assessment", "INSUFFICIENT EVIDENCE")))
    if bool(row["bowling_active"]):
        statuses.append(("Bowling", row.get("bowling_discipline_assessment", "INSUFFICIENT EVIDENCE")))
    return statuses


def final_decision(row):
    statuses = [status for _, status in active_statuses(row)]
    if not statuses or any(pd.isna(s) or s == "INSUFFICIENT EVIDENCE" for s in statuses):
        return "MARGINAL"
    if all(s == "BELOW REPLACEMENT" for s in statuses):
        return "RELEASE CONSIDERATION"
    if "POSITIVE" in statuses and not any(s in ("BELOW REPLACEMENT", "MIXED") for s in statuses):
        return "RETAIN"
    return "MARGINAL"

out["final_recommendation"] = out.apply(final_decision, axis=1)


def rationale(row):
    components = []
    for discipline, status in active_statuses(row):
        components.append(f"{discipline}: {status}")
    if not row["batting_active"]:
        components.append("Batting: not an active classified discipline")
    if not row["bowling_active"]:
        components.append("Bowling: not an active classified discipline")
    if row["final_recommendation"] == "RETAIN":
        explanation = ("At least one active discipline has positive evidence; no active discipline has "
                       "below-replacement or mixed evidence. Any inconclusive active discipline remains "
                       "an explicit uncertainty, not evidence of positive performance.")
    elif row["final_recommendation"] == "RELEASE CONSIDERATION":
        explanation = "All active disciplines have eligible below-replacement evidence."
    else:
        explanation = ("Evidence is insufficient, mixed, inconclusive, or conflicting; a directional "
                       "player-level recommendation is not supported.")
    return "; ".join(components) + ". " + explanation

out["decision_rationale"] = out.apply(rationale, axis=1)
out["decision_rule_version"] = "v2_positive_contribution_no_evidenced_negative"
out["decision_scope"] = "Performance-evidence recommendation only; not a franchise-specific retention verdict."
out["method_note"] = (
    "Role-aware consolidation of phase-level PVAR intervals. Batting runs, bowling runs saved, and "
    "additional wickets remain separate; no cross-discipline conversion or phase-CI summation. "
    "An inconclusive active discipline is not treated as negative, but is disclosed in the rationale."
)
out["interval_caveat"] = (
    "Underlying phase intervals transform rate-bootstrap intervals with replacement benchmarks fixed; "
    "benchmark uncertainty and cross-phase covariance are excluded."
)

base_cols = keys + [
    "player_role", "batting_active", "bowling_active", "matches_involved",
    "batting_matches", "batting_innings", "balls_faced", "legal_balls_bowled",
    "batting_discipline_assessment", "batting_eligible_context_assessments",
    "batting_positive_context_assessments", "batting_negative_context_assessments",
    "batting_inconclusive_context_assessments", "bowling_discipline_assessment",
    "bowling_eligible_context_assessments", "bowling_positive_context_assessments",
    "bowling_negative_context_assessments", "bowling_inconclusive_context_assessments",
    "bowling_run_prevention_discipline_assessment",
    "bowling_wicket_contribution_discipline_assessment", "final_recommendation",
    "decision_rule_version", "decision_rationale", "decision_scope", "method_note", "interval_caveat"
]
missing = [c for c in base_cols if c not in out.columns]
if missing:
    raise ValueError(f"Expected output columns missing: {missing}")
final = out[base_cols].copy()
if final.duplicated(["season", "player_id"]).any():
    raise AssertionError("Output is not unique by season/player_id")
if len(final) != len(players):
    raise AssertionError("Player-season row count changed during consolidation")

final.to_csv(OUT_PATH, index=False)
out.to_csv(AUDIT_PATH, index=False)

print(f"Player-season rows: {len(final)}")
print("Unique season/player keys:", final[["season", "player_id"]].drop_duplicates().shape[0])
print("\nFinal recommendation counts:")
print(final.final_recommendation.value_counts().to_string())
print("\nBy season:")
print(final.groupby(["season", "final_recommendation"]).size().to_string())
print("\nBy role:")
print(final.groupby(["player_role", "final_recommendation"]).size().to_string())
print("\nWrote:", OUT_PATH)
print("Wrote:", AUDIT_PATH)

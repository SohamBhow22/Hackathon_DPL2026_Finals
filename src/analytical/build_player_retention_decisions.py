"""Consolidate phase-level PVAR evidence into one auditable player-season decision.

This is a conservative, role-aware rule system. It does not combine batting runs,
bowling runs saved and wickets into an invented common score. The output is a
performance-evidence recommendation, not a franchise-specific auction decision.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CTX_PATH = (
    ROOT
    / "data"
    / "processed"
    / "retention"
    / "retention_context_decisions.csv"
)
PLAYER_PATH = ROOT / "data" / "processed" / "retention" / "retention_player_assessment.csv"
OUT_PATH = ROOT / "data" / "processed" / "retention" / "player_retention_decision.csv"
AUDIT_PATH = ROOT / "data" / "processed" / "retention" / "player_retention_decision_audit.csv"

ctx = pd.read_csv(CTX_PATH)
players = pd.read_csv(PLAYER_PATH)

# Only context assessments with a usable transformed interval and the agreed
# minimum exposure are eligible to count as directional evidence.
ctx['eligible'] = (
    ctx['pvar_ci_95_lower'].notna()
    & ctx['pvar_ci_95_upper'].notna()
    & (pd.to_numeric(ctx['matches'], errors='coerce') >= 3)
    & (pd.to_numeric(ctx['exposure_balls'], errors='coerce') >= 30)
)
ctx['positive_evidence'] = ctx['eligible'] & ctx['decision_category'].eq('RETAIN')
ctx['negative_evidence'] = ctx['eligible'] & ctx['decision_category'].eq('RELEASE CONSIDERATION')
ctx['uncertain_evidence'] = ctx['eligible'] & ctx['decision_category'].eq('MARGINAL')

keys = ['season', 'player_id', 'player_name', 'player_team']

# Summarise batting and bowling separately. Bowling retains its two distinct
# outcomes (run prevention and wicket contribution) in the audit columns.
def summarize(g):
    elig = g[g['eligible']]
    pos = int(g['positive_evidence'].sum())
    neg = int(g['negative_evidence'].sum())
    unc = int(g['uncertain_evidence'].sum())
    if len(elig) == 0:
        status = 'INSUFFICIENT EVIDENCE'
    elif pos and neg:
        status = 'MIXED'
    elif pos:
        status = 'POSITIVE'
    elif neg:
        status = 'BELOW REPLACEMENT'
    else:
        status = 'INCONCLUSIVE'
    return pd.Series({
        'eligible_context_assessments': len(elig),
        'positive_context_assessments': pos,
        'negative_context_assessments': neg,
        'inconclusive_context_assessments': unc,
        'discipline_assessment': status,
    })

bat = ctx[ctx.discipline.eq('Batting')].groupby(keys, dropna=False).apply(summarize, include_groups=False).reset_index()
bat = bat.rename(columns={c: 'batting_' + c for c in bat.columns if c not in keys})
bowl = ctx[ctx.discipline.eq('Bowling')].groupby(keys, dropna=False).apply(summarize, include_groups=False).reset_index()
bowl = bowl.rename(columns={c: 'bowling_' + c for c in bowl.columns if c not in keys})

# Separate bowling metric audit, because wickets and runs saved are not additive.
for metric, prefix in [
    ('bowling_runs_saved_above_replacement', 'bowling_run_prevention'),
    ('bowling_additional_wickets_above_replacement', 'bowling_wicket_contribution'),
]:
    z = ctx[ctx.metric.eq(metric)].groupby(keys, dropna=False).apply(summarize, include_groups=False).reset_index()
    z = z.rename(columns={c: prefix + '_' + c for c in z.columns if c not in keys})
    bowl = bowl.merge(z, on=keys, how='outer')

out = players.merge(bat, on=keys, how='left').merge(bowl, on=keys, how='left')

# Determine whether each active discipline has any directional assessment.
# No activity is not a negative signal; inactive disciplines are excluded.
def final_decision(r):
    active = []
    if bool(r['batting_active']):
        active.append(r.get('batting_discipline_assessment', 'INSUFFICIENT EVIDENCE'))
    if bool(r['bowling_active']):
        active.append(r.get('bowling_discipline_assessment', 'INSUFFICIENT EVIDENCE'))
    if not active:
        return 'MARGINAL'
    # Require evidence in every active discipline before issuing a directional
    # player-level recommendation. This is deliberately conservative for all-rounders.
    if any(s == 'INSUFFICIENT EVIDENCE' for s in active):
        return 'MARGINAL'
    if any(s in ('MIXED', 'INCONCLUSIVE') for s in active):
        return 'MARGINAL'
    if any(s == 'BELOW REPLACEMENT' for s in active) and any(s == 'POSITIVE' for s in active):
        return 'MARGINAL'
    if all(s == 'BELOW REPLACEMENT' for s in active):
        return 'RELEASE CONSIDERATION'
    if any(s == 'POSITIVE' for s in active) and all(s == 'POSITIVE' for s in active):
        return 'RETAIN'
    return 'MARGINAL'

out['final_recommendation'] = out.apply(final_decision, axis=1)

# Rationale is generated from the component assessments, preserving role context.
def rationale(r):
    parts = []
    if r['batting_active']:
        parts.append('Batting: ' + str(r.get('batting_discipline_assessment', 'INSUFFICIENT EVIDENCE')))
    else:
        parts.append('Batting: not an active classified discipline')
    if r['bowling_active']:
        parts.append('Bowling: ' + str(r.get('bowling_discipline_assessment', 'INSUFFICIENT EVIDENCE')))
        rr = r.get('bowling_run_prevention_discipline_assessment', 'INSUFFICIENT EVIDENCE')
        ww = r.get('bowling_wicket_contribution_discipline_assessment', 'INSUFFICIENT EVIDENCE')
        parts.append(f'Bowling components — run prevention: {rr}; wicket contribution: {ww}')
    else:
        parts.append('Bowling: not an active classified discipline')
    if r['final_recommendation'] == 'RETAIN':
        parts.append('All active disciplines have eligible positive evidence and no eligible negative or inconclusive context assessment.')
    elif r['final_recommendation'] == 'RELEASE CONSIDERATION':
        parts.append('All active disciplines have eligible below-replacement evidence and no eligible positive context assessment.')
    else:
        parts.append('Evidence is mixed, inconclusive, or insufficient in at least one active discipline; no directional player-level verdict is justified.')
    if r['player_role'] == 'Limited evidence':
        parts.append('Role classification indicates limited evidence; this is not a release signal.')
    return ' '.join(parts)

out['decision_rationale'] = out.apply(rationale, axis=1)
out['decision_scope'] = 'Performance-evidence recommendation only; not a franchise-specific retention verdict.'
out['method_note'] = (
    'Role-aware consolidation of phase-level PVAR intervals. Batting runs, bowling runs saved, '
    'and additional wickets remain separate; no cross-discipline conversion or phase-CI summation. '
    'A directional player decision requires eligible evidence in every active discipline.'
)
out['interval_caveat'] = (
    'Underlying phase intervals transform rate-bootstrap intervals with replacement benchmarks fixed; '
    'benchmark uncertainty and cross-phase covariance are excluded.'
)

# Compact output plus full audit. One row per player-season is enforced.
base_cols = keys + [
    'player_role', 'batting_active', 'bowling_active', 'matches_involved',
    'batting_matches', 'batting_innings', 'balls_faced', 'legal_balls_bowled',
    'batting_discipline_assessment', 'batting_eligible_context_assessments',
    'batting_positive_context_assessments', 'batting_negative_context_assessments',
    'batting_inconclusive_context_assessments',
    'bowling_discipline_assessment', 'bowling_eligible_context_assessments',
    'bowling_positive_context_assessments', 'bowling_negative_context_assessments',
    'bowling_inconclusive_context_assessments',
    'bowling_run_prevention_discipline_assessment',
    'bowling_wicket_contribution_discipline_assessment',
    'final_recommendation', 'decision_rationale', 'decision_scope', 'method_note', 'interval_caveat'
]
# keep only columns that exist; fail if core columns are missing
missing = [c for c in base_cols if c not in out.columns]
if missing:
    raise ValueError(f'Missing expected output columns: {missing}')
final = out[base_cols].copy()
if final.duplicated(['season', 'player_id']).any():
    raise ValueError('Output is not unique by season/player_id')
final.to_csv(OUT_PATH, index=False)
out.to_csv(AUDIT_PATH, index=False)

print(f'Player-season rows: {len(final)}')
print('Unique season/player keys:', final[['season','player_id']].drop_duplicates().shape[0])
print('\nFinal recommendation counts:')
print(final['final_recommendation'].value_counts(dropna=False).to_string())
print('\nBy season:')
print(final.groupby(['season','final_recommendation']).size().to_string())
print('\nBy role:')
print(final.groupby(['player_role','final_recommendation']).size().to_string())
print('\nWrote:', OUT_PATH)
print('Wrote:', AUDIT_PATH)

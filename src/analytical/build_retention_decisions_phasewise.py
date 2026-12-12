"""Create transparent phase-level retention decision labels from existing PVAR outputs.

No source data or existing outputs are modified. PVAR intervals are obtained by
linearly transforming the existing bootstrap interval for the adjusted rate,
while holding the replacement benchmark fixed. They therefore exclude benchmark
uncertainty and are not full end-to-end intervals.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SRC = ROOT / "data" / "processed" / "pvar" / "pvar_player_context.csv"
OUT = ROOT / "data" / "processed" / "retention" / "retention_context_decisions.csv"

MIN_MATCHES = 3
MIN_EXPOSURE_BALLS = 30

x = pd.read_csv(SRC)

# Transform adjusted-rate bootstrap bounds into PVAR bounds, preserving direction.
lo = pd.to_numeric(x['source_ci_95_lower'], errors='coerce')
hi = pd.to_numeric(x['source_ci_95_upper'], errors='coerce')
rep = pd.to_numeric(x['replacement_rate'], errors='coerce')
balls = pd.to_numeric(x['exposure_balls'], errors='coerce')

x['pvar_ci_95_lower'] = np.nan
x['pvar_ci_95_upper'] = np.nan

bat = x['metric'].eq('batting_runs_above_replacement')
# Batting: balls/100 * (adjusted scoring rate - replacement rate)
x.loc[bat, 'pvar_ci_95_lower'] = balls[bat] / 100 * (lo[bat] - rep[bat])
x.loc[bat, 'pvar_ci_95_upper'] = balls[bat] / 100 * (hi[bat] - rep[bat])

bowl_runs = x['metric'].eq('bowling_runs_saved_above_replacement')
# Economy: balls/6 * (replacement economy - adjusted economy); invert bounds.
x.loc[bowl_runs, 'pvar_ci_95_lower'] = balls[bowl_runs] / 6 * (rep[bowl_runs] - hi[bowl_runs])
x.loc[bowl_runs, 'pvar_ci_95_upper'] = balls[bowl_runs] / 6 * (rep[bowl_runs] - lo[bowl_runs])

bowl_wkts = x['metric'].eq('bowling_additional_wickets_above_replacement')
# Wickets: balls/100 * (adjusted wicket rate - replacement wicket rate).
x.loc[bowl_wkts, 'pvar_ci_95_lower'] = balls[bowl_wkts] / 100 * (lo[bowl_wkts] - rep[bowl_wkts])
x.loc[bowl_wkts, 'pvar_ci_95_upper'] = balls[bowl_wkts] / 100 * (hi[bowl_wkts] - rep[bowl_wkts])

matches = pd.to_numeric(x['matches'], errors='coerce')
adequate = (
    x['pvar_value'].notna()
    & x['pvar_ci_95_lower'].notna()
    & x['pvar_ci_95_upper'].notna()
    & (matches >= MIN_MATCHES)
    & (balls >= MIN_EXPOSURE_BALLS)
)

x['decision_category'] = 'MARGINAL'
x.loc[~adequate, 'decision_category'] = 'MARGINAL — INSUFFICIENT EVIDENCE'
x.loc[adequate & (x['pvar_ci_95_lower'] > 0), 'decision_category'] = 'RETAIN'
x.loc[adequate & (x['pvar_ci_95_upper'] < 0), 'decision_category'] = 'RELEASE CONSIDERATION'
x['decision_rule'] = (
    f'RETAIN if transformed 95% PVAR interval > 0; '
    f'RELEASE CONSIDERATION if interval < 0; otherwise MARGINAL. '
    f'Minimum evidence: {MIN_MATCHES} matches and {MIN_EXPOSURE_BALLS} balls.'
)
x['interval_caveat'] = (
    'Rate bootstrap interval transformed to PVAR with replacement benchmark fixed; '
    'benchmark uncertainty and cross-phase covariance are not included.'
)
x['decision_scope'] = 'Phase-level metric signal only; not a whole-player franchise verdict.'

cols = [
    'season','player_id','player_name','player_team','discipline','metric','context_value',
    'matches','exposure_balls','pvar_value','pvar_ci_95_lower','pvar_ci_95_upper',
    'replacement_rate','replacement_population','uncertainty_status','decision_category',
    'decision_rule','interval_caveat','decision_scope'
]
x[cols].to_csv(OUT, index=False)

print('Wrote:', OUT)
print('\nDecision counts:')
print(x.groupby(['discipline','metric','decision_category'], dropna=False).size().to_string())
print('\nBy season:')
print(x.groupby(['season','discipline','decision_category']).size().to_string())
print('\nRows:', len(x), 'with interval:', x['pvar_ci_95_lower'].notna().sum(), 'adequate evidence:', adequate.sum())

from pathlib import Path

import duckdb


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "dpl.duckdb"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "retention"

COVERAGE_HIGH = 90.0
COVERAGE_MODERATE = 75.0
POSITION_MIN_BALLS = 30
MAX_ALTERNATIVES = 5

REQUIRED_TABLES = [
    "PLAYER_SEASON_ROLE_CLASSIFICATION",
    "PLAYER_SEASON_BATTING_PROFILE",
    "PLAYER_SEASON_BOWLING_PROFILE",
    "PLAYER_SEASON_BATTING_POSITION",
    "PVAR_PLAYER_SEASON",
    "PVAR_PLAYER_CONTEXT",
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def table_exists(con, table_name):
    return con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """,
        [table_name],
    ).fetchone()[0] > 0


def validate_source_tables(con):
    missing = [
        name for name in REQUIRED_TABLES
        if not table_exists(con, name)
    ]
    if missing:
        raise RuntimeError(f"Missing required DuckDB tables: {missing}")


def create_or_replace_table(con, table_name, query):
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(f"CREATE TABLE {table_name} AS {query}")


def export_table(con, table_name):
    output_path = OUTPUT_DIR / f"{table_name.lower()}.csv"
    escaped_path = str(output_path).replace("'", "''")
    con.execute(
        f"COPY {table_name} TO '{escaped_path}' (HEADER, DELIMITER ',')"
    )


# ---------------------------------------------------------------------
# 1. Context-level assessment
# ---------------------------------------------------------------------

def build_context_assessment(con):
    query = """
    SELECT
        season, player_id, player_name, player_team,
        discipline, context_type, context_value, metric,
        matches, exposure_balls,
        average_context_rate, replacement_rate,
        adjusted_player_rate, adjusted_advantage,
        rate_advantage_vs_replacement,
        pvar_value, pvar_unit,
        shrinkage_weight, uncertainty_status,
        replacement_population, source_standard_error,
        source_ci_95_lower, source_ci_95_upper,
        reference_season, replacement_minimum_exposure,
        replacement_percentile, valuation_note,
        CASE
            WHEN pvar_value IS NULL THEN 'Insufficient evidence'
            WHEN pvar_value > 0 THEN 'Positive contribution'
            WHEN pvar_value < 0 THEN 'Below replacement'
            ELSE 'Neutral contribution'
        END AS performance_signal,
        CASE
            WHEN pvar_value IS NULL THEN 'Unvalued'
            WHEN uncertainty_status =
                'Insufficient matches for bootstrap interval'
                THEN 'Valuation available; interval unavailable'
            ELSE 'Valuation available'
        END AS valuation_status
    FROM PVAR_PLAYER_CONTEXT
    WHERE metric IN (
        'batting_runs_above_replacement',
        'bowling_runs_saved_above_replacement',
        'bowling_additional_wickets_above_replacement'
    )
    """
    create_or_replace_table(con, "RETENTION_CONTEXT_ASSESSMENT", query)


# ---------------------------------------------------------------------
# 2. Context coverage
# ---------------------------------------------------------------------

def build_coverage_table(con):
    query = """
    WITH discipline_contexts AS (
        SELECT
            season, player_id, player_name, player_team,
            'Batting' AS discipline, context_value,
            matches, exposure_balls, pvar_value
        FROM PVAR_PLAYER_CONTEXT
        WHERE metric = 'batting_runs_above_replacement'

        UNION ALL

        SELECT
            season, player_id, player_name, player_team,
            'Bowling' AS discipline, context_value,
            matches, exposure_balls, pvar_value
        FROM PVAR_PLAYER_CONTEXT
        WHERE metric = 'bowling_runs_saved_above_replacement'
    )
    SELECT
        season, player_id, discipline,
        COUNT(*) AS observed_contexts,
        COUNT(pvar_value) AS valued_contexts,
        COUNT(*) - COUNT(pvar_value) AS unvalued_contexts,
        SUM(exposure_balls) AS total_exposure_balls,
        SUM(exposure_balls) FILTER (
            WHERE pvar_value IS NOT NULL
        ) AS valued_exposure_balls,
        SUM(exposure_balls) FILTER (
            WHERE pvar_value IS NULL
        ) AS unvalued_exposure_balls,
        ROUND(
            100.0 * SUM(exposure_balls) FILTER (
                WHERE pvar_value IS NOT NULL
            ) / NULLIF(SUM(exposure_balls), 0),
            2
        ) AS exposure_coverage_pct,
        COUNT(*) FILTER (WHERE pvar_value > 0) AS positive_contexts,
        COUNT(*) FILTER (WHERE pvar_value < 0) AS negative_contexts
    FROM discipline_contexts
    GROUP BY season, player_id, discipline
    """
    create_or_replace_table(con, "RETENTION_COVERAGE", query)


# ---------------------------------------------------------------------
# 3. Player-level assessment
# ---------------------------------------------------------------------

def build_player_assessment(con):
    query = """
    WITH base AS (
        SELECT
            r.season, r.player_id, r.player_name, p.player_team,
            r.player_role, r.batting_active, r.bowling_active,
            r.matches_involved, r.batting_matches, r.batting_innings,
            r.balls_faced, r.batting_runs AS canonical_batting_runs,
            r.bowling_matches, r.bowling_innings,
            r.legal_balls_bowled, r.bowling_runs_conceded,
            r.credited_wickets,
            r.classification_min_matches,
            r.classification_min_batting_balls,
            r.classification_min_bowling_balls,
            r.role_definition_version,
            bp.matches_batted, bp.batting_runs AS profile_batting_runs,
            bp.balls_faced AS profile_balls_faced,
            bp.dismissals, bp.fours, bp.sixes, bp.dot_balls,
            bp.batting_average, bp.strike_rate,
            bp.boundary_frequency_pct,
            bp.dot_ball_pct AS batting_dot_ball_pct,
            bp.boundary_runs_pct,
            bw.matches_bowled, bw.economy_rate,
            bw.bowling_strike_rate, bw.bowling_average,
            bw.dot_ball_pct AS bowling_dot_ball_pct,
            p.batting_pvar_runs, p.batting_valued_contexts_runs,
            p.bowling_pvar_runs_saved,
            p.bowling_valued_contexts_runs_saved,
            p.bowling_pvar_additional_wickets,
            p.bowling_valued_contexts_additional_wickets
        FROM PLAYER_SEASON_ROLE_CLASSIFICATION r
        LEFT JOIN PLAYER_SEASON_BATTING_PROFILE bp
            ON r.season = bp.season AND r.player_id = bp.player_id
        LEFT JOIN PLAYER_SEASON_BOWLING_PROFILE bw
            ON r.season = bw.season AND r.player_id = bw.player_id
        LEFT JOIN PVAR_PLAYER_SEASON p
            ON r.season = p.season AND r.player_id = p.player_id
    ),
    signals AS (
        SELECT
            b.*,
            COALESCE(bat.positive_contexts, 0) AS batting_positive_contexts,
            COALESCE(bat.negative_contexts, 0) AS batting_negative_contexts,
            COALESCE(bowl.positive_contexts, 0) AS bowling_positive_contexts,
            COALESCE(bowl.negative_contexts, 0) AS bowling_negative_contexts,
            bat.observed_contexts AS batting_observed_contexts,
            bat.valued_contexts AS batting_valued_contexts,
            bat.exposure_coverage_pct AS batting_exposure_coverage_pct,
            bowl.observed_contexts AS bowling_observed_contexts,
            bowl.valued_contexts AS bowling_valued_contexts,
            bowl.exposure_coverage_pct AS bowling_exposure_coverage_pct
        FROM base b
        LEFT JOIN RETENTION_COVERAGE bat
            ON b.season = bat.season AND b.player_id = bat.player_id
            AND bat.discipline = 'Batting'
        LEFT JOIN RETENTION_COVERAGE bowl
            ON b.season = bowl.season AND b.player_id = bowl.player_id
            AND bowl.discipline = 'Bowling'
    )
    SELECT
        *,
        CASE
            WHEN batting_pvar_runs IS NULL THEN 'Insufficient evidence'
            WHEN batting_positive_contexts > 0
             AND batting_negative_contexts > 0 THEN 'Mixed contribution'
            WHEN batting_pvar_runs > 0 THEN 'Positive contribution'
            WHEN batting_pvar_runs < 0 THEN 'Below replacement'
            ELSE 'Neutral contribution'
        END AS batting_performance_signal,
        CASE
            WHEN batting_pvar_runs IS NULL
              OR batting_exposure_coverage_pct IS NULL THEN 'Unvalued'
            WHEN batting_exposure_coverage_pct >= 90 THEN 'High coverage'
            WHEN batting_exposure_coverage_pct >= 75 THEN 'Moderate coverage'
            ELSE 'Low coverage'
        END AS batting_evidence_quality,
        CASE
            WHEN bowling_pvar_runs_saved IS NULL THEN 'Insufficient evidence'
            WHEN bowling_positive_contexts > 0
             AND bowling_negative_contexts > 0 THEN 'Mixed contribution'
            WHEN bowling_pvar_runs_saved > 0 THEN 'Positive contribution'
            WHEN bowling_pvar_runs_saved < 0 THEN 'Below replacement'
            ELSE 'Neutral contribution'
        END AS bowling_run_prevention_signal,
        CASE
            WHEN bowling_pvar_additional_wickets IS NULL
                THEN 'Insufficient evidence'
            WHEN bowling_pvar_additional_wickets > 0
                THEN 'Positive contribution'
            WHEN bowling_pvar_additional_wickets < 0
                THEN 'Below replacement'
            ELSE 'Neutral contribution'
        END AS bowling_wicket_contribution_signal,
        CASE
            WHEN bowling_pvar_runs_saved IS NULL
             AND bowling_pvar_additional_wickets IS NULL
                THEN 'Unvalued'
            WHEN bowling_exposure_coverage_pct IS NULL
                THEN 'Unvalued'
            WHEN bowling_exposure_coverage_pct >= 90
                THEN 'High coverage'
            WHEN bowling_exposure_coverage_pct >= 75
                THEN 'Moderate coverage'
            ELSE 'Low coverage'
        END AS bowling_evidence_quality
    FROM signals
    """
    create_or_replace_table(con, "RETENTION_PLAYER_ASSESSMENT", query)


# ---------------------------------------------------------------------
# 4. Position-specific batting exposure
# ---------------------------------------------------------------------

def build_position_exposure(con):
    query = """
    SELECT
        season,
        player_id,
        observed_striker_order_group,
        SUM(balls_faced) AS position_balls_faced,
        SUM(matches) AS position_matches,
        SUM(innings) AS position_innings,
        SUM(batting_runs) AS position_batting_runs,
        SUM(batting_runs) * 100.0 /
            NULLIF(SUM(balls_faced), 0) AS position_strike_rate
    FROM PLAYER_SEASON_BATTING_POSITION
    GROUP BY season, player_id, observed_striker_order_group
    """
    create_or_replace_table(con, "RETENTION_POSITION_EXPOSURE", query)


# ---------------------------------------------------------------------
# 5. Alternative comparisons
# ---------------------------------------------------------------------

def build_candidate_audit(con):
    """
    Preserve the complete eligible alternative pool before top-five ranking.

    The audit includes candidates below the phase-exposure thresholds so that
    the effect of 30- and 60-ball eligibility rules can be measured.
    Batting candidates must still satisfy the existing 30-ball position-group
    requirement. Bowling candidates must satisfy the existing role/context/team
    rules. No candidate is removed from this audit solely for low phase exposure.
    """
    query = f"""
    WITH pvar AS (
        SELECT
            season, player_id, player_name, player_team,
            discipline, metric, context_type, context_value,
            matches, exposure_balls, pvar_value, pvar_unit,
            shrinkage_weight, uncertainty_status,
            adjusted_player_rate, replacement_rate,
            rate_advantage_vs_replacement
        FROM PVAR_PLAYER_CONTEXT
        WHERE pvar_value IS NOT NULL
          AND exposure_balls > 0
          AND context_type = 'Match phase'
          AND metric IN (
              'batting_runs_above_replacement',
              'bowling_runs_saved_above_replacement',
              'bowling_additional_wickets_above_replacement'
          )
    ),
    eligible AS (
        SELECT
            v.*,
            r.player_role,
            r.batting_active,
            r.bowling_active
        FROM pvar v
        INNER JOIN PLAYER_SEASON_ROLE_CLASSIFICATION r
            ON v.season = r.season AND v.player_id = r.player_id
        WHERE
            (v.discipline = 'Batting' AND r.batting_active = TRUE)
            OR
            (v.discipline = 'Bowling' AND r.bowling_active = TRUE)
    ),
    batting_eligible AS (
        SELECT
            e.*,
            x.observed_striker_order_group,
            x.position_balls_faced,
            x.position_matches,
            x.position_innings,
            x.position_strike_rate
        FROM eligible e
        INNER JOIN RETENTION_POSITION_EXPOSURE x
            ON e.season = x.season AND e.player_id = x.player_id
        WHERE e.discipline = 'Batting'
          AND x.position_balls_faced >= {POSITION_MIN_BALLS}
    ),
    candidate_pairs AS (
        SELECT
            f.season, f.discipline, f.metric, f.context_type,
            f.context_value, f.player_role,
            f.player_id AS focal_player_id,
            f.player_name AS focal_player_name,
            f.player_team AS focal_player_team,
            a.player_id AS alternative_player_id,
            a.player_name AS alternative_player_name,
            a.player_team AS alternative_player_team,
            f.matches AS focal_phase_matches,
            a.matches AS alternative_phase_matches,
            f.exposure_balls AS focal_phase_exposure_balls,
            a.exposure_balls AS alternative_phase_exposure_balls,
            f.pvar_value AS focal_pvar,
            a.pvar_value AS alternative_observed_pvar,
            a.pvar_value * f.exposure_balls /
                NULLIF(a.exposure_balls, 0) AS alternative_projected_pvar,
            a.pvar_value * f.exposure_balls /
                NULLIF(a.exposure_balls, 0) - f.pvar_value
                AS projected_pvar_difference,
            f.shrinkage_weight AS focal_shrinkage_weight,
            a.shrinkage_weight AS alternative_shrinkage_weight,
            f.uncertainty_status AS focal_uncertainty_status,
            a.uncertainty_status AS alternative_uncertainty_status,
            f.adjusted_player_rate AS focal_adjusted_player_rate,
            a.adjusted_player_rate AS alternative_adjusted_player_rate,
            f.replacement_rate,
            f.rate_advantage_vs_replacement AS focal_rate_advantage,
            a.rate_advantage_vs_replacement AS alternative_rate_advantage,
            f.pvar_unit,
            f.observed_striker_order_group,
            f.position_balls_faced AS focal_position_balls,
            a.position_balls_faced AS alternative_position_balls,
            f.position_matches AS focal_position_matches,
            a.position_matches AS alternative_position_matches,
            f.position_innings AS focal_position_innings,
            a.position_innings AS alternative_position_innings,
            f.position_strike_rate AS focal_position_strike_rate,
            a.position_strike_rate AS alternative_position_strike_rate,
            CASE
                WHEN a.position_balls_faced >= 90 THEN 'Higher position exposure'
                WHEN a.position_balls_faced >= 60 THEN 'Moderate position exposure'
                ELSE 'Limited position exposure'
            END AS alternative_position_evidence
        FROM batting_eligible f
        INNER JOIN batting_eligible a
            ON f.season = a.season
            AND f.player_role = a.player_role
            AND f.context_type = a.context_type
            AND f.context_value = a.context_value
            AND f.metric = a.metric
            AND f.observed_striker_order_group =
                a.observed_striker_order_group
            AND f.player_id <> a.player_id
        WHERE f.player_team IS NOT NULL
          AND a.player_team IS NOT NULL
          AND f.player_team <> a.player_team

        UNION ALL

        SELECT
            f.season, f.discipline, f.metric, f.context_type,
            f.context_value, f.player_role,
            f.player_id, f.player_name, f.player_team,
            a.player_id, a.player_name, a.player_team,
            f.matches, a.matches,
            f.exposure_balls, a.exposure_balls,
            f.pvar_value, a.pvar_value,
            a.pvar_value * f.exposure_balls /
                NULLIF(a.exposure_balls, 0),
            a.pvar_value * f.exposure_balls /
                NULLIF(a.exposure_balls, 0) - f.pvar_value,
            f.shrinkage_weight, a.shrinkage_weight,
            f.uncertainty_status, a.uncertainty_status,
            f.adjusted_player_rate, a.adjusted_player_rate,
            f.replacement_rate,
            f.rate_advantage_vs_replacement,
            a.rate_advantage_vs_replacement,
            f.pvar_unit,
            CAST(NULL AS VARCHAR),
            CAST(NULL AS DOUBLE),
            CAST(NULL AS DOUBLE),
            CAST(NULL AS BIGINT),
            CAST(NULL AS BIGINT),
            CAST(NULL AS BIGINT),
            CAST(NULL AS BIGINT),
            CAST(NULL AS DOUBLE),
            CAST(NULL AS DOUBLE),
            CAST(NULL AS VARCHAR)
        FROM eligible f
        INNER JOIN eligible a
            ON f.season = a.season
            AND f.player_role = a.player_role
            AND f.context_type = a.context_type
            AND f.context_value = a.context_value
            AND f.metric = a.metric
            AND f.player_id <> a.player_id
        WHERE f.discipline = 'Bowling'
          AND a.discipline = 'Bowling'
          AND f.player_team IS NOT NULL
          AND a.player_team IS NOT NULL
          AND f.player_team <> a.player_team
    ),
    ranked AS (
        SELECT
            *,
            alternative_phase_exposure_balls >= 30
                AS meets_phase_exposure_30,
            alternative_phase_exposure_balls >= 60
                AS meets_phase_exposure_60,
            ROW_NUMBER() OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
                ORDER BY
                    alternative_projected_pvar DESC,
                    alternative_phase_exposure_balls DESC,
                    alternative_position_balls DESC NULLS LAST,
                    alternative_player_id
            ) AS candidate_rank_before_threshold,
            ROW_NUMBER() OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
                ORDER BY
                    CASE WHEN alternative_phase_exposure_balls >= 30
                         THEN 0 ELSE 1 END,
                    alternative_projected_pvar DESC,
                    alternative_phase_exposure_balls DESC,
                    alternative_position_balls DESC NULLS LAST,
                    alternative_player_id
            ) AS candidate_rank_ordered_at_30,
            ROW_NUMBER() OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
                ORDER BY
                    CASE WHEN alternative_phase_exposure_balls >= 60
                         THEN 0 ELSE 1 END,
                    alternative_projected_pvar DESC,
                    alternative_phase_exposure_balls DESC,
                    alternative_position_balls DESC NULLS LAST,
                    alternative_player_id
            ) AS candidate_rank_ordered_at_60,
            COUNT(*) OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
            ) AS candidate_pool_size_before_threshold,
            COUNT(*) FILTER (
                WHERE alternative_phase_exposure_balls >= 30
            ) OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
            ) AS candidate_pool_size_at_30,
            COUNT(*) FILTER (
                WHERE alternative_phase_exposure_balls >= 60
            ) OVER (
                PARTITION BY
                    season, focal_player_id, metric, context_type,
                    context_value, observed_striker_order_group
            ) AS candidate_pool_size_at_60
        FROM candidate_pairs
    )
    SELECT
        *,
        CASE
            WHEN meets_phase_exposure_30
                THEN candidate_rank_ordered_at_30
            ELSE NULL
        END AS candidate_rank_at_30,
        CASE
            WHEN meets_phase_exposure_60
                THEN candidate_rank_ordered_at_60
            ELSE NULL
        END AS candidate_rank_at_60,
        'Exposure-standardised historical estimate; not a forecast'
            AS projection_interpretation,
        'Observed dataset comparison; not confirmed auction availability'
            AS comparison_scope
    FROM ranked
    """
    create_or_replace_table(
        con, "RETENTION_ALTERNATIVE_CANDIDATE_AUDIT", query
    )


def build_alternative_comparison(con):
    """
    Build the top-five shortlist only after applying the 30-ball phase
    exposure rule. Pool counts are calculated before the top-five filter.
    """
    query = f"""
    WITH eligible_candidates AS (
        SELECT *
        FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
        WHERE meets_phase_exposure_30 = TRUE
    ),
    ranked AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY
                    season, focal_player_id, metric,
                    context_type, context_value,
                    observed_striker_order_group
                ORDER BY
                    alternative_projected_pvar DESC,
                    alternative_phase_exposure_balls DESC,
                    alternative_position_balls DESC NULLS LAST,
                    alternative_player_id
            ) AS alternative_rank
        FROM eligible_candidates
    )
    SELECT
        *,
        candidate_pool_size_at_30 AS eligible_alternative_count,
        CASE
            WHEN candidate_pool_size_at_30 >= {MAX_ALTERNATIVES}
                THEN 'At least five eligible alternatives at 30 balls'
            WHEN candidate_pool_size_at_30 >= 3
                THEN 'Three or four eligible alternatives at 30 balls'
            ELSE 'Fewer than three eligible alternatives at 30 balls'
        END AS alternative_pool_status,
        '30-ball minimum candidate phase exposure applied'
            AS phase_exposure_rule
    FROM ranked
    WHERE alternative_rank <= {MAX_ALTERNATIVES}
    """
    create_or_replace_table(
        con, "RETENTION_ALTERNATIVE_COMPARISON", query
    )


# ---------------------------------------------------------------------
# 6. Diagnostics
# ---------------------------------------------------------------------

def build_diagnostics(con):
    query = """
    SELECT
        season,
        'Player population' AS diagnostic,
        COUNT(*) AS record_count,
        COUNT(*) AS measured_count,
        'Player-season records in role classification' AS interpretation
    FROM PLAYER_SEASON_ROLE_CLASSIFICATION
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Missing batting PVAR', COUNT(*),
        COUNT(*) FILTER (WHERE batting_pvar_runs IS NULL),
        'Players with no valued batting PVAR'
    FROM RETENTION_PLAYER_ASSESSMENT
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Missing bowling runs-saved PVAR', COUNT(*),
        COUNT(*) FILTER (WHERE bowling_pvar_runs_saved IS NULL),
        'Players with no valued bowling runs-saved PVAR'
    FROM RETENTION_PLAYER_ASSESSMENT
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Missing bowling additional-wickets PVAR', COUNT(*),
        COUNT(*) FILTER (
            WHERE bowling_pvar_additional_wickets IS NULL
        ),
        'Players with no valued bowling additional-wickets PVAR'
    FROM RETENTION_PLAYER_ASSESSMENT
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Duplicate player-season assessments', COUNT(*),
        COUNT(*) - COUNT(DISTINCT player_id),
        'Expected duplicate count is zero'
    FROM RETENTION_PLAYER_ASSESSMENT
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Missing role classification', COUNT(*),
        COUNT(*) FILTER (WHERE player_role IS NULL),
        'Expected missing role count is zero'
    FROM RETENTION_PLAYER_ASSESSMENT
    GROUP BY season

    UNION ALL

    SELECT
        season, 'Alternative comparison rows', COUNT(*), COUNT(*),
        'Top-five alternatives per focal player, metric and context'
    FROM RETENTION_ALTERNATIVE_COMPARISON
    GROUP BY season


    UNION ALL

    SELECT
        season, 'Full alternative candidate audit rows', COUNT(*), COUNT(*),
        'All role/team/context/position-eligible candidates before phase-exposure filtering and top-five ranking'
    FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
    GROUP BY season
    """
    create_or_replace_table(con, "RETENTION_DIAGNOSTICS", query)


# ---------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------

def validate_outputs(con):
    assessment_count = con.execute(
        "SELECT COUNT(*) FROM RETENTION_PLAYER_ASSESSMENT"
    ).fetchone()[0]
    role_count = con.execute(
        "SELECT COUNT(*) FROM PLAYER_SEASON_ROLE_CLASSIFICATION"
    ).fetchone()[0]
    if assessment_count != role_count:
        raise RuntimeError(
            "Player assessment population does not match role classification."
        )

    duplicates = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT season, player_id
            FROM RETENTION_PLAYER_ASSESSMENT
            GROUP BY season, player_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    if duplicates:
        raise RuntimeError(f"Duplicate player-season assessments: {duplicates}")

    invalid_coverage = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_PLAYER_ASSESSMENT
        WHERE batting_exposure_coverage_pct < 0
           OR batting_exposure_coverage_pct > 100
           OR bowling_exposure_coverage_pct < 0
           OR bowling_exposure_coverage_pct > 100
    """).fetchone()[0]
    if invalid_coverage:
        raise RuntimeError(f"Invalid exposure coverage values: {invalid_coverage}")

    invalid_alternatives = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_COMPARISON
        WHERE focal_player_id = alternative_player_id
           OR focal_player_team = alternative_player_team
           OR focal_player_team IS NULL
           OR alternative_player_team IS NULL
           OR focal_pvar IS NULL
           OR alternative_observed_pvar IS NULL
           OR focal_phase_exposure_balls <= 0
           OR alternative_phase_exposure_balls <= 0
           OR alternative_rank < 1
           OR alternative_rank > 5
    """).fetchone()[0]
    if invalid_alternatives:
        raise RuntimeError(
            f"Invalid alternative comparison rows: {invalid_alternatives}"
        )


    invalid_audit = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
        WHERE focal_player_id = alternative_player_id
           OR focal_player_team = alternative_player_team
           OR focal_player_team IS NULL
           OR alternative_player_team IS NULL
           OR focal_pvar IS NULL
           OR alternative_observed_pvar IS NULL
           OR focal_phase_exposure_balls <= 0
           OR alternative_phase_exposure_balls <= 0
           OR candidate_pool_size_before_threshold < candidate_pool_size_at_30
           OR candidate_pool_size_at_30 < candidate_pool_size_at_60
           OR meets_phase_exposure_30 <>
                (alternative_phase_exposure_balls >= 30)
           OR meets_phase_exposure_60 <>
                (alternative_phase_exposure_balls >= 60)
    """).fetchone()[0]
    if invalid_audit:
        raise RuntimeError(
            f"Invalid full candidate audit rows: {invalid_audit}"
        )

    missing_30_ball_candidates = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_COMPARISON
        WHERE alternative_phase_exposure_balls < 30
    """).fetchone()[0]
    if missing_30_ball_candidates:
        raise RuntimeError(
            f"30-ball phase-exposure violations: {missing_30_ball_candidates}"
        )

    audit_count = con.execute("""
        SELECT COUNT(*) FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
    """).fetchone()[0]
    shortlist_count = con.execute("""
        SELECT COUNT(*) FROM RETENTION_ALTERNATIVE_COMPARISON
    """).fetchone()[0]
    if shortlist_count > audit_count:
        raise RuntimeError("Shortlist exceeds full candidate audit population.")

    duplicate_comparisons = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT
                season, focal_player_id, alternative_player_id,
                metric, context_type, context_value,
                observed_striker_order_group
            FROM RETENTION_ALTERNATIVE_COMPARISON
            GROUP BY ALL
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    if duplicate_comparisons:
        raise RuntimeError(
            f"Duplicate alternative comparison keys: {duplicate_comparisons}"
        )

    invalid_metric_discipline = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_COMPARISON
        WHERE NOT (
            (discipline = 'Batting'
             AND metric = 'batting_runs_above_replacement')
            OR
            (discipline = 'Bowling'
             AND metric IN (
                'bowling_runs_saved_above_replacement',
                'bowling_additional_wickets_above_replacement'
             ))
        )
    """).fetchone()[0]
    if invalid_metric_discipline:
        raise RuntimeError(
            f"Metric/discipline mismatches: {invalid_metric_discipline}"
        )

    same_role_violations = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_COMPARISON x
        JOIN PLAYER_SEASON_ROLE_CLASSIFICATION f
          ON x.season = f.season AND x.focal_player_id = f.player_id
        JOIN PLAYER_SEASON_ROLE_CLASSIFICATION a
          ON x.season = a.season AND x.alternative_player_id = a.player_id
        WHERE f.player_role <> a.player_role
    """).fetchone()[0]
    if same_role_violations:
        raise RuntimeError(
            f"Participation-role mismatches: {same_role_violations}"
        )

    batting_position_violations = con.execute("""
        SELECT COUNT(*)
        FROM RETENTION_ALTERNATIVE_COMPARISON
        WHERE discipline = 'Batting'
          AND (
              observed_striker_order_group IS NULL
              OR focal_position_balls < 30
              OR alternative_position_balls < 30
          )
    """).fetchone()[0]
    if batting_position_violations:
        raise RuntimeError(
            f"Batting-position eligibility violations: {batting_position_violations}"
        )

    print("PASS: Player population reconciled.")
    print("PASS: No duplicate player-season assessments.")
    print("PASS: Exposure coverage within 0-100%.")
    print("PASS: Alternative comparisons use valid independent PVAR metrics.")
    print("PASS: No same-team, unknown-team or self alternatives.")
    print("PASS: Participation roles match.")
    print("PASS: Batting alternatives meet the 30-ball position threshold.")
    print("PASS: All alternatives match the exact phase and metric.")
    print("PASS: Full candidate pool retained before top-five ranking.")
    print("PASS: Shortlist candidates meet the 30-ball phase-exposure rule.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found: {DB_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    try:
        validate_source_tables(con)

        print("Building context-level assessment...")
        build_context_assessment(con)

        print("Building exposure coverage...")
        build_coverage_table(con)

        print("Building player-level assessment...")
        build_player_assessment(con)

        print("Building batting-position exposure...")
        build_position_exposure(con)

        print("Building full alternative candidate audit...")
        build_candidate_audit(con)

        print("Building 30-ball-filtered replacement shortlist...")
        build_alternative_comparison(con)

        print("Building diagnostics...")
        build_diagnostics(con)

        print("Validating outputs...")
        validate_outputs(con)

        output_tables = [
            "RETENTION_PLAYER_ASSESSMENT",
            "RETENTION_CONTEXT_ASSESSMENT",
            "RETENTION_ALTERNATIVE_CANDIDATE_AUDIT",
            "RETENTION_ALTERNATIVE_COMPARISON",
            "RETENTION_DIAGNOSTICS",
        ]

        print("\nExporting CSV files...")
        for table_name in output_tables:
            export_table(con, table_name)

        print("\nPASS: Retention decision engine completed.")
        for table_name in output_tables:
            count = con.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]
            print(f"{table_name}: {count:,} rows")

        print("\nFull candidate audit rows by discipline, metric and phase:")
        audit_rows = con.execute("""
            SELECT
                discipline, metric, context_value,
                COUNT(*) AS candidate_pairs,
                COUNT(DISTINCT focal_player_id) AS focal_players,
                COUNT(*) FILTER (WHERE meets_phase_exposure_30)
                    AS candidate_pairs_at_30,
                COUNT(*) FILTER (WHERE meets_phase_exposure_60)
                    AS candidate_pairs_at_60
            FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
            GROUP BY discipline, metric, context_value
            ORDER BY discipline, metric, context_value
        """).fetchall()
        for row in audit_rows:
            print(row)

        print("\nShortlist rows by discipline, metric and phase:")
        rows = con.execute("""
            SELECT
                discipline, metric, context_value,
                COUNT(*) AS rows,
                COUNT(DISTINCT focal_player_id) AS focal_players,
                MAX(eligible_alternative_count) AS max_pool_size
            FROM RETENTION_ALTERNATIVE_COMPARISON
            GROUP BY discipline, metric, context_value
            ORDER BY discipline, metric, context_value
        """).fetchall()
        for row in rows:
            print(row)

        print(f"\nExports: {OUTPUT_DIR}")

    finally:
        con.close()


if __name__ == "__main__":
    main()

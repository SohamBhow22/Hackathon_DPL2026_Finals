
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "dpl.duckdb"

con = duckdb.connect(str(DB_PATH))

try:
    print("Building projection sensitivity rankings...")

    con.execute("""
        CREATE OR REPLACE TABLE RETENTION_PROJECTION_SENSITIVITY AS

        WITH eligible AS (
            SELECT *
            FROM RETENTION_ALTERNATIVE_CANDIDATE_AUDIT
            WHERE meets_phase_exposure_30 = TRUE
              AND alternative_phase_exposure_balls > 0
              AND focal_phase_exposure_balls > 0
              AND alternative_observed_pvar IS NOT NULL
        ),

        scenarios AS (
            -- Current method: use the existing uncapped projection.
            SELECT
                *,
                'uncapped_projection' AS projection_method,
                alternative_projected_pvar AS sensitivity_pvar
            FROM eligible

            UNION ALL

            -- No exposure scaling.
            SELECT
                *,
                'observed_pvar' AS projection_method,
                alternative_observed_pvar AS sensitivity_pvar
            FROM eligible

            UNION ALL

            -- Cap upward exposure scaling at 2x.
            SELECT
                *,
                'capped_2x' AS projection_method,
                alternative_observed_pvar
                    * LEAST(
                        focal_phase_exposure_balls
                        / alternative_phase_exposure_balls,
                        2.0
                    ) AS sensitivity_pvar
            FROM eligible

            UNION ALL

            -- Cap upward exposure scaling at 3x.
            SELECT
                *,
                'capped_3x' AS projection_method,
                alternative_observed_pvar
                    * LEAST(
                        focal_phase_exposure_balls
                        / alternative_phase_exposure_balls,
                        3.0
                    ) AS sensitivity_pvar
            FROM eligible
        ),

        ranked AS (
            SELECT
                *,
                focal_phase_exposure_balls
                    / alternative_phase_exposure_balls
                    AS raw_exposure_multiplier,

                sensitivity_pvar
                    / NULLIF(alternative_observed_pvar, 0)
                    AS effective_multiplier,

                ROW_NUMBER() OVER (
                    PARTITION BY
                        season,
                        discipline,
                        metric,
                        context_type,
                        context_value,
                        player_role,
                        focal_player_id,
                        observed_striker_order_group,
                        projection_method
                    ORDER BY
                        sensitivity_pvar DESC,
                        alternative_player_id
                ) AS sensitivity_rank,

                COUNT(*) OVER (
                    PARTITION BY
                        season,
                        discipline,
                        metric,
                        context_type,
                        context_value,
                        player_role,
                        focal_player_id,
                        observed_striker_order_group,
                        projection_method
                ) AS eligible_candidate_count

            FROM scenarios
        )

        SELECT *
        FROM ranked;
    """)

    print("Building ranking stability summary...")

    con.execute("""
        CREATE OR REPLACE TABLE RETENTION_PROJECTION_SENSITIVITY_SUMMARY AS

        WITH group_methods AS (
            SELECT
                season,
                discipline,
                metric,
                context_value,
                player_role,
                focal_player_id,
                observed_striker_order_group,
                projection_method,
                MAX(eligible_candidate_count) AS candidate_count,
                COUNT(*) FILTER (
                    WHERE sensitivity_rank <= 3
                ) AS top_three_count
            FROM RETENTION_PROJECTION_SENSITIVITY
            GROUP BY ALL
        ),

        top_one AS (
            SELECT
                season,
                discipline,
                metric,
                context_value,
                player_role,
                focal_player_id,
                observed_striker_order_group,
                projection_method,
                alternative_player_id AS top_one_player_id
            FROM RETENTION_PROJECTION_SENSITIVITY
            WHERE sensitivity_rank = 1
        ),

        top_three_overlap AS (
            SELECT
                m.season,
                m.discipline,
                m.metric,
                m.context_value,
                m.player_role,
                m.focal_player_id,
                m.observed_striker_order_group,
                m.projection_method,

                COUNT(DISTINCT m.alternative_player_id)
                    AS shared_top_three_candidates

            FROM RETENTION_PROJECTION_SENSITIVITY m

            INNER JOIN RETENTION_PROJECTION_SENSITIVITY u
                ON m.season = u.season
               AND m.discipline = u.discipline
               AND m.metric = u.metric
               AND m.context_value = u.context_value
               AND m.player_role = u.player_role
               AND m.focal_player_id = u.focal_player_id
               AND m.observed_striker_order_group
                    IS NOT DISTINCT FROM
                    u.observed_striker_order_group
               AND m.alternative_player_id = u.alternative_player_id
               AND u.projection_method = 'uncapped_projection'
               AND u.sensitivity_rank <= 3

            WHERE m.sensitivity_rank <= 3
            GROUP BY ALL
        )

        SELECT
            g.season,
            g.discipline,
            g.metric,
            g.context_value,
            g.player_role,
            g.projection_method,

            COUNT(*) AS focal_contexts,

            SUM(g.candidate_count) AS candidate_pairs,

            AVG(g.candidate_count)
                AS mean_candidates_per_focal_context,

            AVG(g.top_three_count)
                AS mean_top_three_count,

            AVG(
                COALESCE(o.shared_top_three_candidates, 0)
            ) AS mean_shared_top_three_vs_uncapped,

            AVG(
                COALESCE(o.shared_top_three_candidates, 0)
                / NULLIF(
                    LEAST(
                        g.top_three_count,
                        u.top_three_count
                    ),
                    0
                )
            ) AS mean_top_three_overlap_rate,

            AVG(
                CASE
                    WHEN t.top_one_player_id = ut.top_one_player_id
                    THEN 1.0
                    ELSE 0.0
                END
            ) AS top_one_agreement_rate,

            AVG(
                CASE
                    WHEN COALESCE(
                        o.shared_top_three_candidates, 0
                    ) = g.top_three_count
                     AND g.top_three_count = u.top_three_count
                    THEN 1.0
                    ELSE 0.0
                END
            ) AS exact_top_three_agreement_rate

        FROM group_methods g

        LEFT JOIN top_three_overlap o
            ON g.season = o.season
           AND g.discipline = o.discipline
           AND g.metric = o.metric
           AND g.context_value = o.context_value
           AND g.player_role = o.player_role
           AND g.focal_player_id = o.focal_player_id
           AND g.projection_method = o.projection_method
           AND g.observed_striker_order_group
                IS NOT DISTINCT FROM
                o.observed_striker_order_group

        LEFT JOIN group_methods u
            ON g.season = u.season
           AND g.discipline = u.discipline
           AND g.metric = u.metric
           AND g.context_value = u.context_value
           AND g.player_role = u.player_role
           AND g.focal_player_id = u.focal_player_id
           AND g.observed_striker_order_group
                IS NOT DISTINCT FROM
                u.observed_striker_order_group
           AND u.projection_method = 'uncapped_projection'

        LEFT JOIN top_one t
            ON g.season = t.season
           AND g.discipline = t.discipline
           AND g.metric = t.metric
           AND g.context_value = t.context_value
           AND g.player_role = t.player_role
           AND g.focal_player_id = t.focal_player_id
           AND g.observed_striker_order_group
                IS NOT DISTINCT FROM
                t.observed_striker_order_group
           AND g.projection_method = t.projection_method

        LEFT JOIN top_one ut
            ON g.season = ut.season
           AND g.discipline = ut.discipline
           AND g.metric = ut.metric
           AND g.context_value = ut.context_value
           AND g.player_role = ut.player_role
           AND g.focal_player_id = ut.focal_player_id
           AND g.observed_striker_order_group
                IS NOT DISTINCT FROM
                ut.observed_striker_order_group
           AND ut.projection_method = 'uncapped_projection'

        GROUP BY ALL;
    """)

    print("\nPASS: Projection sensitivity analysis completed.")

    print("\nRanking summary:")
    print(con.execute("""
        SELECT
            discipline,
            metric,
            projection_method,
            SUM(focal_contexts) AS focal_contexts,
            ROUND(AVG(top_one_agreement_rate) * 100, 2)
                AS top_one_agreement_pct,
            ROUND(AVG(mean_top_three_overlap_rate) * 100, 2)
                AS mean_top_three_overlap_pct,
            ROUND(AVG(exact_top_three_agreement_rate) * 100, 2)
                AS exact_top_three_agreement_pct
        FROM RETENTION_PROJECTION_SENSITIVITY_SUMMARY
        GROUP BY ALL
        ORDER BY discipline, metric, projection_method
    """).df().to_string(index=False))

    print("\nMost sensitive focal-player contexts:")

    sensitive_contexts = con.execute("""
        WITH top_candidates AS (
            SELECT
                season,
                discipline,
                metric,
                context_value,
                player_role,
                focal_player_id,
                focal_player_name,
                observed_striker_order_group,
                projection_method,
                alternative_player_id,
                alternative_player_name,
                sensitivity_rank
            FROM RETENTION_PROJECTION_SENSITIVITY
            WHERE sensitivity_rank <= 3
        ),

        method_top_one AS (
            SELECT
                season,
                discipline,
                metric,
                context_value,
                player_role,
                focal_player_id,
                observed_striker_order_group,
                projection_method,
                MAX(
                    CASE WHEN sensitivity_rank = 1
                         THEN alternative_player_id END
                ) AS top_one_player_id
            FROM top_candidates
            GROUP BY ALL
        ),

        comparisons AS (
            SELECT
                m.season,
                m.discipline,
                m.metric,
                m.context_value,
                m.player_role,
                m.focal_player_id,
                m.observed_striker_order_group,
                m.projection_method,

                COUNT(DISTINCT m.alternative_player_id)
                    AS shared_top_three_candidates

            FROM top_candidates m

            INNER JOIN top_candidates u
                ON m.season = u.season
               AND m.discipline = u.discipline
               AND m.metric = u.metric
               AND m.context_value = u.context_value
               AND m.player_role = u.player_role
               AND m.focal_player_id = u.focal_player_id
               AND m.observed_striker_order_group
                    IS NOT DISTINCT FROM
                    u.observed_striker_order_group
               AND m.alternative_player_id = u.alternative_player_id
               AND u.projection_method = 'uncapped_projection'

            GROUP BY ALL
        )

        SELECT
            c.season,
            c.discipline,
            c.metric,
            c.context_value,
            c.focal_player_id,
            c.projection_method,

            c.shared_top_three_candidates,

            CASE
                WHEN m.top_one_player_id = u.top_one_player_id
                THEN TRUE
                ELSE FALSE
            END AS top_one_unchanged

        FROM comparisons c

        INNER JOIN method_top_one m
            ON c.season = m.season
           AND c.discipline = m.discipline
           AND c.metric = m.metric
           AND c.context_value = m.context_value
           AND c.player_role = m.player_role
           AND c.focal_player_id = m.focal_player_id
           AND c.observed_striker_order_group
                IS NOT DISTINCT FROM
                m.observed_striker_order_group
           AND c.projection_method = m.projection_method

        INNER JOIN method_top_one u
            ON c.season = u.season
           AND c.discipline = u.discipline
           AND c.metric = u.metric
           AND c.context_value = u.context_value
           AND c.player_role = u.player_role
           AND c.focal_player_id = u.focal_player_id
           AND c.observed_striker_order_group
                IS NOT DISTINCT FROM
                u.observed_striker_order_group
           AND u.projection_method = 'uncapped_projection'

        WHERE c.projection_method IN ('capped_2x', 'capped_3x')

        ORDER BY
            c.shared_top_three_candidates,
            top_one_unchanged,
            c.discipline,
            c.metric

        LIMIT 30
    """).df()

    print(sensitive_contexts.to_string(index=False))

    print("\nDetail table rows:",
          con.execute("""
              SELECT COUNT(*)
              FROM RETENTION_PROJECTION_SENSITIVITY
          """).fetchone()[0])

    print("Summary table rows:",
          con.execute("""
              SELECT COUNT(*)
              FROM RETENTION_PROJECTION_SENSITIVITY_SUMMARY
          """).fetchone()[0])

finally:
    con.close()

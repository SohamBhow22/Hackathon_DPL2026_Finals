
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_FILE = PROJECT_ROOT / "data" / "dpl.duckdb"

SOURCE_TABLE = "SCORING_IPL_DELIVERIES"


def profile_match_integrity():

    con = duckdb.connect(str(DATABASE_FILE))

    try:

        print("=" * 85)
        print("MATCH AND INNINGS INTEGRITY PROFILING")
        print("=" * 85)

        # ----------------------------------------------------
        # 1. Overall match and innings structure
        # ----------------------------------------------------

        overall = con.execute(f"""
            SELECT

                COUNT(DISTINCT p_match) AS total_matches,

                COUNT(DISTINCT (p_match, inns))
                    AS total_innings,

                COUNT(DISTINCT year) AS seasons,

                MIN(date) AS first_match_date,

                MAX(date) AS last_match_date

            FROM {SOURCE_TABLE}
        """).df()

        print("\n1. DATASET OVERVIEW")
        print("-" * 85)
        print(overall.to_string(index=False))

        # ----------------------------------------------------
        # 2. Match-level innings representation
        # ----------------------------------------------------

        match_structure = con.execute(f"""
            SELECT

                p_match,

                COUNT(DISTINCT inns) AS represented_innings,

                STRING_AGG(
                    DISTINCT CAST(inns AS VARCHAR),
                    ', '
                    ORDER BY CAST(inns AS VARCHAR)
                ) AS innings_numbers,

                COUNT(DISTINCT team_bat) AS batting_teams,

                COUNT(DISTINCT year) AS seasons,

                COUNT(DISTINCT date) AS match_dates,

                COUNT(DISTINCT ground) AS grounds,

                COUNT(DISTINCT NULLIF(TRIM(winner), ''))
                    FILTER (WHERE winner IS NOT NULL
                              AND TRIM(winner) <> '-')
                    AS recorded_winner_count

            FROM {SOURCE_TABLE}

            GROUP BY p_match

            ORDER BY p_match
        """).df()

        print("\n2. MATCH INNINGS STRUCTURE")
        print("-" * 85)

        print(
            match_structure[
                "represented_innings"
            ].value_counts().sort_index().to_string()
        )

        incomplete_matches = match_structure[
            match_structure["represented_innings"] != 2
        ]

        print("\nMatches without exactly two represented innings:")

        if incomplete_matches.empty:
            print("None")
        else:
            print(incomplete_matches.to_string(index=False))

        # ----------------------------------------------------
        # 3. Innings-level summary
        # ----------------------------------------------------

        innings_summary = con.execute(f"""
            SELECT

                p_match,
                inns,

                MIN(year) AS season,
                MIN(date) AS match_date,

                MIN(team_bat) AS batting_team,
                MIN(team_bowl) AS bowling_team,

                COUNT(*) AS delivery_records,

                MIN(max_balls) AS minimum_max_balls,
                MAX(max_balls) AS maximum_max_balls,

                COUNT(DISTINCT max_balls)
                    AS distinct_max_balls_values,

                MIN(target) AS minimum_target,
                MAX(target) AS maximum_target,

                COUNT(DISTINCT target)
                    FILTER (WHERE target IS NOT NULL)
                    AS distinct_target_values,

                MAX(inns_runs) AS terminal_runs,
                MAX(inns_wkts) AS terminal_wickets,

                MAX(inns_balls) AS source_terminal_legal_balls,

                COUNT(*) FILTER (
                    WHERE is_legal_delivery
                ) AS reconstructed_legal_balls,

                COUNT(DISTINCT winner)
                    FILTER (
                        WHERE winner IS NOT NULL
                          AND TRIM(winner) <> '-'
                    ) AS recorded_winner_count

            FROM {SOURCE_TABLE}

            GROUP BY p_match, inns

            ORDER BY p_match, inns
        """).df()

        print("\n3. INNINGS-LEVEL SUMMARY")
        print("-" * 85)

        print(
            innings_summary[
                [
                    "p_match",
                    "inns",
                    "batting_team",
                    "delivery_records",
                    "minimum_max_balls",
                    "maximum_max_balls",
                    "terminal_runs",
                    "terminal_wickets",
                    "reconstructed_legal_balls"
                ]
            ].to_string(index=False)
        )

        # ----------------------------------------------------
        # 4. Changing innings limits
        # ----------------------------------------------------

        changing_limits = innings_summary[
            innings_summary["distinct_max_balls_values"] > 1
        ]

        zero_limits = innings_summary[
            innings_summary["minimum_max_balls"] == 0
        ]

        print("\n4. INNINGS WITH CHANGING MAX_BALLS")
        print("-" * 85)

        if changing_limits.empty:
            print("None")
        else:
            print(changing_limits.to_string(index=False))

        print("\nInnings containing max_balls = 0:")

        if zero_limits.empty:
            print("None")
        else:
            print(zero_limits.to_string(index=False))

        # ----------------------------------------------------
        # 5. Changing targets
        # ----------------------------------------------------

        changing_targets = innings_summary[
            innings_summary["distinct_target_values"] > 1
        ]

        print("\n5. INNINGS WITH CHANGING TARGET VALUES")
        print("-" * 85)

        if changing_targets.empty:
            print("None")
        else:
            print(changing_targets.to_string(index=False))

        # ----------------------------------------------------
        # 6. Matches without a recorded winner
        # ----------------------------------------------------

        missing_winners = con.execute(f"""
            SELECT

                p_match,

                MIN(year) AS season,
                MIN(date) AS match_date,

                STRING_AGG(
                    DISTINCT team_bat,
                    ' / '
                ) AS represented_teams,

                COUNT(DISTINCT inns) AS represented_innings,

                MIN(winner) AS winner_value

            FROM {SOURCE_TABLE}

            GROUP BY p_match

            HAVING COUNT(*) FILTER (
                WHERE winner IS NOT NULL
                  AND TRIM(winner) <> '-'
            ) = 0

            ORDER BY p_match
        """).df()

        print("\n6. MATCHES WITHOUT A RECORDED WINNER")
        print("-" * 85)

        if missing_winners.empty:
            print("None")
        else:
            print(missing_winners.to_string(index=False))

        # ----------------------------------------------------
        # 7. Innings terminal-state reconciliation
        # ----------------------------------------------------

        terminal_mismatches = innings_summary[
            innings_summary["source_terminal_legal_balls"]
            != innings_summary["reconstructed_legal_balls"]
        ]

        print("\n7. TERMINAL LEGAL-BALL RECONCILIATION")
        print("-" * 85)

        if terminal_mismatches.empty:
            print("All innings terminal legal-ball counts reconcile.")
        else:
            print(terminal_mismatches.to_string(index=False))

        # ----------------------------------------------------
        # 8. Team consistency within each innings
        # ----------------------------------------------------

        team_inconsistencies = con.execute(f"""
            SELECT

                p_match,
                inns,

                COUNT(DISTINCT team_bat) AS batting_team_count,
                COUNT(DISTINCT team_bowl) AS bowling_team_count

            FROM {SOURCE_TABLE}

            GROUP BY p_match, inns

            HAVING COUNT(DISTINCT team_bat) <> 1
                OR COUNT(DISTINCT team_bowl) <> 1

            ORDER BY p_match, inns
        """).df()

        print("\n8. TEAM CONSISTENCY WITHIN INNINGS")
        print("-" * 85)

        if team_inconsistencies.empty:
            print("PASS: Every innings has consistent batting and bowling teams.")
        else:
            print(team_inconsistencies.to_string(index=False))

        # ----------------------------------------------------
        # 9. Final counts
        # ----------------------------------------------------

        print("\n9. PROFILING SUMMARY")
        print("-" * 85)

        print(f"Total matches: {len(match_structure):,}")
        print(f"Total innings: {len(innings_summary):,}")
        print(
            f"Matches without exactly two represented innings: "
            f"{len(incomplete_matches):,}"
        )
        print(
            f"Innings with changing max_balls: "
            f"{len(changing_limits):,}"
        )
        print(
            f"Innings with changing target: "
            f"{len(changing_targets):,}"
        )
        print(
            f"Matches without a recorded winner: "
            f"{len(missing_winners):,}"
        )
        print(
            f"Team consistency failures: "
            f"{len(team_inconsistencies):,}"
        )

        print("\n" + "=" * 85)
        print("MATCH INTEGRITY PROFILING COMPLETED")
        print("=" * 85)

    finally:

        con.close()


if __name__ == "__main__":
    profile_match_integrity()

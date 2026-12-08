
from pathlib import Path

import pandas as pd


INPUT_DIR = Path("data/processed/empirical_shrinkage")
OUTPUT_DIR = Path("data/processed/shrinkage_diagnostics")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def summarise(df, grouping, weight, tau, name):

    result = (
        df.groupby(grouping, dropna=False)
        .agg(
            records=("player_id", "size"),
            players=("player_id", "nunique"),
            median_weight=(weight, "median"),
            mean_weight=(weight, "mean"),
            min_weight=(weight, "min"),
            max_weight=(weight, "max"),
            median_tau_squared=(tau, "median"),
        )
        .reset_index()
    )

    result.insert(0, "model", name)

    return result


def main():

    print("=" * 75)
    print("SHRINKAGE MODEL DIAGNOSTICS")
    print("=" * 75)

    batter_phase = pd.read_csv(
        INPUT_DIR / "batter_phase_shrinkage.csv"
    )

    batter_position = pd.read_csv(
        INPUT_DIR / "batter_position_shrinkage.csv"
    )

    bowler = pd.read_csv(
        INPUT_DIR / "bowler_phase_shrinkage.csv"
    )

    results = []

    results.append(
        summarise(
            batter_phase,
            ["season", "context_value"],
            "scoring_shrinkage_weight",
            "scoring_tau_squared",
            "Batter phase",
        )
    )

    results.append(
        summarise(
            batter_position,
            ["season", "context_value"],
            "scoring_shrinkage_weight",
            "scoring_tau_squared",
            "Batter position",
        )
    )

    results.append(
        summarise(
            bowler,
            ["season", "context_value"],
            "economy_shrinkage_weight",
            "economy_tau_squared",
            "Bowler economy",
        )
    )

    results.append(
        summarise(
            bowler,
            ["season", "context_value"],
            "wicket_shrinkage_weight",
            "wicket_tau_squared",
            "Bowler wickets",
        )
    )

    diagnostics = pd.concat(
        results,
        ignore_index=True,
    )

    diagnostics.to_csv(
        OUTPUT_DIR / "shrinkage_context_diagnostics.csv",
        index=False,
    )

    print("\nCONTEXT-LEVEL SHRINKAGE DIAGNOSTICS")

    print(
        diagnostics.round(4).to_string(index=False)
    )

    print("\nMISSING SHRINKAGE ESTIMATES")

    for name, df, weight in [
        ("Batter phase", batter_phase, "scoring_shrinkage_weight"),
        ("Batter position", batter_position, "scoring_shrinkage_weight"),
        ("Bowler economy", bowler, "economy_shrinkage_weight"),
        ("Bowler wickets", bowler, "wicket_shrinkage_weight"),
    ]:

        print(
            f"{name}: "
            f"{df[weight].isna().sum()} / {len(df)}"
        )

    print("\nEXPORTED FILE")
    print(
        OUTPUT_DIR / "shrinkage_context_diagnostics.csv"
    )

    print("\nPASS: Shrinkage diagnostics completed.")


if __name__ == "__main__":
    main()

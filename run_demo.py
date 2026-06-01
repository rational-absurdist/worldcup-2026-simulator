"""
run_demo.py — End-to-end smoke test of the simulator.

Runs a moderate number of trials, builds the aggregation tables, and prints
the headline numbers plus exports the Sankey HTML.
"""

import time
import pandas as pd

from data import TournamentConfig
from simulate import (
    run_monte_carlo,
    build_outcome_matrix,
    build_round_reached_matrix,
    summarize_top_teams,
)
from viz import build_team_round_sankey, build_group_advancement_chart


def main():
    # Use a fixed seed so this demo run is reproducible.
    config = TournamentConfig(n_simulations=10000, random_seed=20260520)

    print(f"Running {config.n_simulations:,} tournament simulations...")
    t0 = time.time()
    results = run_monte_carlo(config)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({elapsed*1000/config.n_simulations:.2f}ms per sim)\n")

    # Build the aggregation matrices.
    elim_matrix = build_outcome_matrix(results)
    reach_matrix = build_round_reached_matrix(results)

    # ---- Headline output: top contenders ----
    print("=" * 80)
    print("TOP 16 BY CHAMPION PROBABILITY")
    print("=" * 80)
    summary = summarize_top_teams(reach_matrix, top_n=16)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(summary.to_string())
    print()

    # ---- Group-stage advancement probabilities ----
    print("=" * 80)
    print("PROBABILITY OF ADVANCING FROM GROUP (REACHING R32)")
    print("=" * 80)
    from data import GROUPS
    for group_letter, teams in GROUPS.items():
        print(f"\nGroup {group_letter}:")
        for team in teams:
            p_advance = reach_matrix.loc[team, "Round of 32"] * 100
            print(f"  {team:30s}  {p_advance:5.1f}%")

    # ---- Export Sankey to HTML ----
    sankey_fig = build_team_round_sankey(reach_matrix, top_n_teams=16)
    sankey_fig.write_html("/home/claude/wc2026/sankey.html",
                           include_plotlyjs="cdn")
    print("\nSankey diagram exported to /home/claude/wc2026/sankey.html")

    advance_fig = build_group_advancement_chart(reach_matrix)
    advance_fig.write_html("/home/claude/wc2026/group_advancement.html",
                            include_plotlyjs="cdn")
    print("Group advancement chart exported to "
          "/home/claude/wc2026/group_advancement.html")

    # Also save the reach matrix to CSV for downstream use.
    reach_matrix.to_csv("/home/claude/wc2026/reach_matrix.csv")
    print("Reach matrix saved to /home/claude/wc2026/reach_matrix.csv")


if __name__ == "__main__":
    main()

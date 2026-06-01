"""
simulate.py — Monte Carlo driver and result aggregation.

This module runs the tournament simulator many thousands of times and
aggregates the results into the probability tables we actually want to look
at: champion probabilities, finalist probabilities, the full team-by-round
matrix used for the Sankey diagram, and per-team distributions across all
seven possible outcomes (group exit through champion).

The aggregation logic is deliberately separated from the simulation engine.
This separation matters because aggregations are cheap to recompute from
stored simulation results, but simulations themselves are the expensive
operation. Storing the raw per-trial outcomes means we can produce multiple
views — Sankey, table, conditional probabilities like "P(Argentina meets
Brazil in the semi-final)" — without re-running the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List

from data import ELO_RATINGS, GROUPS, TournamentConfig
from tournament import simulate_tournament, SimulationResult, OUTCOME_LABELS


def run_monte_carlo(config: TournamentConfig) -> List[SimulationResult]:
    """
    Run the full Monte Carlo simulation.

    Each trial is a complete tournament from opening match to final. Trials
    are independent, so this loop is embarrassingly parallel — in production
    you'd use multiprocessing.Pool, but for 10K trials at a few milliseconds
    each, serial execution is fine.

    Parameters
    ----------
    config : TournamentConfig
        Simulation parameters including number of trials and random seed.

    Returns
    -------
    list of SimulationResult
        One entry per trial. Length equals config.n_simulations.
    """
    # Seed the master random generator. If seed is None, numpy uses fresh
    # entropy and runs differ each time. With a fixed seed, runs are
    # bit-for-bit reproducible.
    rng = np.random.default_rng(config.random_seed)

    results = []
    for _ in range(config.n_simulations):
        results.append(simulate_tournament(config, rng))
    return results


# ---------------------------------------------------------------------------
# Aggregation: turn many SimulationResults into probability tables
# ---------------------------------------------------------------------------
# The fundamental aggregation is a team x outcome matrix: for each team, what
# fraction of simulations had them reach each round? This matrix is the basis
# of everything else — Sankey, summary tables, the headline probabilities for
# group winners, finalists, and champions.

def build_outcome_matrix(results: List[SimulationResult]) -> pd.DataFrame:
    """
    Build the team-by-outcome probability matrix.

    Each row is a team. Each column is one of the seven possible outcomes
    (group exit, R32, R16, QF, SF, runner-up, champion). The value is the
    fraction of simulations in which that team had that exact outcome.

    The rows sum to 1 by construction (every team has exactly one outcome
    per simulation). The columns sum to the number of slots at that round
    (e.g., the "Champion" column sums to 1, "Round of 32" sums to 16 because
    16 teams lose in the R32 each tournament).
    """
    n_trials = len(results)

    # Initialize a dict-of-counters. We'll use pandas for the final formatting
    # but a plain dict is faster to populate inside the loop.
    counts: Dict[str, Dict[str, int]] = {}
    all_teams = list(ELO_RATINGS.keys())
    for team in all_teams:
        # Only include teams actually in the 2026 tournament.
        if any(team in g for g in GROUPS.values()):
            counts[team] = {label: 0 for label in OUTCOME_LABELS}

    for trial in results:
        for team, outcome in trial.team_outcomes.items():
            counts[team][outcome] += 1

    # Convert to probabilities and into a DataFrame.
    df = pd.DataFrame(counts).T  # teams as rows, outcomes as columns
    df = df[OUTCOME_LABELS]  # enforce column order
    df = df / n_trials
    return df


def build_round_reached_matrix(results: List[SimulationResult]) -> pd.DataFrame:
    """
    Build a "round reached" matrix that is more natural for Sankey diagrams.

    For the Sankey, we want to show P(team reaches round X), not P(team is
    eliminated in round X). A team that reaches the final has also "reached"
    the R32, R16, QF, and SF. So this matrix is the cumulative version of
    the elimination matrix.

    Rows: teams. Columns: rounds. Values: probability of reaching that round.
    """
    elim_matrix = build_outcome_matrix(results)

    # Probability of reaching each round = sum of probabilities of being
    # eliminated at that round or any subsequent round.
    rounds_in_order = ["Round of 32", "Round of 16", "Quarter-Final",
                       "Semi-Final", "Final", "Champion"]

    reach_matrix = pd.DataFrame(index=elim_matrix.index,
                                 columns=rounds_in_order, dtype=float)
    for round_name in rounds_in_order:
        # Index of this round in OUTCOME_LABELS, then sum all later columns.
        round_idx = OUTCOME_LABELS.index(round_name)
        # "Reaches R32" includes everyone except those eliminated in group
        # stage; "Reaches Final" includes only finalist + champion; etc.
        reach_matrix[round_name] = elim_matrix.iloc[:, round_idx:].sum(axis=1)

    return reach_matrix


def summarize_top_teams(reach_matrix: pd.DataFrame,
                         top_n: int = 16) -> pd.DataFrame:
    """
    Produce a readable summary table of the top-N teams by champion probability.

    The table shows P(reach round) for each significant round. This is the
    main "headline" output of the simulation, the kind of thing you'd put
    above a Sankey diagram in a report.
    """
    # Sort by champion probability descending.
    sorted_matrix = reach_matrix.sort_values("Champion", ascending=False)

    # Take the top N and format as percentages with one decimal place. We
    # keep the underlying values as floats and format at display time
    # downstream, but a string-formatted summary is convenient for printing.
    summary = sorted_matrix.head(top_n).copy()
    summary = (summary * 100).round(1)
    summary.columns = [f"P({c}) %" for c in summary.columns]
    return summary

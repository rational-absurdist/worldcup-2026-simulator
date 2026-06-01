"""
backtest.py — Empirical calibration of the match model against history.

The 2026 simulator's most important free parameter is `elo_per_goal`: the
constant that converts an Elo difference into an expected goal difference. In
the main build it was set to 250 by eyeballing the output against market odds.
This module replaces that guess with an empirically chosen value.

Method
------
We run the same match model (model.py — the thing being calibrated) over the
actual 2018 and 2022 World Cups, using real pre-tournament Elo ratings and the
real group draws. Because those tournaments used the classic 32-team format
(Group -> Round of 16 -> QF -> SF -> Final), this module implements that
bracket rather than importing the 48-team 2026 structure. The match model is
shared, so a value of `elo_per_goal` that predicts 2018/2022 well is the value
that should be used in the 2026 simulator.

For each candidate `elo_per_goal`, we simulate both tournaments many times,
producing a predicted probability distribution over exit rounds for every
team. We score those predictions against what actually happened using the
Ranked Probability Score (RPS) — the proper scoring rule for ordered
categorical outcomes, and the standard metric in football forecasting
(Constantinou & Fenton, 2012). Lower RPS is better. The `elo_per_goal` that
minimizes mean RPS across all 64 team-tournaments is the calibrated value.

A second, independent check is provided: `calibrate_against_elo_curve` tunes
`elo_per_goal` so the model's implied win/draw probabilities match the
established Elo win-expectancy formula. This needs no historical data and
cross-validates the empirical sweep from first principles.
"""

from __future__ import annotations

import numpy as np
from dataclasses import replace
from typing import Dict, List, Tuple

from data import TournamentConfig
from model import (
    sample_match_score, simulate_knockout_match,
    elo_to_lambdas, group_context, knockout_context, decisive_context,
    MatchContext,
)
import backtest_data as bt


# Ordered exit rounds for the classic 32-team format. RPS requires an order.
CLASSIC_ROUNDS = ["Group", "Round of 16", "Quarter-Final",
                  "Semi-Final", "Final", "Champion"]
_ROUND_INDEX = {r: i for i, r in enumerate(CLASSIC_ROUNDS)}


# ---------------------------------------------------------------------------
# A minimal classic-format tournament runner
# ---------------------------------------------------------------------------
# This deliberately mirrors the structure of tournament.py but for the
# 32-team format and without the 2026-specific third-place logic. It reuses
# the shared match model so the calibration transfers.

def _round_robin(teams: List[str]) -> List[Tuple[str, str]]:
    return [(teams[i], teams[j])
            for i in range(len(teams)) for j in range(i + 1, len(teams))]


def _standings_order(records: Dict[str, dict], elo: Dict[str, int]
                     ) -> List[str]:
    """Sort a group by points, goal difference, goals for, then Elo."""
    return sorted(
        records,
        key=lambda t: (-records[t]["pts"],
                       -(records[t]["gf"] - records[t]["ga"]),
                       -records[t]["gf"],
                       -elo[t]),
    )


def _simulate_classic(groups: Dict[str, List[str]], elo: Dict[str, int],
                      config: TournamentConfig,
                      rng: np.random.Generator) -> Dict[str, str]:
    """
    Run one classic 32-team tournament. Returns team -> exit round.

    The match model reads team strength from a config-local Elo table. We
    pass the historical ratings by temporarily overriding the module-level
    lookup the model uses; to keep this clean and side-effect-free, we instead
    inject Elo through a thin wrapper below.
    """
    # The shared model functions read ELO_RATINGS from data.py. For the
    # backtest we need them to read historical Elo instead. We achieve this by
    # patching the model's lookup for the duration of this call via a context
    # manager would be cleaner, but the simplest robust approach is to make a
    # local scoring function that mirrors the model's math using the injected
    # table. Since the calibration target is purely elo_per_goal, we compute
    # lambdas directly here from the historical Elo and hand them to the same
    # Dixon-Coles sampler logic.
    #
    # To avoid duplicating the sampler, we temporarily set the model's Elo
    # table. This is safe because the backtest is single-threaded.
    import model as _model
    import data as _data
    saved = _data.ELO_RATINGS
    # Build a combined table so any name lookups resolve.
    _data.ELO_RATINGS = dict(saved)
    _data.ELO_RATINGS.update(elo)
    _model.ELO_RATINGS = _data.ELO_RATINGS
    try:
        outcomes: Dict[str, str] = {}

        # --- Group stage ---
        winners, runners = [], []
        for grp, teams in groups.items():
            rec = {t: {"pts": 0, "gf": 0, "ga": 0} for t in teams}
            for a, b in _round_robin(teams):
                ga, gb = sample_match_score(a, b, group_context(), config, rng)
                rec[a]["gf"] += ga; rec[a]["ga"] += gb
                rec[b]["gf"] += gb; rec[b]["ga"] += ga
                if ga > gb:
                    rec[a]["pts"] += 3
                elif gb > ga:
                    rec[b]["pts"] += 3
                else:
                    rec[a]["pts"] += 1; rec[b]["pts"] += 1
            order = _standings_order(rec, _data.ELO_RATINGS)
            winners.append((grp, order[0]))
            runners.append((grp, order[1]))
            for t in order[2:]:
                outcomes[t] = "Group"

        win = {g: t for g, t in winners}
        run = {g: t for g, t in runners}

        # --- Round of 16: classic crossover 1A-2B, 1C-2D, ... ---
        r16 = [
            (win["A"], run["B"]), (win["C"], run["D"]),
            (win["E"], run["F"]), (win["G"], run["H"]),
            (win["B"], run["A"]), (win["D"], run["C"]),
            (win["F"], run["E"]), (win["H"], run["G"]),
        ]
        qf_teams = _knockout_round(r16, "Round of 16", outcomes,
                                   knockout_context, config, rng)

        # --- Quarter-finals ---
        qf = [(qf_teams[i], qf_teams[i + 1]) for i in range(0, 8, 2)]
        sf_teams = _knockout_round(qf, "Quarter-Final", outcomes,
                                   knockout_context, config, rng)

        # --- Semi-finals (decisive context) ---
        sf = [(sf_teams[i], sf_teams[i + 1]) for i in range(0, 4, 2)]
        final_teams = _knockout_round(sf, "Semi-Final", outcomes,
                                      decisive_context, config, rng)

        # --- Final ---
        champ = simulate_knockout_match(final_teams[0], final_teams[1],
                                        decisive_context(), config, rng)
        runner = final_teams[1] if champ == final_teams[0] else final_teams[0]
        outcomes[runner] = "Final"
        outcomes[champ] = "Champion"
        return outcomes
    finally:
        # Always restore the global table, even if something throws.
        _data.ELO_RATINGS = saved
        _model.ELO_RATINGS = saved


def _knockout_round(matches, loser_label, outcomes, ctx_factory,
                    config, rng) -> List[str]:
    """Play a knockout round; record losers; return winners in order."""
    winners = []
    for a, b in matches:
        w = simulate_knockout_match(a, b, ctx_factory(), config, rng)
        winners.append(w)
        outcomes[b if w == a else a] = loser_label
    return winners


# ---------------------------------------------------------------------------
# Ranked Probability Score
# ---------------------------------------------------------------------------

def _rps(pred_probs: Dict[str, float], actual: str) -> float:
    """
    Ranked Probability Score for one team's ordered exit-round prediction.

    pred_probs maps each round in CLASSIC_ROUNDS to a probability (summing to
    1). actual is the realized exit round. RPS sums the squared differences of
    cumulative distributions across the ordered categories, normalized by
    (n_categories - 1). Lower is better; 0 is a perfect deterministic hit.
    """
    n = len(CLASSIC_ROUNDS)
    cum_pred = 0.0
    cum_act = 0.0
    total = 0.0
    actual_idx = _ROUND_INDEX[actual]
    for i, r in enumerate(CLASSIC_ROUNDS):
        cum_pred += pred_probs.get(r, 0.0)
        cum_act += 1.0 if i == actual_idx else 0.0
        total += (cum_pred - cum_act) ** 2
    return total / (n - 1)


def _predict_distribution(groups, elo, config, n_sims, seed) -> Dict[str, Dict[str, float]]:
    """Run n_sims classic tournaments; return team -> {round: probability}."""
    rng = np.random.default_rng(seed)
    counts: Dict[str, Dict[str, int]] = {
        t: {r: 0 for r in CLASSIC_ROUNDS}
        for grp in groups.values() for t in grp
    }
    for _ in range(n_sims):
        out = _simulate_classic(groups, elo, config, rng)
        for t, r in out.items():
            counts[t][r] += 1
    return {t: {r: c / n_sims for r, c in rc.items()}
            for t, rc in counts.items()}


def mean_rps_for_config(config: TournamentConfig, n_sims: int = 4000,
                        seed: int = 12345) -> float:
    """Mean RPS across both tournaments and all 64 team-tournaments."""
    scores = []
    for groups, elo, results in [
        (bt.GROUPS_2018, bt.ELO_2018, bt.RESULTS_2018),
        (bt.GROUPS_2022, bt.ELO_2022, bt.RESULTS_2022),
    ]:
        pred = _predict_distribution(groups, elo, config, n_sims, seed)
        for team, dist in pred.items():
            scores.append(_rps(dist, results[team]))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# The empirical sweep
# ---------------------------------------------------------------------------

def sweep_elo_per_goal(values=None, n_sims: int = 4000,
                       seed: int = 12345) -> List[Tuple[float, float]]:
    """
    Evaluate mean RPS across a grid of elo_per_goal values.

    Returns a list of (elo_per_goal, mean_rps) sorted by elo_per_goal. The
    minimizing value is the empirically calibrated parameter.
    """
    if values is None:
        values = list(range(150, 401, 25))
    out = []
    for v in values:
        cfg = TournamentConfig(elo_per_goal=float(v), random_seed=seed)
        score = mean_rps_for_config(cfg, n_sims=n_sims, seed=seed)
        out.append((float(v), score))
    return out


# ---------------------------------------------------------------------------
# Independent cross-check: calibrate against the Elo win-expectancy curve
# ---------------------------------------------------------------------------
# The Elo system defines its own win-expectancy formula, validated against a
# century of results: We = 1 / (1 + 10^(-dr/400)), where dr is the Elo
# difference. Our Poisson model implies its own (win + 0.5*draw) probability
# for any Elo gap. Choosing elo_per_goal so these agree is a first-principles
# calibration that uses no tournament data at all. If it lands near the
# empirical sweep's optimum, that's strong convergent evidence.

def _model_expected_result(elo_diff: float, config: TournamentConfig,
                           n: int = 40000) -> float:
    """
    Monte Carlo estimate of (P(A win) + 0.5 P(draw)) for a given Elo gap.

    This is the model's analogue of the Elo "expected result" — the quantity
    the Elo formula predicts directly.
    """
    # Build a one-off matchup with the given Elo difference centered on a
    # neutral baseline. We inject a tiny synthetic table.
    import model as _model, data as _data
    saved = _data.ELO_RATINGS
    _data.ELO_RATINGS = {"A": 1800 + elo_diff / 2, "B": 1800 - elo_diff / 2}
    _model.ELO_RATINGS = _data.ELO_RATINGS
    try:
        rng = np.random.default_rng(999)
        wins = draws = 0
        for _ in range(n):
            ga, gb = sample_match_score("A", "B", group_context(), config, rng)
            if ga > gb:
                wins += 1
            elif ga == gb:
                draws += 1
        return (wins + 0.5 * draws) / n
    finally:
        _data.ELO_RATINGS = saved
        _model.ELO_RATINGS = saved


def calibrate_against_elo_curve(values=None) -> List[Tuple[float, float]]:
    """
    For each elo_per_goal, measure mean abs error between the model's expected
    result and the Elo formula across a range of Elo gaps. Returns
    (elo_per_goal, mean_abs_error) list. Minimizer is the best-fitting value.
    """
    if values is None:
        values = list(range(150, 401, 25))
    gaps = [0, 50, 100, 150, 200, 250, 300, 400, 500]
    elo_expected = {g: 1.0 / (1.0 + 10 ** (-g / 400.0)) for g in gaps}
    out = []
    for v in values:
        cfg = TournamentConfig(elo_per_goal=float(v))
        errs = [abs(_model_expected_result(g, cfg) - elo_expected[g])
                for g in gaps]
        out.append((float(v), float(np.mean(errs))))
    return out


if __name__ == "__main__":
    print("=" * 70)
    print("EMPIRICAL CALIBRATION — RPS over 2018 & 2022 World Cups")
    print("=" * 70)
    print("Lower RPS = better-calibrated predictions.\n")
    print(f"{'elo_per_goal':>14} | {'mean RPS':>10}")
    print("-" * 30)
    emp = sweep_elo_per_goal(n_sims=4000)
    for v, s in emp:
        print(f"{v:>14.0f} | {s:>10.5f}")
    best_emp = min(emp, key=lambda x: x[1])
    print(f"\n-> Empirical optimum: elo_per_goal = {best_emp[0]:.0f} "
          f"(RPS {best_emp[1]:.5f})")

    print("\n" + "=" * 70)
    print("INDEPENDENT CHECK — fit to the Elo win-expectancy curve")
    print("=" * 70)
    print("Lower mean abs error = closer to the established Elo formula.\n")
    print(f"{'elo_per_goal':>14} | {'mean |err|':>10}")
    print("-" * 30)
    curve = calibrate_against_elo_curve()
    for v, s in curve:
        print(f"{v:>14.0f} | {s:>10.5f}")
    best_curve = min(curve, key=lambda x: x[1])
    print(f"\n-> Curve-fit optimum: elo_per_goal = {best_curve[0]:.0f} "
          f"(error {best_curve[1]:.5f})")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print(f"Empirical (tournament backtest): {best_emp[0]:.0f}")
    print(f"First-principles (Elo curve):    {best_curve[0]:.0f}")

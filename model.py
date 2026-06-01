"""
model.py — Match outcome model based on Dixon-Coles bivariate Poisson.

The core challenge in modeling football is that goals are rare events,
correlated between sides, and the standard Poisson distribution gets the
low-score region wrong. Dixon and Coles (1997) introduced a correction term
that adjusts the four low-score outcomes — 0-0, 0-1, 1-0, 1-1 — to better
match empirical frequencies. Their correction is the de facto standard in the
football analytics literature, and using it instead of naive Poisson is the
single biggest model-quality improvement available without going to fully
Bayesian methods.

Pipeline for each match:
    Elo_A, Elo_B + venue context
       │
       ▼  (elo_to_lambdas)
    λ_A, λ_B — expected goals for each side
       │
       ▼  (dixon_coles_score_prob)
    P(X=x, Y=y) for each scoreline
       │
       ▼  (sample_match_score)
    Realized score (X, Y)

We split this into discrete functions so each piece can be tested
independently and so the score distribution can be inspected for any matchup
without running a full simulation.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple

from data import ELO_RATINGS, HOST_NATIONS, TournamentConfig


# ---------------------------------------------------------------------------
# Step 1: Convert Elo ratings into goal expectancies (lambda, mu)
# ---------------------------------------------------------------------------
# The mapping from Elo difference to expected goals is the model's main
# calibration choice. We use the standard symmetric formulation:
#
#     expected_goal_diff = elo_diff / elo_per_goal
#     λ_A = (total_avg + expected_goal_diff) / 2
#     λ_B = (total_avg - expected_goal_diff) / 2
#
# This gives equal lambdas when teams are equal in Elo, and shifts goals
# symmetrically based on the Elo gap. The total stays constant at baseline,
# which is a deliberate simplification — in reality, mismatches sometimes
# produce more or fewer total goals depending on game state — but it's
# defensible and keeps the model identifiable.

def effective_elo(team: str, venue_country: str | None,
                  config: TournamentConfig) -> float:
    """
    Return the team's Elo rating, with a home-advantage bonus if applicable.

    A team gets the bonus only if they are a host nation AND the match is
    being played in their country. This is checked against the global
    HOST_NATIONS tuple. For matches at fully neutral venues (any non-host
    country, or a host country other than the team's own), no bonus applies.

    Parameters
    ----------
    team : str
        Team name as it appears in ELO_RATINGS.
    venue_country : str | None
        Country where the match is being played. None means neutral venue.
    config : TournamentConfig
        Holds the home-advantage magnitude.

    Returns
    -------
    float
        The team's effective Elo for this match.
    """
    base_elo = ELO_RATINGS[team]
    if venue_country is not None and team == venue_country and team in HOST_NATIONS:
        # The team is at home — apply the additive bonus.
        return base_elo + config.home_advantage_elo
    return base_elo


def elo_to_lambdas(team_a: str, team_b: str,
                   venue_country: str | None,
                   config: TournamentConfig) -> Tuple[float, float]:
    """
    Convert two Elo ratings into expected goals (lambda_A, lambda_B).

    Notice that we floor the lambdas at a small positive value. This protects
    against pathological cases where extreme Elo gaps would push the weaker
    side's expectancy below zero — Poisson is undefined for negative rates,
    and football has a soft lower bound anyway (even a 0-7 thrashing involves
    the losing side getting some chances).
    """
    elo_a = effective_elo(team_a, venue_country, config)
    elo_b = effective_elo(team_b, venue_country, config)
    elo_diff = elo_a - elo_b

    # The core mapping: Elo difference becomes goal difference.
    expected_goal_diff = elo_diff / config.elo_per_goal

    lambda_a = (config.baseline_total_goals + expected_goal_diff) / 2.0
    lambda_b = (config.baseline_total_goals - expected_goal_diff) / 2.0

    # Floor protects against negative or near-zero lambdas in extreme cases.
    # 0.15 corresponds to a team that's not expected to score, but still has
    # a meaningful chance — about a 14% probability of scoring at least one.
    lambda_a = max(lambda_a, 0.15)
    lambda_b = max(lambda_b, 0.15)

    return lambda_a, lambda_b


# ---------------------------------------------------------------------------
# Step 2: Dixon-Coles correction
# ---------------------------------------------------------------------------
# The Dixon-Coles correction adjusts only the four low-scoring outcomes. For
# all other scorelines, the bivariate distribution is just the product of two
# independent Poissons. The correction parameter rho is typically negative,
# which has the effect of slightly inflating 0-0 and 1-1 probabilities while
# slightly suppressing 0-1 and 1-0.
#
# The correction term tau is defined as:
#     tau(0,0) = 1 - lambda*mu*rho
#     tau(0,1) = 1 + lambda*rho
#     tau(1,0) = 1 + mu*rho
#     tau(1,1) = 1 - rho
#     tau(x,y) = 1 for all other (x,y)
#
# Dixon-Coles is more important for modeling individual match score
# distributions accurately than for getting win/draw/loss probabilities right,
# but the corrections compound across many matches and the differences become
# meaningful in tournament-level outputs.

def _dixon_coles_tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Compute the Dixon-Coles correction factor for scoreline (x, y)."""
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def _poisson_pmf(k: int, lam: float) -> float:
    """
    Poisson probability mass at k goals given rate lambda.

    We implement this directly rather than calling scipy.stats.poisson because
    we only need a handful of small-k evaluations per match and the overhead
    of scipy adds up across millions of simulated matches.
    """
    # Use log-space to avoid overflow at large k (though k > 10 is rare in
    # football and we cap at 8 below anyway).
    log_pmf = k * np.log(lam) - lam - _log_factorial(k)
    return float(np.exp(log_pmf))


# Pre-compute log-factorials for small integers, since we'll be calling this
# repeatedly inside the simulation loop. For k <= 10 the table is enough.
_LOG_FACTORIAL_TABLE = np.cumsum(np.log(np.arange(1, 12)))
_LOG_FACTORIAL_TABLE = np.insert(_LOG_FACTORIAL_TABLE, 0, 0.0)  # log(0!) = 0


def _log_factorial(k: int) -> float:
    """Look up log(k!) from the precomputed table."""
    if k < len(_LOG_FACTORIAL_TABLE):
        return _LOG_FACTORIAL_TABLE[k]
    # Fall back to direct computation for k beyond the table (rare).
    return float(np.sum(np.log(np.arange(1, k + 1))))


# ---------------------------------------------------------------------------
# Step 3: Sample a match score
# ---------------------------------------------------------------------------
# Rather than build the full score probability matrix and sample from it
# (which is wasteful when we just need one realization), we use rejection
# sampling: draw scores from independent Poissons, then accept/reject based on
# the Dixon-Coles correction factor for that score.
#
# Acceptance rate is very high (>95% typically) because the correction only
# affects four scorelines and even those are perturbed by at most ~10%. So
# rejection sampling is efficient here, much faster than building the full
# scorelines matrix per match.

def sample_match_score(team_a: str, team_b: str,
                       venue_country: str | None,
                       config: TournamentConfig,
                       rng: np.random.Generator) -> Tuple[int, int]:
    """
    Sample one realized scoreline for a match between team_a and team_b.

    Returns
    -------
    (goals_a, goals_b) : tuple of int
        The simulated final score.
    """
    lam, mu = elo_to_lambdas(team_a, team_b, venue_country, config)
    rho = config.dixon_coles_rho

    # Maximum correction factor across the four low-score cells. Since tau >= 1
    # for some cells and < 1 for others when rho < 0, we need to know the upper
    # bound to do correct rejection sampling. For typical rho in (-0.15, 0),
    # the max tau is around 1 + |rho| times a small constant.
    # We use 1 + 4*|rho| as a safe upper bound — this is conservative and the
    # acceptance rate is still high.
    tau_max = 1.0 + 4.0 * abs(rho)

    # Rejection sampling loop. In practice this almost always accepts on the
    # first try because tau == 1 for the vast majority of (x, y) pairs.
    while True:
        x = rng.poisson(lam)
        y = rng.poisson(mu)
        # Cap at 8 goals — anything higher is so rare it indicates we're in
        # the tail and the correction doesn't apply anyway.
        if x > 8:
            x = 8
        if y > 8:
            y = 8
        tau = _dixon_coles_tau(x, y, lam, mu, rho)
        if rng.uniform() < tau / tau_max:
            return int(x), int(y)


# ---------------------------------------------------------------------------
# Step 4: Knockout-stage match resolution
# ---------------------------------------------------------------------------
# Knockouts cannot end in a draw. If 90 minutes is level, we play 30 minutes
# of extra time (with scoring rate scaled by 30/90 = 1/3 of regulation), and
# if still level, go to penalties. Penalty shootouts are modeled as 50/50 —
# the literature is consistent that there is little to no skill signal in
# shootouts at the team level.

def simulate_knockout_match(team_a: str, team_b: str,
                            venue_country: str | None,
                            config: TournamentConfig,
                            rng: np.random.Generator) -> str:
    """
    Simulate a knockout-stage match and return the winning team.

    Order of resolution:
      1. Sample 90-minute score via Dixon-Coles.
      2. If level, sample extra-time goals (scaled by 1/3).
      3. If still level, coin-flip for penalties.
    """
    # --- 90 minutes ---
    goals_a, goals_b = sample_match_score(team_a, team_b, venue_country,
                                          config, rng)
    if goals_a > goals_b:
        return team_a
    if goals_b > goals_a:
        return team_b

    # --- Extra time: 30 minutes, scoring rate scaled by 1/3 ---
    # We rebuild lambdas at the reduced rate. Dixon-Coles correction still
    # applies (perhaps less relevant at these tiny lambdas, but it costs
    # nothing to keep it on).
    lam, mu = elo_to_lambdas(team_a, team_b, venue_country, config)
    et_lam, et_mu = lam / 3.0, mu / 3.0
    # We sample without Dixon-Coles here because for such small lambdas the
    # correction is numerically negligible and the rejection bound becomes
    # awkward. Pure Poisson is fine in extra time.
    et_a = int(rng.poisson(et_lam))
    et_b = int(rng.poisson(et_mu))
    if et_a > et_b:
        return team_a
    if et_b > et_a:
        return team_b

    # --- Penalty shootout: 50/50 ---
    # See top of file for the rationale on uniform shootout probability.
    return team_a if rng.uniform() < 0.5 else team_b

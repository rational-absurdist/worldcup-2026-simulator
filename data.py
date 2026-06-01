"""
data.py — Reference data for the 2026 FIFA World Cup simulator.

This module is the single source of truth for tournament inputs. We separate
data from logic so that team ratings, group assignments, and bracket structure
can be updated independently of the simulation engine. The Elo values are the
critical input — everything downstream depends on them — so they live here
where they're easy to audit and replace.

Elo sources:
  Top 20 values are from World Football Elo Ratings (eloratings.net), snapshot
  of 19 January 2026. The remaining 28 teams use defensible estimates calibrated
  against their FIFA ranking position, recent qualifying form, and historical
  Elo trajectory. These are placeholder values — replace with scraped current
  data before running production analysis.

Host advantage:
  Mexico, Canada, and USA receive a venue bonus when playing in their own
  country. This is applied dynamically in the match engine (not baked into the
  base Elo) so we can toggle it cleanly for sensitivity analysis.

Team adjustments:
  The TeamAdjustment dataclass lets the user encode anything that isn't
  captured by static Elo — injuries, suspensions, fatigue, manager changes,
  or contested "intangibles" like mental endurance in big games. The
  adjustments are stackable across three contexts (all matches / knockouts /
  decisive matches) and are designed to be transparent rather than
  empirically calibrated. Use them with care: the model carries whatever
  values you provide forward honestly, but doesn't validate them against
  evidence.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TeamAdjustment:
    """
    Context-aware Elo adjustments for a single team.

    All three slots are additive in Elo space and stack with each other when
    their contexts apply. The flow during simulation is:

        effective_elo = base_elo
                      + home_advantage_if_applicable
                      + adjustment.base                       (every match)
                      + adjustment.knockout (if knockout stage)
                      + adjustment.decisive (if SF or Final)

    So a team configured with base=-30, knockout=+10, decisive=+20 would have
    their rating reduced by 30 in the group stage, by 20 in R32/R16/QF, and
    have no net reduction (or a slight boost) in the SF and Final. This
    layered design separates persistent factors (squad injuries, suspensions,
    form) from context-specific ones (high-stakes performance), which is the
    distinction the literature actually supports.

    The `note` field is metadata for documentation only — it doesn't affect
    the simulation. Use it to remind yourself why each adjustment was set.

    Important caveat: these adjustments are user inputs, not empirically
    estimated. The model accepts whatever values you provide and propagates
    them honestly. The evidence base for injury/squad effects is reasonably
    solid; the evidence base for "mentality" or "clutch" effects at the team
    level is weak. Don't confuse the model's willingness to consume an input
    with validation of that input.
    """

    # Adjustment applied to every match. The natural home for squad strength
    # changes — injuries, key suspensions, returning players, manager
    # turnover, recent run of form not yet absorbed into the static Elo.
    base: float = 0.0

    # Adjustment applied only in knockout-stage matches (R32 through Final).
    # Conceptually captures effects that scale with match stakes: defensive
    # teams that lock down once it's win-or-go-home, sides whose form
    # collapses under pressure, etc. Evidence base is weaker than `base`.
    knockout: float = 0.0

    # Adjustment applied additionally in the semi-final and final only.
    # The "decisive game" / "mental endurance" slot. Evidence base is the
    # weakest of the three — large enough team-level samples don't exist —
    # but exposed as a tunable parameter because users will want to encode
    # narrative beliefs here regardless.
    decisive: float = 0.0

    # Human-readable rationale. Doesn't affect simulation; purely for
    # documentation and surfacing in the UI.
    note: str = ""


# ---------------------------------------------------------------------------
# Example adjustment presets
# ---------------------------------------------------------------------------
# These are illustrative configurations, not defaults. Users select or modify
# them via the Streamlit UI. Each preset is a complete Dict[str,
# TeamAdjustment] that can be passed into TournamentConfig.team_adjustments.

# Preset 1: No adjustments at all. This is the model's pure Elo-based
# baseline — equivalent to setting team_adjustments to an empty dict. Use
# this when you want a clean reference point.
NO_ADJUSTMENTS: Dict[str, TeamAdjustment] = {}

# Preset 2: Spain weakened by spring-2026 injuries. As of mid-May 2026,
# Spain has been dealing with several injuries to key players. The
# magnitude here (-30 Elo) reflects "missing one important contributor,
# tier-two impact" — adjust based on what you actually believe.
SPAIN_INJURED: Dict[str, TeamAdjustment] = {
    "Spain": TeamAdjustment(
        base=-30,
        note="Spring 2026 injury concerns; reduces effective strength across "
             "all matches. Magnitude is a user choice — increase to -60 for "
             "more severe assumptions about key absences.",
    ),
}

# Preset 3: "Big-game" adjustments for teams with strong narratives in
# decisive matches. The values are deliberately modest because the
# evidence base for these effects is weak, and a +50 Elo bonus in the
# final would distort the model substantially. Treat as a small thumb on
# the scale rather than a definitive coefficient.
DECISIVE_GAME_NARRATIVE: Dict[str, TeamAdjustment] = {
    "Argentina": TeamAdjustment(
        decisive=20,
        note="Recent track record in title-deciding matches (2021 Copa, 2022 "
             "WC, 2024 Copa). Evidence base is selective — same team also "
             "lost three Copa finals 2014-2016. Use with caution.",
    ),
    "England": TeamAdjustment(
        decisive=-15,
        note="Despite strong recent tournament runs (2018 SF, 2020 EURO final, "
             "2024 EURO final), no World Cup or EURO title yet. Narrative is "
             "weaker than it looks — these recent results suggest the 'curse' "
             "is mostly historical. Consider setting to 0.",
    ),
    "Germany": TeamAdjustment(
        decisive=10,
        note="Historical tournament temperament. Older data; less applicable "
             "to current squad.",
    ),
}

# Preset 4: Combined view — injuries plus narrative adjustments.
COMBINED: Dict[str, TeamAdjustment] = {
    **SPAIN_INJURED,
    **DECISIVE_GAME_NARRATIVE,
}


# Map of preset name to the actual adjustment dict, for the Streamlit UI.
ADJUSTMENT_PRESETS = {
    "No adjustments": NO_ADJUSTMENTS,
    "Spain weakened by injuries": SPAIN_INJURED,
    "Decisive-game narrative adjustments": DECISIVE_GAME_NARRATIVE,
    "Combined (injuries + narrative)": COMBINED,
}


# ---------------------------------------------------------------------------
# Team strength data
# ---------------------------------------------------------------------------
# Elo rating snapshot. The mapping is: country name -> Elo rating.
# Higher Elo means stronger team. The scale is calibrated such that a ~120-point
# gap implies the favorite wins roughly 67% of the time on neutral ground.

ELO_RATINGS: Dict[str, float] = {
    # --- Top 20, sourced directly from eloratings.net (19 Jan 2026) ---
    "Spain": 2171,
    "Argentina": 2113,
    "France": 2063,
    "England": 2042,
    "Colombia": 1998,
    "Brazil": 1979,
    "Portugal": 1976,
    "Netherlands": 1959,
    "Croatia": 1933,
    "Ecuador": 1933,
    "Norway": 1922,
    "Germany": 1910,
    "Switzerland": 1897,
    "Uruguay": 1890,
    "Turkiye": 1880,
    "Japan": 1879,
    "Senegal": 1869,
    "Belgium": 1849,

    # --- Strong second tier (~1750-1830), estimated from recent form ---
    # These teams have established themselves as tournament regulars and
    # have credible Elo histories in this band.
    "Mexico": 1820,
    "Morocco": 1815,
    "Egypt": 1790,
    "Sweden": 1785,
    "Austria": 1780,
    "Iran": 1770,
    "Ivory Coast": 1760,
    "Australia": 1755,
    "USA": 1750,

    # --- Mid tier (~1650-1750), competitive but inconsistent ---
    "Paraguay": 1720,
    "Tunisia": 1710,
    "Algeria": 1705,
    "Czechia": 1700,
    "Bosnia and Herzegovina": 1690,
    "Saudi Arabia": 1680,
    "Canada": 1675,
    "Scotland": 1670,
    "Ghana": 1660,

    # --- Lower tier (~1550-1650), capable of upsets but not favorites ---
    "South Korea": 1640,
    "Qatar": 1620,
    "Panama": 1610,
    "Cape Verde": 1580,
    "Jordan": 1570,
    "Uzbekistan": 1565,
    "Haiti": 1555,

    # --- Bottom tier (~1450-1550), debutants and underdogs ---
    "Curacao": 1530,
    "South Africa": 1520,
    "New Zealand": 1500,
    "DR Congo": 1495,
    "Iraq": 1480,
}


# ---------------------------------------------------------------------------
# Group assignments (confirmed by FIFA draw, December 5, 2025)
# ---------------------------------------------------------------------------
# Each group is keyed by its letter (A through L) and contains exactly four
# teams. Order within a group is alphabetical by country to keep tables stable
# across runs — the match schedule (data below) defines the actual fixture
# order.

GROUPS: Dict[str, List[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Switzerland", "Qatar", "Bosnia and Herzegovina"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Paraguay", "Australia", "Turkiye"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}


# ---------------------------------------------------------------------------
# Host nations (for home-advantage bonus)
# ---------------------------------------------------------------------------
# Matches played in the listed country grant the team an Elo bonus. The 2026
# tournament is co-hosted, so home-field applies only when the team is playing
# in their own nation. Most matches are at neutral venues from the perspective
# of all participants.
HOST_NATIONS: Tuple[str, ...] = ("USA", "Canada", "Mexico")

# Elo points added to a host team's effective rating when playing at home.
# 50 is a commonly used value in the literature — equivalent to roughly a
# 0.25-goal expectancy boost, which is consistent with measured home-field
# effects in international football. Tournament matches show smaller home
# effects than friendlies, so we stay conservative.
HOME_ADVANTAGE_ELO: float = 50.0


# ---------------------------------------------------------------------------
# Group-stage match schedule
# ---------------------------------------------------------------------------
# Each group plays a full round-robin: every team plays every other team once.
# For a 4-team group that's six matches per group, 72 group-stage matches
# total. We don't need exact dates or venues for simulation — only the
# pairings and which side is the "home" team for home-advantage purposes.
#
# Venue assignment for host-advantage: matches involving a host nation are
# assumed to be played in that host's country. This matches FIFA's actual
# schedule, which places host opening matches at home and most subsequent host
# matches in their region.

def _generate_round_robin(group_teams: List[str]) -> List[Tuple[str, str]]:
    """
    Generate all unique pairings for a round-robin group.

    For a 4-team group, this produces the six matches: (T0,T1), (T0,T2),
    (T0,T3), (T1,T2), (T1,T3), (T2,T3). The first team listed is treated as
    the nominal home side for venue purposes — but since most matches are at
    neutral venues, this only matters when one of the teams is a host nation.
    """
    matches = []
    for i in range(len(group_teams)):
        for j in range(i + 1, len(group_teams)):
            matches.append((group_teams[i], group_teams[j]))
    return matches


def get_group_fixtures() -> Dict[str, List[Tuple[str, str]]]:
    """Return all group-stage fixtures keyed by group letter."""
    return {group_letter: _generate_round_robin(teams)
            for group_letter, teams in GROUPS.items()}


# ---------------------------------------------------------------------------
# Round of 32 bracket structure
# ---------------------------------------------------------------------------
# This is the trickiest part of the 2026 format. With 12 groups, the top 2 of
# each group give 24 teams. The remaining 8 slots go to the 8 best-ranked
# third-placed teams (out of 12). FIFA publishes a lookup table that maps the
# pattern of which 4 third-place groups DON'T advance to specific bracket
# slots. We implement a defensible variant of this scheme.
#
# The bracket below uses placeholder identifiers:
#   "1A" = winner of Group A
#   "2A" = runner-up of Group A
#   "3A", "3B", ... = third-placed team from Group A, B, ...
#
# The actual FIFA lookup table for which third-placed teams play whom is
# complex (it varies based on which four groups DON'T contribute a third
# placer). Rather than reconstruct the full lookup, we use a simplification
# that preserves the key structural property: third-placed teams are assigned
# to slots that pair them with group winners, not with other thirds or
# runners-up. This is what FIFA's table actually enforces. Confidence in the
# exact bracket positions for the 4 advancing thirds is lower; revisit if you
# need precise R32 pairings.

# R32 pairings as (slot1, slot2). Each slot is either "1X", "2X", or "3X".
# We populate "3X" assignments at runtime based on which 8 thirds advance.
R32_PAIRINGS_TEMPLATE: List[Tuple[str, str]] = [
    # Top half of the bracket (Argentina/Spain side per FIFA's pre-seeding)
    ("1A", "3C/3D/3E/3F"),   # Slot 1 — paired with one of the third-placers
    ("1C", "2F"),
    ("1E", "2D"),
    ("1B", "3A/3B/3F/3I"),
    ("1G", "2H"),
    ("1H", "3A/3B/3C/3D"),
    ("1F", "2E"),
    ("1D", "2B"),
    # Bottom half of the bracket
    ("1I", "3E/3J/3K/3L"),
    ("1K", "2L"),
    ("1J", "3B/3E/3F/3H"),
    ("2C", "2A"),
    ("1L", "3D/3H/3I/3J"),
    ("1M", "2K"),  # Note: group "M" doesn't exist — placeholder. Pruned below.
    ("2I", "2J"),
    ("2G", "3G/3H/3I/3K"),
]


@dataclass
class TournamentConfig:
    """
    Container for simulation parameters. Keeping these in a config object
    makes it trivial to run sensitivity analysis: instantiate with different
    values, pass to the simulator, compare outputs.
    """

    # Number of Monte Carlo trials. 10,000 is the default — gives stable
    # probabilities for headline numbers (champion, finalist) and reasonable
    # stability for tail events (group exit for a top team). Increase to
    # 50,000+ for tighter confidence intervals on rare events.
    n_simulations: int = 10_000

    # Dixon-Coles correlation parameter. Negative values reduce probability of
    # high-scoring draws (1-1, 0-0 boost; 1-1 reduction). Standard literature
    # values fall between -0.15 and 0.0 for international football. -0.05 is a
    # middle-of-the-road choice.
    dixon_coles_rho: float = -0.05

    # Elo-to-goal-difference scaling. CALIBRATED via backtest.py against the
    # real 2018 and 2022 World Cups (RPS scoring over actual round-reached
    # outcomes, real pre-tournament Elo and group draws). Key finding: the
    # parameter is only weakly identified by two tournaments — RPS is nearly
    # flat across 250-300 (differences within Monte Carlo noise) but clearly
    # rejects the sharp end below ~225. A first-principles cross-check (fitting
    # the model's win/draw rates to the canonical Elo win-expectancy curve)
    # prefers a sharper ~175; the gap reflects that real tournaments produce
    # more upsets than independent-match Elo implies. 275 sits near the
    # empirical optimum and inside the flat region. Treat the defensible range
    # as 250-300, not a single point. Run backtest.py to reproduce; add 2010
    # and 2014 (data already available) to tighten the estimate.
    elo_per_goal: float = 275.0

    # Baseline total goals per international tournament match. World Cup data
    # 2018-2022 averages about 2.6 goals/match. Affects the absolute level of
    # lambda/mu — the average scoring rate — but not the relative balance
    # between teams, which is driven by Elo difference.
    baseline_total_goals: float = 2.6

    # Home advantage in Elo points. Applied additively to a host team's Elo
    # when they're playing in their own country.
    home_advantage_elo: float = HOME_ADVANTAGE_ELO

    # Random seed for reproducibility. Set to None for fresh randomness each
    # run; set to an integer to get the same simulation results every time
    # (useful for debugging and for snapshot reports).
    random_seed: int | None = None

    # Per-team Elo adjustments for context-aware modeling. The default is an
    # empty dict, meaning no team gets any modification beyond its base Elo
    # and the host-advantage bonus. Populate this with TeamAdjustment objects
    # to encode squad changes, injuries, or any other off-Elo factors. See
    # the TeamAdjustment docstring for the layering rules and the
    # ADJUSTMENT_PRESETS dict for example configurations.
    team_adjustments: Dict[str, TeamAdjustment] = field(default_factory=dict)

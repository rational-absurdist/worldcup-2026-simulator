"""
app.py — Streamlit interface for the 2026 World Cup simulator.

Interactive frontend with two main control surfaces. The base parameters
(number of sims, Elo calibration, Dixon-Coles rho, etc.) sit in the sidebar.
The team adjustments — squad changes, decisive-game effects, custom
intangibles — get their own expandable section because they benefit from
more screen real estate and a structured table interface.

Run locally with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import time
from typing import Dict, Tuple

from data import (
    TournamentConfig,
    TeamAdjustment,
    GROUPS,
    ELO_RATINGS,
    ADJUSTMENT_PRESETS,
)
from simulate import (
    run_monte_carlo,
    build_outcome_matrix,
    build_round_reached_matrix,
    summarize_top_teams,
)
from viz import build_team_round_sankey, build_group_advancement_chart


# Page configuration — wide layout gives the Sankey diagram and the
# adjustment table the room they need.
st.set_page_config(
    page_title="2026 World Cup Simulator",
    page_icon="⚽",
    layout="wide",
)


# ---------- Cache-friendly simulation wrapper ----------
# Streamlit's cache requires hashable arguments. The team adjustments dict
# is mutable and contains TeamAdjustment objects, so we serialize it to a
# tuple of (name, base, knockout, decisive) tuples before crossing the cache
# boundary. The cached function reconstructs the dict on the inside. This
# pattern lets the cache key correctly reflect adjustment changes — the
# moment any adjustment value changes, the cache invalidates and the
# simulation reruns.

@st.cache_data(show_spinner=False)
def cached_run(n_simulations: int, dixon_coles_rho: float,
               elo_per_goal: float, baseline_total_goals: float,
               home_advantage_elo: float, random_seed: int,
               adjustments_serialized: Tuple[Tuple[str, float, float, float], ...]):
    """Run the Monte Carlo with deserialized adjustments. Cacheable."""
    # Reconstruct the TeamAdjustment dict from its tuple representation.
    team_adjustments = {
        name: TeamAdjustment(base=base, knockout=knockout, decisive=decisive)
        for name, base, knockout, decisive in adjustments_serialized
    }
    config = TournamentConfig(
        n_simulations=n_simulations,
        dixon_coles_rho=dixon_coles_rho,
        elo_per_goal=elo_per_goal,
        baseline_total_goals=baseline_total_goals,
        home_advantage_elo=home_advantage_elo,
        random_seed=random_seed,
        team_adjustments=team_adjustments,
    )
    return run_monte_carlo(config)


def serialize_adjustments(adjustments: Dict[str, TeamAdjustment]
                          ) -> Tuple[Tuple[str, float, float, float], ...]:
    """Convert the adjustments dict to a hashable tuple representation."""
    # Sort by team name so the same logical configuration always hashes the
    # same way — without sorting, two equivalent dicts could produce
    # different cache keys due to ordering.
    return tuple(sorted(
        (name, adj.base, adj.knockout, adj.decisive)
        for name, adj in adjustments.items()
    ))


# ---------- Sidebar: simulation parameters ----------

st.sidebar.title("Simulation Parameters")
st.sidebar.markdown(
    "Adjust these to explore how the model responds to different assumptions. "
    "Defaults are calibrated to the Dixon-Coles literature for international "
    "football."
)

n_sims = st.sidebar.slider(
    "Number of Monte Carlo trials",
    min_value=1000, max_value=50000, value=10000, step=1000,
    help=("More trials give tighter confidence intervals, especially for "
          "rare events like specific finals matchups. 10,000 is a good "
          "default; 50,000 makes the headline numbers very stable."),
)

elo_per_goal = st.sidebar.slider(
    "Elo points per goal of expectancy",
    min_value=150.0, max_value=400.0, value=275.0, step=10.0,
    help=("How aggressively Elo difference translates to expected goal "
          "difference. Lower values produce sharper probabilities; higher "
          "values flatten the distribution. Default 275 is calibrated against "
          "the 2018 & 2022 World Cups via RPS backtest — though the parameter "
          "is only weakly identified (defensible range 250-300)."),
)

rho = st.sidebar.slider(
    "Dixon-Coles ρ (low-score correction)",
    min_value=-0.20, max_value=0.05, value=-0.05, step=0.01,
    help=("Adjusts probabilities for 0-0, 1-0, 0-1, and 1-1 scorelines. "
          "Negative values inflate 0-0 and 1-1; 0 reverts to pure Poisson."),
)

total_goals = st.sidebar.slider(
    "Baseline goals per match",
    min_value=2.0, max_value=3.2, value=2.6, step=0.1,
    help=("Total expected goals when two equally-rated teams meet. The 2018 "
          "and 2022 World Cups both averaged about 2.6."),
)

home_adv = st.sidebar.slider(
    "Host home-field advantage (Elo points)",
    min_value=0.0, max_value=100.0, value=50.0, step=5.0,
    help=("Bonus added to a host team's Elo when playing in their own "
          "country. Affects Mexico, Canada, and USA."),
)

seed = st.sidebar.number_input(
    "Random seed (for reproducibility)",
    min_value=0, max_value=99999999, value=20260520, step=1,
    help=("Same seed + same parameters give bit-identical results. Change "
          "the seed to see how much sampling variation moves the numbers."),
)


# ---------- Sidebar: team adjustments ----------
# Persistent state lives in st.session_state so it survives reruns. We
# initialize from an empty dict; the user can populate it via the preset
# selector or by adding entries manually below.

if "team_adjustments" not in st.session_state:
    st.session_state.team_adjustments = {}

st.sidebar.markdown("---")
st.sidebar.subheader("Team adjustments")
st.sidebar.markdown(
    "Modify a team's effective strength to encode information not captured "
    "in static Elo — injuries, squad changes, manager effects, or contested "
    "factors like 'mental endurance in big games'. These are user inputs, "
    "not empirically estimated coefficients."
)

# --- Preset selector ---
preset_name = st.sidebar.selectbox(
    "Load a preset",
    options=list(ADJUSTMENT_PRESETS.keys()),
    index=0,
    help=("Predefined adjustment configurations for common scenarios. "
          "Selecting one overwrites the current adjustments."),
)
if st.sidebar.button("Apply preset"):
    # Copy the preset into session state so the user can further edit it.
    st.session_state.team_adjustments = dict(ADJUSTMENT_PRESETS[preset_name])
    st.rerun()

if st.sidebar.button("Clear all adjustments"):
    st.session_state.team_adjustments = {}
    st.rerun()

# --- Add or edit a team adjustment ---
with st.sidebar.expander("Add or edit a team's adjustment", expanded=False):
    # We list teams that are actually in the tournament. Sorted by Elo so
    # the user sees the strongest teams first — they're the ones whose
    # adjustments matter most.
    tournament_teams = sorted(
        [team for group in GROUPS.values() for team in group],
        key=lambda t: -ELO_RATINGS[t],
    )

    selected_team = st.selectbox("Team", tournament_teams, key="adj_team")

    # Pre-fill sliders from existing adjustment if present, else default to 0.
    existing = st.session_state.team_adjustments.get(selected_team)
    default_base = existing.base if existing else 0.0
    default_knockout = existing.knockout if existing else 0.0
    default_decisive = existing.decisive if existing else 0.0

    base_adj = st.slider(
        "Base adjustment (every match)",
        min_value=-100, max_value=100, value=int(default_base), step=5,
        help=("Applied to every match the team plays. Use this slot for "
              "squad-level effects like injuries, suspensions, or "
              "manager changes — these are the most empirically defensible "
              "adjustments."),
    )
    knockout_adj = st.slider(
        "Knockout adjustment (R32 through Final)",
        min_value=-50, max_value=50, value=int(default_knockout), step=5,
        help=("Additional Elo applied once the team reaches knockout play. "
              "Conceptually for teams that perform differently under "
              "win-or-go-home stakes. Evidence base is weaker than 'base'."),
    )
    decisive_adj = st.slider(
        "Decisive adjustment (SF and Final)",
        min_value=-50, max_value=50, value=int(default_decisive), step=5,
        help=("Further additional Elo applied only in semi-finals and finals. "
              "The 'big game mentality' slot. Evidence base is weakest — "
              "team-level clutch effects in football have minimal robust "
              "empirical support. Use with full awareness of this."),
    )
    note = st.text_input(
        "Note (optional)",
        value=existing.note if existing else "",
        help="Document why you set these values. Not used in simulation.",
    )

    col1, col2 = st.columns(2)
    if col1.button("Apply this adjustment"):
        if base_adj == 0 and knockout_adj == 0 and decisive_adj == 0:
            # If everything is zero, treat it as "remove this team's
            # adjustment" rather than storing an inert entry.
            st.session_state.team_adjustments.pop(selected_team, None)
        else:
            st.session_state.team_adjustments[selected_team] = TeamAdjustment(
                base=base_adj,
                knockout=knockout_adj,
                decisive=decisive_adj,
                note=note,
            )
        st.rerun()
    if col2.button(f"Remove {selected_team}"):
        st.session_state.team_adjustments.pop(selected_team, None)
        st.rerun()

# --- Display active adjustments ---
if st.session_state.team_adjustments:
    st.sidebar.markdown("**Active adjustments:**")
    for team, adj in st.session_state.team_adjustments.items():
        components = []
        if adj.base != 0:
            components.append(f"base {adj.base:+d}")
        if adj.knockout != 0:
            components.append(f"KO {adj.knockout:+d}")
        if adj.decisive != 0:
            components.append(f"dec {adj.decisive:+d}")
        st.sidebar.caption(f"• **{team}**: " + ", ".join(components))
else:
    st.sidebar.caption("No adjustments applied (pure Elo baseline).")


# ---------- Run simulation ----------
adjustments_serialized = serialize_adjustments(st.session_state.team_adjustments)

with st.spinner(f"Simulating {n_sims:,} tournaments..."):
    t0 = time.time()
    results = cached_run(
        n_simulations=n_sims,
        dixon_coles_rho=rho,
        elo_per_goal=elo_per_goal,
        baseline_total_goals=total_goals,
        home_advantage_elo=home_adv,
        random_seed=int(seed),
        adjustments_serialized=adjustments_serialized,
    )
    elapsed = time.time() - t0

reach_matrix = build_round_reached_matrix(results)
elim_matrix = build_outcome_matrix(results)


# ---------- Header ----------
st.title("⚽ 2026 World Cup Monte Carlo Simulator")
st.markdown(
    "Tournament outcome probabilities from a Dixon-Coles match model with "
    "Elo-derived team strengths and configurable per-team adjustments."
)
st.caption(
    "Built by Alejandro · Dixon-Coles bivariate Poisson · "
    "elo_per_goal calibrated against the 2018 & 2022 World Cups (RPS backtest)"
)

champ_sorted = reach_matrix.sort_values("Champion", ascending=False).head(4)
cols = st.columns(4)
for col, (team, row) in zip(cols, champ_sorted.iterrows()):
    col.metric(
        label=f"🏆 {team}",
        value=f"{row['Champion']*100:.1f}%",
        delta=f"{row['Final']*100:.1f}% to reach final",
    )


# ---------- Tabbed views ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌊 Sankey: Team Progress",
    "📊 Group Advancement",
    "📋 Full Probability Table",
    "⚖️ Active Adjustments",
    "ℹ️ Methodology",
])


with tab1:
    st.subheader("Team progression through tournament rounds")
    st.markdown(
        "Each band's thickness is the simulated probability of reaching that "
        "round. Teams falling below the threshold are aggregated into "
        "'Other teams' to keep the diagram readable."
    )
    n_teams_shown = st.slider(
        "Number of teams to display individually",
        min_value=8, max_value=24, value=16, step=1,
    )
    sankey_fig = build_team_round_sankey(reach_matrix, top_n_teams=n_teams_shown)
    st.plotly_chart(sankey_fig, use_container_width=True)


with tab2:
    st.subheader("Probability of advancing from the group stage")
    st.markdown(
        "P(reach Round of 32). Includes both top-two finishes and the "
        "qualifying-third pathway."
    )
    advance_fig = build_group_advancement_chart(reach_matrix)
    st.plotly_chart(advance_fig, use_container_width=True)


with tab3:
    st.subheader("Top 16 teams by championship probability")
    summary = summarize_top_teams(reach_matrix, top_n=16)
    st.dataframe(summary, use_container_width=True)

    st.subheader("Full probability matrix (all 48 teams)")
    full_pct = (reach_matrix * 100).round(2).sort_values(
        "Champion", ascending=False)
    full_pct.columns = [f"P({c}) %" for c in full_pct.columns]
    st.dataframe(full_pct, use_container_width=True)

    st.download_button(
        "Download as CSV",
        data=full_pct.to_csv().encode("utf-8"),
        file_name="world_cup_2026_probabilities.csv",
        mime="text/csv",
    )


with tab4:
    st.subheader("Currently active team adjustments")
    if st.session_state.team_adjustments:
        rows = []
        for team, adj in st.session_state.team_adjustments.items():
            rows.append({
                "Team": team,
                "Base Elo Δ": adj.base,
                "Knockout Δ": adj.knockout,
                "Decisive Δ": adj.decisive,
                "Net effect in SF/Final": adj.base + adj.knockout + adj.decisive,
                "Note": adj.note,
            })
        adj_df = pd.DataFrame(rows)
        st.dataframe(adj_df, use_container_width=True, hide_index=True)

        st.markdown(
            "The **Net effect in SF/Final** column shows the total Elo "
            "modification when the team reaches the semi-final or final — "
            "all three adjustment slots stack at that stage."
        )
    else:
        st.info(
            "No team adjustments active. The simulation is running on pure "
            "Elo baseline. Use the sidebar to add adjustments or apply a "
            "preset."
        )

    st.markdown("---")
    st.markdown("""
### How the three adjustment slots work

The adjustments are applied additively to a team's effective Elo, layered
according to match stage. The base slot applies to every match — this is the
most defensible adjustment slot, where squad-strength changes due to
injury, suspension, manager turnover, or recent form belong. A tier-one
player out for the tournament might justify a base adjustment of -30 to
-60; a returning star coming back from injury might warrant +15 to +30.

The knockout slot is added on top once the team reaches the knockout
stages, R32 through Final. It captures the idea that some teams play
differently under do-or-die stakes — defensive sides that elevate their
level in knockout football, for example. The evidence base for effects
of this kind is weaker than for base squad effects; team-level signals
in knockout vs group performance tend to be noisy.

The decisive slot is added additionally in the semi-final and final only.
This is the channel through which "big game mentality" enters the
simulation. The empirical literature on team-level clutch effects in
football is thin and contested; the slot exists because users want to
encode narrative beliefs about specific teams, not because the data
strongly supports such effects. Modest values in the range of ±10 to ±20
serve as a small thumb on the scale; values larger than that distort the
model.

### A worked example

If you configure Argentina with `base=0`, `knockout=+5`, `decisive=+20`,
the simulation behavior unfolds as follows. In the group stage, Argentina
plays at their listed Elo of 2113. In the Round of 32, Round of 16, and
Quarter-Final, Argentina plays at Elo 2113 + 5 = 2118. In the semi-final
and final, Argentina plays at Elo 2113 + 5 + 20 = 2138.

The match model doesn't otherwise know or care that Argentina has been
adjusted — it just sees the modified effective Elo and computes lambdas
accordingly. This separation of concerns means the adjustment system is
fully transparent and any user can audit exactly how their inputs flow
into match outcomes.
    """)


with tab5:
    st.markdown("""
### Model architecture

The simulator runs Monte Carlo trials of the full tournament. Each trial
samples 104 individual match outcomes from a Dixon-Coles bivariate
distribution, applies FIFA's group-stage tiebreaker cascade, ranks the
twelve third-placed teams cross-group to pick the eight that advance,
and resolves the knockout bracket through to the final. Aggregating across
trials produces the probability tables you see above.

### Match model

For a match between teams A and B, expected goals are derived from Elo
according to a simple symmetric mapping where the expected goal
difference equals the Elo difference divided by the `elo_per_goal`
calibration constant, then the total expected goals (baseline plus the
goal difference) get split between the two sides. Scores are sampled
from a bivariate Poisson with the Dixon-Coles correction applied to the
four low-score outcomes (0-0, 0-1, 1-0, 1-1). The Elo values that enter
this calculation are the *effective* Elo — base Elo plus host advantage
plus any active team adjustments. The adjustment system is described in
detail under the Adjustments tab.

### Knockout resolution

Knockout matches that are level after 90 minutes go to 30 minutes of extra
time with scoring rate scaled to 1/3 of regulation. If still level, the
penalty shootout is modeled as 50/50 — there is no robust evidence of
team-level skill in shootouts that survives out-of-sample testing.

### Calibration notes

The `elo_per_goal` parameter is the most important calibration choice, and
the default of 275 comes from an actual backtest rather than a guess. The
model was run over the real 2018 and 2022 World Cups — real pre-tournament
Elo, real group draws, real results — and scored with the Ranked Probability
Score, the proper scoring rule for ordered outcomes. The headline finding is
that the parameter is only weakly identified by two tournaments: RPS is nearly
flat across 250-300 (differences within Monte Carlo noise) but clearly worse
below about 225. An independent first-principles check, fitting the model's
own win/draw rates to the canonical Elo win-expectancy curve, prefers a
sharper value near 175; the gap reflects that real tournaments throw more
upsets than independent-match Elo implies. The honest stance is a defensible
range of 250-300 rather than a single point. Run `backtest.py` to reproduce,
and add the 2010 and 2014 tournaments (data already in the pipeline) to narrow
it further.

### Known limitations

The host advantage is applied as a simple Elo bonus, not modeled
match-by-match against actual stadium assignments. The head-to-head
tiebreaker for group standings is omitted, replaced by Elo. The R32
bracket assembly preserves the high-seed-separation property but does
not perfectly reproduce FIFA's published third-place lookup table.
Aggregate championship and semifinalist probabilities are robust to this;
specific R32 pairing probabilities are approximate. Time decay on Elo
is not applied because Elo ratings already incorporate recency through
their update rule.
    """)


st.sidebar.markdown("---")
st.sidebar.caption(
    f"Completed {n_sims:,} sims in {elapsed:.1f}s. "
    f"Cached results served instantly when parameters are unchanged."
)

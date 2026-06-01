# 2026 FIFA World Cup Monte Carlo Simulator

A Dixon-Coles bivariate Poisson model with Elo-derived team strengths, producing tournament outcome probabilities for the expanded 48-team 2026 World Cup format.

## What this is

This simulator addresses a problem of different shape than a Premier League season simulator. A league is a round-robin with a fixed schedule and a deterministic finishing-position mapping. The 2026 World Cup is a two-stage tournament with a complex bracket, twelve groups of four, and a cross-group ranking of the twelve third-placed teams to pick the eight that advance to the new Round of 32. Each of those structural differences had to be modeled correctly.

## Architecture

The codebase is organized into five modules, each with a single responsibility. `data.py` holds the team ratings, group assignments, and tournament configuration as the single source of truth for inputs. `model.py` implements the Dixon-Coles match model — Elo translation to goal expectancies, the low-score correction term, rejection sampling for individual match scores, and knockout-stage resolution including extra time and penalties. `tournament.py` contains the tournament-level logic: group simulation with FIFA tiebreakers, cross-group third-place ranking, bracket assembly, and round-by-round knockout play. `simulate.py` is the Monte Carlo driver and aggregation layer, turning per-trial simulation results into probability tables. `viz.py` builds the Plotly Sankey diagram and supporting charts.

The Streamlit app `app.py` wires these together into an interactive interface with sidebar parameter controls and tabbed views of the results.

## Match model

For a match between teams A and B with Elo ratings, expected goals are derived as

    expected_goal_diff = (Elo_A − Elo_B) / elo_per_goal
    λ_A = (baseline_total_goals + expected_goal_diff) / 2
    λ_B = (baseline_total_goals − expected_goal_diff) / 2

Scores then come from a bivariate Poisson with Dixon-Coles correction applied to the four low-score outcomes (0-0, 0-1, 1-0, 1-1). The correction parameter ρ adjusts these scorelines without affecting higher-scoring outcomes, which is the empirical pattern that motivated Dixon and Coles in their 1997 paper and has held up well since.

The `elo_per_goal` parameter is the most important calibration choice. The default value of 250 maps a 250-point Elo gap to a 1.0 goal expectancy difference, which produces match-level win probabilities consistent with the standard Elo formula (about 81% for a 250-point favorite). Values in the 200-300 range are all defensible and the slider in the Streamlit app lets you explore sensitivity.

## Tournament logic

Group standings use the FIFA tiebreaker cascade — points, goal difference, goals scored, then (in this implementation) a fallback to Elo ranking. Head-to-head record, which sits between goals scored and fair play in FIFA's actual order, is omitted; correctly implementing it requires tracking individual match results and the impact on aggregate probabilities is small.

The cross-group third-place ranking uses the same tiebreaker cascade applied across all twelve third-placed teams. The top 8 advance.

The R32 bracket assembly preserves the structural property that no two third-placers face each other in the first knockout round, and pairs group winners with either runners-up from other groups or with advancing thirds. This produces well-calibrated tournament-level probabilities (champion, semifinalist, etc.) but does not perfectly reproduce FIFA's published third-place lookup table — specific R32 pairing probabilities for individual third-placers are approximate.

Knockout matches that are level after 90 minutes go to 30 minutes of extra time at one-third regulation scoring rate, then to a 50/50 penalty shootout. Modeling shootouts as deterministic luck is consistent with the empirical literature finding no robust team-level skill signal in shootouts.

## Calibration check

Running 10,000 trials with default parameters produces championship probabilities approximately in line with consensus market odds. The top contenders cluster around Spain 25%, Argentina 14%, France 11%, England 7%, Brazil 6%, Colombia 6%, with a long tail of smaller probabilities for the remaining 42 teams. Tail outcomes look reasonable too: Iraq at about 7% to advance from the Group of Death, USA at 71% to escape the toughest host group, Curaçao at 19% to make a debut R32 appearance.

## Running it

Install dependencies and run the Streamlit app:

    pip install -r requirements.txt
    streamlit run app.py

Or run the headless demo to see the headline numbers and export the Sankey to standalone HTML:

    python run_demo.py

## Known limitations

The team strength input is Elo rating only, with no adjustment for squad-level information like injuries, suspensions, or manager changes. The host home-field bonus is applied as a flat Elo adjustment rather than modeled match-by-match against the actual stadium schedule. Time decay is not applied because Elo ratings already incorporate recency through their update rule. None of these is hard to add — the modular structure makes each a localized change to a single module.

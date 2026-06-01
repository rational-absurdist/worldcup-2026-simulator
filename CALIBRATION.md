# Calibration & Backtest Findings

This document records the empirical calibration of the simulator's most
important free parameter, `elo_per_goal`, which converts an Elo difference into
an expected goal difference in the match model.

## What was done

The match model (`model.py`) was run over the real 2018 and 2022 World Cups
using real pre-tournament Elo ratings (year-end 2017 and 2021 snapshots from
eloratings.net via the JGravier/soccer-elo mirror), the real group draws, and
the real bracket. Because those tournaments used the classic 32-team format,
`backtest.py` implements that bracket directly while reusing the identical
match model that the 2026 simulator uses — so the calibration transfers.

Predictions were scored against actual round-reached outcomes using the Ranked
Probability Score (RPS), the proper scoring rule for ordered categorical
outcomes and the standard metric in football forecasting (Constantinou &
Fenton, 2012). The parameter was swept from 150 to 400; the value minimizing
mean RPS across all 64 team-tournaments is the empirically calibrated choice.

A second, independent calibration was run as a cross-check:
`calibrate_against_elo_curve` tunes `elo_per_goal` so the model's own
win/draw probabilities match the canonical Elo win-expectancy formula
(`We = 1 / (1 + 10^(-dr/400))`). This uses no tournament data at all.

## What was found

The tournament backtest favors `elo_per_goal ≈ 300`; the Elo-curve fit favors
`≈ 175`. The two bracket the original eyeballed value of 250.

The disagreement is the substantive result, and it is interpretable:

1. **The RPS surface is nearly flat from 250 to 400.** Differences across that
   range (0.1039 to 0.1053) are within Monte Carlo noise at 4,000 sims over
   only two tournaments. The backtest cannot distinguish 250 from 300 from
   400. It *can* confidently reject the sharp end — 150-200 are distinctly
   worse — so the parameter is bounded below around 225 but not pinned above.

2. **The curve fit prefers a sharper conversion than the tournaments tolerate.**
   Matching single-match win rates wants `175`; matching whole-tournament
   outcomes wants something flatter. The reason is that real tournaments
   produce more upsets than independent-match Elo implies, and the two
   backtested tournaments were upset-heavy in particular (Croatia to the 2018
   final, Morocco to the 2022 semis, Germany eliminated in the group stage in
   both). A flatter conversion lets underdogs through a seven-game bracket.

## Decision

The default is set to **275** — near the empirical optimum, inside the flat
region, and less over-confident than the curve-fit value. The honest epistemic
stance is a **defensible range of 250-300**, not a single point. The Streamlit
slider exposes the full range so the assumption is transparent and tunable.

## How to tighten it

The parameter is weakly identified because only two tournaments were used. The
clean fix is more data: the 2010 and 2014 World Cups are already present in the
Elo mirror that `fetch_elo.py` pulls. Adding their group draws and results to
`backtest_data.py` and extending the sweep would roughly double the sample and
should sharpen the RPS minimum. This is the recommended next step before
treating any single `elo_per_goal` value as authoritative.

## Reproducing

```
python backtest.py
```

Prints the full RPS sweep, the independent curve-fit sweep, and the optimum
from each method.

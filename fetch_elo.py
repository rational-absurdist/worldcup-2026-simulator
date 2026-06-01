"""
fetch_elo.py — Update and reconcile team Elo ratings.

A candid note on sourcing. The canonical source, eloratings.net, renders its
tables client-side with JavaScript, so a plain HTTP request returns no usable
data — you'd need a headless browser (Selenium/Playwright) to scrape it live.
This script therefore takes the pragmatic path: it pulls the maintained
JGravier/soccer-elo mirror on GitHub (year-end snapshots of eloratings.net,
1901 to the most recent complete year) and reconciles those values against the
ratings currently hardcoded in data.py.

That mirror lags the live site (it's year-end, and only as current as the
repo's latest update), so it is NOT a substitute for current ratings two
months before a tournament. What it IS good for: a sanity check on the
hardcoded values, a reproducible audit trail, and a starting point you can
hand-edit. For genuinely current ratings, either (a) read them off
eloratings.net manually and paste into the --manual path below, or (b) wire in
a headless-browser scrape (left out here to avoid a heavy dependency).

Usage
-----
    python fetch_elo.py                 # reconcile data.py vs latest mirror year
    python fetch_elo.py --year 2023     # reconcile against a specific year
    python fetch_elo.py --manual my.csv # load a hand-built team,rating CSV
                                        # and emit an updated ELO_RATINGS block
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
from typing import Dict

from data import ELO_RATINGS, GROUPS


MIRROR_URL = ("https://raw.githubusercontent.com/JGravier/soccer-elo/"
              "main/csv/ranking_soccer_1901-2023.csv")

# Name reconciliation between the mirror's conventions and ours. The mirror
# uses some long-form names; map them to the names used in data.py.
NAME_ALIASES = {
    "United States": "USA",
    "Turkey": "Turkiye",
    "Korea Republic": "South Korea",
    "Czech Republic": "Czechia",
    "Cape Verde Islands": "Cape Verde",
    "Curacao": "Curacao",
    "Ivory Coast": "Ivory Coast",
    "DR Congo": "DR Congo",
}


def _tournament_teams() -> set:
    """All 48 teams in the 2026 field, from the canonical GROUPS data."""
    return {t for group in GROUPS.values() for t in group}


def fetch_mirror(year: str | None = None) -> Dict[str, int]:
    """
    Download the mirror CSV and return {team: rating} for the requested year.

    If year is None, uses the most recent year present in the file.
    """
    with urllib.request.urlopen(MIRROR_URL, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))

    # The mirror encodes negative numbers with a Unicode minus; normalize.
    def clean(v: str) -> str:
        return v.replace("\u2212", "-")

    years = sorted({r["year"] for r in rows})
    target = year or years[-1]
    if target not in years:
        raise SystemExit(f"Year {target} not in mirror (have {years[0]}-{years[-1]}).")

    table: Dict[str, int] = {}
    for r in rows:
        if r["year"] != target:
            continue
        name = clean(r["team"])
        name = NAME_ALIASES.get(name, name)
        table[name] = int(clean(r["rating"]))
    return table, target


def reconcile(mirror: Dict[str, int]) -> None:
    """Print a side-by-side of data.py vs mirror for the 2026 field."""
    teams = sorted(_tournament_teams(), key=lambda t: -ELO_RATINGS[t])
    print(f"{'Team':22s} {'data.py':>8s} {'mirror':>8s} {'Δ':>7s}")
    print("-" * 48)
    missing = []
    for t in teams:
        current = ELO_RATINGS[t]
        if t in mirror:
            m = mirror[t]
            print(f"{t:22s} {current:>8d} {m:>8d} {m - current:>+7d}")
        else:
            missing.append(t)
            print(f"{t:22s} {current:>8d} {'—':>8s} {'n/a':>7s}")
    if missing:
        print(f"\nNot found in mirror ({len(missing)}): {', '.join(missing)}")
        print("(Debutants and teams under alternate names won't be in an "
              "older year-end snapshot. Hand-set these.)")


def load_manual(path: str) -> Dict[str, int]:
    """Load a hand-built CSV with header 'team,rating'."""
    table = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            table[row["team"]] = int(row["rating"])
    return table


def emit_elo_block(table: Dict[str, int]) -> None:
    """Print a ready-to-paste ELO_RATINGS dict for the 2026 field."""
    teams = sorted(_tournament_teams(), key=lambda t: -table.get(t, ELO_RATINGS[t]))
    print("\n# Paste into data.py (values from the loaded source; missing "
          "teams keep their\n# current data.py value, flagged with a comment):")
    print("ELO_RATINGS = {")
    for t in teams:
        if t in table:
            print(f'    "{t}": {table[t]},')
        else:
            print(f'    "{t}": {ELO_RATINGS[t]},  # NOT in source — kept current')
    print("}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Update/reconcile team Elo ratings.")
    ap.add_argument("--year", default=None,
                    help="Mirror year to use (default: most recent).")
    ap.add_argument("--manual", default=None,
                    help="Path to a hand-built team,rating CSV.")
    args = ap.parse_args()

    if args.manual:
        table = load_manual(args.manual)
        print(f"Loaded {len(table)} ratings from {args.manual}.")
        reconcile(table)
        emit_elo_block(table)
        return

    print("Fetching the GitHub mirror of eloratings.net...")
    try:
        mirror, year = fetch_mirror(args.year)
    except Exception as e:
        print(f"Could not fetch mirror: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Using year-end {year} snapshot ({len(mirror)} teams).\n")
    print("NOTE: a year-end snapshot lags the live site. Use this to audit "
          "and\nseed values, not as current pre-tournament ratings.\n")
    reconcile(mirror)


if __name__ == "__main__":
    main()

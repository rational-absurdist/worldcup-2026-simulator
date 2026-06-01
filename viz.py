"""
viz.py — Sankey diagram and supporting visualizations.

The Sankey diagram is the headline visualization: it shows the flow of teams
from group stage through the tournament rounds, with the band thickness
proportional to the simulated probability mass at each stage. This is the
same chart shape as the Premier League finishing-position simulator, adapted
for the seven-round World Cup structure.

We use Plotly for the Sankey because it produces a clean interactive HTML
output that works in Streamlit and exports to standalone HTML for sharing.
"""

from __future__ import annotations

import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import List

from data import GROUPS, ELO_RATINGS


# Order of rounds for the Sankey columns. Each node in column k represents
# "reached round k" for some team. The flow from column k to column k+1
# represents the conditional probability mass moving forward.
ROUND_ORDER = [
    "Reaches R32",
    "Reaches R16",
    "Reaches QF",
    "Reaches SF",
    "Reaches Final",
    "Champion",
]


def build_team_round_sankey(reach_matrix: pd.DataFrame,
                            threshold: float = 0.02,
                            top_n_teams: int | None = None) -> go.Figure:
    """
    Build a Sankey diagram showing each team's flow through the rounds.

    The diagram has columns for each round and one node per team per column.
    Bands flow rightward, with band thickness proportional to probability
    mass. Teams whose probability of reaching even the R32 falls below
    `threshold` are aggregated into an "Other" group to keep the diagram
    readable — without this, the 48-team chart becomes a tangle.

    Parameters
    ----------
    reach_matrix : pd.DataFrame
        Output of build_round_reached_matrix. Rows are teams, columns are
        rounds, values are probabilities of reaching that round.
    threshold : float
        Minimum probability of reaching R32 to include a team explicitly.
        Teams below this are aggregated. Default 0.02 (2%).
    top_n_teams : int | None
        Alternative to threshold: show the top N teams explicitly. If
        provided, overrides the threshold filter.

    Returns
    -------
    plotly.graph_objects.Figure
        A Sankey figure ready to display or export.
    """
    # ---- Decide which teams to show explicitly vs aggregate into "Other" ----
    if top_n_teams is not None:
        # Sort by probability of reaching R32 and take the top N.
        # Using R32 as the cutoff column gives a broader inclusion criterion
        # than using Champion alone, which would only highlight the favorites.
        sorted_teams = reach_matrix.sort_values("Round of 32", ascending=False)
        shown_teams = list(sorted_teams.head(top_n_teams).index)
    else:
        shown_teams = list(reach_matrix.index[
            reach_matrix["Round of 32"] >= threshold
        ])
        # Always include all teams above the threshold, sorted by champion
        # probability so the labels read sensibly top-to-bottom.
        shown_teams = sorted(shown_teams,
                              key=lambda t: -reach_matrix.loc[t, "Champion"])

    other_teams = [t for t in reach_matrix.index if t not in shown_teams]

    # ---- Build the Sankey node and link arrays ----
    # Nodes: for each shown team, one node per round. Plus an "Other" node
    # per round. Each node has a label and a positional column index.
    # We'll lay out columns horizontally and let Plotly auto-place within
    # columns vertically.

    labels = []
    node_colors = []
    node_positions_x = []  # x-coordinate (column position) for each node

    # Map (team, round_idx) -> node_index
    node_index = {}

    # Generate a color per team. Bigger teams get more saturated colors so
    # they stand out in the diagram. We use a simple sequential palette
    # keyed off Elo ranking among shown teams.
    palette = _generate_team_colors(shown_teams)

    n_rounds = len(reach_matrix.columns)

    # Build nodes column by column.
    for round_idx, round_col in enumerate(reach_matrix.columns):
        x_pos = round_idx / max(1, n_rounds - 1)  # spread columns evenly

        for team in shown_teams:
            node_index[(team, round_idx)] = len(labels)
            # Only show the team name on the first column (R32); on later
            # columns we just use a short version to avoid label clutter.
            label = team if round_idx == 0 else ""
            labels.append(label)
            node_colors.append(palette[team])
            node_positions_x.append(x_pos)

        if other_teams:
            node_index[("__OTHER__", round_idx)] = len(labels)
            label = "Other teams" if round_idx == 0 else ""
            labels.append(label)
            node_colors.append("rgba(150,150,150,0.4)")
            node_positions_x.append(x_pos)

    # Links: between consecutive columns. The thickness from team-in-round-k
    # to team-in-round-(k+1) is P(reach round k+1). Note that the link from
    # column k to column k+1 doesn't subtract anything — it just represents
    # the mass flowing forward, which is equal to P(reach round k+1). The
    # rest of the column-k mass terminates there (eliminated at that round).

    sources = []
    targets = []
    values = []
    link_colors = []

    for round_idx in range(n_rounds - 1):
        next_round_col = reach_matrix.columns[round_idx + 1]
        for team in shown_teams:
            prob_next = reach_matrix.loc[team, next_round_col]
            if prob_next > 0:
                sources.append(node_index[(team, round_idx)])
                targets.append(node_index[(team, round_idx + 1)])
                values.append(prob_next)
                # Slightly transparent version of the team color for the
                # link, so columns of nodes pop visually against the bands.
                link_colors.append(_make_translucent(palette[team]))

        if other_teams:
            # Sum the "Other" mass: probability that ANY non-shown team
            # reaches the next round.
            other_prob = reach_matrix.loc[other_teams, next_round_col].sum()
            if other_prob > 0:
                sources.append(node_index[("__OTHER__", round_idx)])
                targets.append(node_index[("__OTHER__", round_idx + 1)])
                values.append(other_prob)
                link_colors.append("rgba(150,150,150,0.3)")

    # ---- Construct the figure ----
    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",  # snap nodes to columns
        node=dict(
            label=labels,
            color=node_colors,
            x=node_positions_x,
            pad=8,
            thickness=18,
            line=dict(color="rgba(0,0,0,0.3)", width=0.5),
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=link_colors,
        ),
    )])

    fig.update_layout(
        title=dict(
            text=("2026 World Cup Simulation — Team Progress Through Rounds<br>"
                  "<sub>Band thickness = simulated probability of reaching that round</sub>"),
            x=0.5, xanchor="center",
        ),
        font=dict(size=11),
        height=900,
        margin=dict(l=20, r=20, t=80, b=20),
    )

    # Add round labels as annotations along the top.
    annotations = []
    for i, round_label in enumerate(ROUND_ORDER):
        annotations.append(dict(
            x=i / max(1, len(ROUND_ORDER) - 1),
            y=1.03,
            xref="paper", yref="paper",
            text=f"<b>{round_label}</b>",
            showarrow=False,
            font=dict(size=12, color="#333"),
        ))
    fig.update_layout(annotations=annotations)

    return fig


def _generate_team_colors(teams: List[str]) -> dict:
    """
    Generate a color per team for the Sankey diagram.

    The strategy: stronger teams (higher Elo) get distinctive saturated
    colors; weaker teams use a muted palette. This makes the visual hierarchy
    of the diagram match the actual probability hierarchy.
    """
    # Use a sequential colormap from plotly express for variety.
    import plotly.express as px
    palette_base = px.colors.qualitative.Bold + px.colors.qualitative.Vivid

    # Sort teams by Elo so the highest-Elo team gets the first color.
    teams_sorted_by_elo = sorted(teams, key=lambda t: -ELO_RATINGS[t])

    colors = {}
    for i, team in enumerate(teams_sorted_by_elo):
        colors[team] = palette_base[i % len(palette_base)]
    return colors


def _make_translucent(color: str, alpha: float = 0.35) -> str:
    """
    Convert a color spec to rgba(...) with given alpha.

    Plotly palettes use multiple formats: '#RRGGBB' hex strings as well as
    'rgb(r, g, b)' literal strings. We handle both so the function is robust
    across the qualitative palettes (Bold, Vivid, etc.) we mix together.
    """
    color = color.strip()
    if color.startswith("#"):
        rgb_hex = color[1:]
        r = int(rgb_hex[0:2], 16)
        g = int(rgb_hex[2:4], 16)
        b = int(rgb_hex[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    if color.startswith("rgb(") and color.endswith(")"):
        # Parse 'rgb(r, g, b)' format directly into an rgba spec.
        inner = color[4:-1]
        parts = [p.strip() for p in inner.split(",")]
        r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
        return f"rgba({r},{g},{b},{alpha})"
    # Fallback: return the original color (Plotly will still render it, just
    # without the intended transparency).
    return color


def build_group_advancement_chart(reach_matrix: pd.DataFrame) -> go.Figure:
    """
    Build a horizontal bar chart of P(advance from group) for each team,
    grouped by their tournament group.

    This is the most-asked-for chart in advance of the group stage: "what's
    my team's chance of getting out of the group?" The values are
    P(reach R32), which equals 1 - P(eliminated in group stage).
    """
    rows = []
    for group_letter, teams in GROUPS.items():
        for team in teams:
            rows.append({
                "Group": f"Group {group_letter}",
                "Team": team,
                "P(Advance) %": reach_matrix.loc[team, "Round of 32"] * 100,
            })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    # One bar per team, colored by group.
    for group_letter, group_df in df.groupby("Group"):
        fig.add_trace(go.Bar(
            x=group_df["P(Advance) %"],
            y=group_df["Team"],
            name=group_letter,
            orientation="h",
            text=group_df["P(Advance) %"].round(1).astype(str) + "%",
            textposition="outside",
        ))
    fig.update_layout(
        title="Probability of Advancing from Group Stage",
        xaxis_title="P(reach Round of 32), %",
        yaxis_title="",
        barmode="stack",
        height=900,
        showlegend=True,
        margin=dict(l=10, r=10, t=60, b=20),
    )
    fig.update_xaxes(range=[0, 105])
    return fig

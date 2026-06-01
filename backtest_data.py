"""
backtest_data.py — Historical reference data for model calibration.

Real pre-tournament Elo ratings (year-end snapshots from eloratings.net,
via the JGravier/soccer-elo dataset), group draws, and actual round-reached
results for the 2018 and 2022 World Cups. Year-end 2017 ratings proxy the
June-2018 field; year-end 2021 ratings proxy the November-2022 field. These
are the most recent complete snapshots before each tournament and are used
consistently across both, so the calibration is internally valid even though
the snapshots predate kickoff by 6-11 months.
"""

# Elo ratings keyed by team, grouped by the actual group draw.
ELO_2018 = {
    "Russia": 1698, "Saudi Arabia": 1567, "Egypt": 1658, "Uruguay": 1866,  # Group A
    "Portugal": 1994, "Spain": 2032, "Morocco": 1691, "Iran": 1800,  # Group B
    "France": 1989, "Australia": 1727, "Peru": 1881, "Denmark": 1841,  # Group C
    "Argentina": 1984, "Iceland": 1811, "Croatia": 1856, "Nigeria": 1699,  # Group D
    "Brazil": 2113, "Switzerland": 1866, "Costa Rica": 1745, "Serbia": 1770,  # Group E
    "Germany": 2109, "Mexico": 1848, "Sweden": 1825, "South Korea": 1760,  # Group F
    "Belgium": 1927, "Panama": 1671, "Tunisia": 1623, "England": 1933,  # Group G
    "Poland": 1842, "Senegal": 1751, "Colombia": 1926, "Japan": 1706,  # Group H
}

ELO_2022 = {
    "Qatar": 1663, "Ecuador": 1849, "Senegal": 1705, "Netherlands": 1929,  # Group A
    "England": 2032, "Iran": 1836, "USA": 1860, "Wales": 1836,  # Group B
    "Argentina": 2101, "Saudi Arabia": 1628, "Mexico": 1840, "Poland": 1770,  # Group C
    "France": 2114, "Australia": 1733, "Denmark": 1937, "Tunisia": 1640,  # Group D
    "Spain": 2037, "Costa Rica": 1618, "Germany": 1963, "Japan": 1760,  # Group E
    "Belgium": 2075, "Canada": 1785, "Morocco": 1766, "Croatia": 1858,  # Group F
    "Brazil": 2149, "Serbia": 1847, "Switzerland": 1934, "Cameroon": 1609,  # Group G
    "Portugal": 1973, "Ghana": 1604, "Uruguay": 1847, "South Korea": 1787,  # Group H
}

# Group draws (8 groups of 4, classic 32-team format).
GROUPS_2018 = {
    "A": [
        "Russia",
        "Saudi Arabia",
        "Egypt",
        "Uruguay"
    ],
    "B": [
        "Portugal",
        "Spain",
        "Morocco",
        "Iran"
    ],
    "C": [
        "France",
        "Australia",
        "Peru",
        "Denmark"
    ],
    "D": [
        "Argentina",
        "Iceland",
        "Croatia",
        "Nigeria"
    ],
    "E": [
        "Brazil",
        "Switzerland",
        "Costa Rica",
        "Serbia"
    ],
    "F": [
        "Germany",
        "Mexico",
        "Sweden",
        "South Korea"
    ],
    "G": [
        "Belgium",
        "Panama",
        "Tunisia",
        "England"
    ],
    "H": [
        "Poland",
        "Senegal",
        "Colombia",
        "Japan"
    ]
}

GROUPS_2022 = {
    "A": [
        "Qatar",
        "Ecuador",
        "Senegal",
        "Netherlands"
    ],
    "B": [
        "England",
        "Iran",
        "USA",
        "Wales"
    ],
    "C": [
        "Argentina",
        "Saudi Arabia",
        "Mexico",
        "Poland"
    ],
    "D": [
        "France",
        "Australia",
        "Denmark",
        "Tunisia"
    ],
    "E": [
        "Spain",
        "Costa Rica",
        "Germany",
        "Japan"
    ],
    "F": [
        "Belgium",
        "Canada",
        "Morocco",
        "Croatia"
    ],
    "G": [
        "Brazil",
        "Serbia",
        "Switzerland",
        "Cameroon"
    ],
    "H": [
        "Portugal",
        "Ghana",
        "Uruguay",
        "South Korea"
    ]
}

# Actual round reached by each team (elimination-stage semantics).
RESULTS_2018 = {
    "France": "Champion",
    "Croatia": "Final",
    "Belgium": "Semi-Final",
    "England": "Semi-Final",
    "Uruguay": "Quarter-Final",
    "Brazil": "Quarter-Final",
    "Russia": "Quarter-Final",
    "Sweden": "Quarter-Final",
    "Spain": "Round of 16",
    "Denmark": "Round of 16",
    "Mexico": "Round of 16",
    "Japan": "Round of 16",
    "Argentina": "Round of 16",
    "Portugal": "Round of 16",
    "Switzerland": "Round of 16",
    "Colombia": "Round of 16",
    "Egypt": "Group",
    "Saudi Arabia": "Group",
    "Morocco": "Group",
    "Iran": "Group",
    "Peru": "Group",
    "Australia": "Group",
    "Iceland": "Group",
    "Nigeria": "Group",
    "Costa Rica": "Group",
    "Serbia": "Group",
    "Germany": "Group",
    "South Korea": "Group",
    "Tunisia": "Group",
    "Panama": "Group",
    "Poland": "Group",
    "Senegal": "Group"
}

RESULTS_2022 = {
    "Argentina": "Champion",
    "France": "Final",
    "Croatia": "Semi-Final",
    "Morocco": "Semi-Final",
    "Netherlands": "Quarter-Final",
    "Brazil": "Quarter-Final",
    "Portugal": "Quarter-Final",
    "England": "Quarter-Final",
    "USA": "Round of 16",
    "Australia": "Round of 16",
    "Japan": "Round of 16",
    "Senegal": "Round of 16",
    "Switzerland": "Round of 16",
    "Spain": "Round of 16",
    "Poland": "Round of 16",
    "South Korea": "Round of 16",
    "Qatar": "Group",
    "Ecuador": "Group",
    "Iran": "Group",
    "Wales": "Group",
    "Saudi Arabia": "Group",
    "Mexico": "Group",
    "Denmark": "Group",
    "Tunisia": "Group",
    "Costa Rica": "Group",
    "Germany": "Group",
    "Belgium": "Group",
    "Canada": "Group",
    "Serbia": "Group",
    "Cameroon": "Group",
    "Ghana": "Group",
    "Uruguay": "Group"
}

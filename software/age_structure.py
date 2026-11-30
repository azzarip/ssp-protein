"""Age-sex composition factor for projected protein intake.

GDD reports 2018 intake for each country by age group and sex (urbanicity and
education at the marginal code 999). Wittgenstein v3.0 projects population by
five-year age group and sex for each SSP. The factor for country c, SSP s and
year t is the population-weighted mean of the 2018 stratum intakes under the
projected age-sex structure, relative to the same mean under the 2020
structure:

    F_cs(t) = sum_g w_cs(g, t) d_c(g) / sum_g w_cs(g, 2020) d_c(g)

w is the population share of age-sex group g and d_c(g) is GDD 2018 intake
in that group. F is 1 up to 2020. Multiplying projected intake by F holds
intake within each age-sex group at its income-driven path and lets only the
population mix change the national mean.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path

from gdp_per_capita import NAME_TO_STUDY, study_iso, wcde_rows

BASE = 2020
GDD_YEAR = 2018
ALL = 999
SEX = {"Male": 0, "Female": 1}

# GDD age-group midpoints -> Wittgenstein five-year groups. The under-fives are
# split by GDD into 0-1, 1-2 and 2-4 years and are merged with weights 1, 1, 3.
UNDER_FIVE = {0.5: 1.0, 1.5: 1.0, 3.5: 3.0}


def wcde_group(age: str) -> str:
    return "95--99" if age == "100+" else age


def _gdd_group(midpoint: float) -> str:
    if midpoint in UNDER_FIVE:
        return "0--4"
    low = int(midpoint - 2.5)
    return f"{low}--{low + 4}"


def stratum_intake(db_path: Path) -> dict[str, dict[tuple[str, int], float]]:
    """iso3 -> (Wittgenstein age group, female) -> GDD 2018 intake, g/day."""
    query = """
        SELECT iso3, age, female, median FROM total_proteins
        WHERE year = ? AND urban = ? AND edu = ? AND age <> ? AND female <> ?
    """
    sums: dict[str, dict[tuple[str, int], list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    with sqlite3.connect(db_path) as con:
        for iso, age, female, median in con.execute(query, (GDD_YEAR, ALL, ALL, ALL, ALL)):
            weight = UNDER_FIVE.get(age, 1.0)
            cell = sums[iso][(_gdd_group(age), int(female))]
            cell[0] += weight * median
            cell[1] += weight
    return {iso: {key: s / w for key, (s, w) in cells.items()} for iso, cells in sums.items()}


def factors(population_path: Path, db_path: Path, countries: set[str]) -> dict[tuple[str, int, int], float]:
    """(iso3, scenario, year) -> F for every Wittgenstein year from 2020 on."""
    by_name = study_iso(db_path)
    intake = stratum_intake(db_path)
    missing = sorted(countries - set(intake))
    if missing:
        raise ValueError(f"no GDD age-sex intake for {', '.join(missing)}")
    groups = {key for cells in intake.values() for key in cells}
    if len(groups) != 2 * 20:
        raise ValueError(f"expected 20 age groups by 2 sexes, got {len(groups)}")

    weighted: dict[tuple[str, int, int], float] = defaultdict(float)
    people: dict[tuple[str, int, int], float] = defaultdict(float)
    for scenario, area, year, age, sex, value in wcde_rows(population_path):
        if age == "All" or sex == "Both" or int(year) < BASE:
            continue
        name = area.strip()
        iso = by_name.get(NAME_TO_STUDY.get(name, name))
        if iso not in countries:
            continue
        key = (iso, int(scenario.removeprefix("SSP")), int(year))
        weighted[key] += float(value) * intake[iso][(wcde_group(age), SEX[sex])]
        people[key] += float(value)

    mean = {key: weighted[key] / people[key] for key in weighted if people[key] > 0}
    out = {key: value / mean[(key[0], key[1], BASE)] for key, value in mean.items()}
    for iso in countries:
        for scenario in range(1, 6):
            if (iso, scenario, BASE) not in out:
                raise ValueError(f"no {BASE} age-sex structure for {iso} SSP{scenario}")
    return out

"""Paths and the loaders shared by the protein-demand scripts.

Wittgenstein shares use ``wcde_rows``. Historical shares are SSP2. The 2018
wave is not in that file, so callers substitute 2020 and record the choice.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from gdp_per_capita import NAME_TO_STUDY, study_iso, wcde_rows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RESULTS = ROOT / "results" / "model"
NEW = ROOT / "new"

GDD_YEARS = (1990, 1995, 2000, 2005, 2010, 2015, 2018)
# 12.5 through 72.5 is the 2,000 kcal GDD band. 77.5 and above is 1,700.
_STD_AGES = {round(12.5 + 5 * i, 1) for i in range(13)}
EXPECTED_AGES = {0.5, 1.5, 3.5, 7.5, *_STD_AGES, 77.5, 82.5, 87.5, 92.5, 97.5}
SHARE_YEARS = set(GDD_YEARS) | set(range(2020, 2101, 5))
GROUPS = [f"{lo}--{lo + 4}" for lo in range(0, 100, 5)] + ["100+"]


def standard_energy(age: float) -> float:
    """GDD standard energy (kcal/day) for one age-group midpoint. Section 0."""
    age = round(float(age), 1)
    if age == 0.5:
        return 700.0
    if age == 1.5:
        return 1000.0
    if age == 3.5:
        return 1300.0
    if age == 7.5 or age >= 77.5:
        return 1700.0
    if 12.5 <= age <= 72.5:
        return 2000.0
    raise KeyError(age)


def study_isos(panel: Path | None = None) -> list[str]:
    """The 2018 panel, one iso3 per study country, in file order."""
    found = []
    seen = set()
    with (panel or DATA / "panel.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["scenario"] == "1" and row["year"] == "2018" and row["iso3"] not in seen:
                seen.add(row["iso3"])
                found.append(row["iso3"])
    if len(found) < 100:
        raise ValueError(f"panel 2018 has only {len(found)} countries")
    return found


def share_year(year: int) -> int:
    """Wittgenstein year used for a GDD wave. 2018 is not in the file."""
    return year if year in SHARE_YEARS and year != 2018 else 2020


def load_shares(path: Path, isos: set[str], years: set[int] | None = None):
    """(iso, ssp, year) -> {(group, female): share} and the same key -> persons.

    Returns the largest absolute share gap between SSP1 and SSP2 on historical
    years, so the caller can record whether history is shared.
    """
    years = SHARE_YEARS if years is None else years
    by_name = study_iso(DATA / "gdd.db")
    cells: dict[tuple, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
    for scenario, area, year, age, sex, value in wcde_rows(path):
        if age == "All" or sex not in ("Male", "Female"):
            continue
        yr = int(year)
        if yr not in years:
            continue
        name = area.strip()
        iso = by_name.get(NAME_TO_STUDY.get(name, name))
        if iso not in isos:
            continue
        group = age
        cells[(iso, int(scenario.removeprefix("SSP")), yr)][(group, 0 if sex == "Male" else 1)] += float(value)

    shares = {}
    people = {}
    for key, weights in cells.items():
        total = sum(weights.values())
        if total <= 0:
            continue
        shares[key] = {group: weight / total for group, weight in weights.items()}
        people[key] = total * 1000.0

    gap = 0.0
    for iso in isos:
        for year in (1990, 1995, 2000, 2005, 2010, 2015, 2020):
            left, right = shares.get((iso, 1, year)), shares.get((iso, 2, year))
            if not left or not right:
                continue
            for group in set(left) | set(right):
                gap = max(gap, abs(left.get(group, 0.0) - right.get(group, 0.0)))
    return shares, people, gap


def annual_income(path: Path | None = None) -> dict[tuple[str, int], float]:
    """World Bank GDP per capita, 2017 PPP, keyed by (iso3, year)."""
    out = {}
    with (path or DATA / "gdp_ppp_2017int_full.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        years = [name for name in reader.fieldnames if name.isdigit()]
        for row in reader:
            iso = row["iso3"]
            for year in years:
                raw = row[year].strip()
                if raw:
                    out[(iso, int(year))] = float(raw)
    return out


def read_supply(path: Path | None = None) -> dict[tuple[str, int], dict[str, str]]:
    out = {}
    with (path or RESULTS / "supply_panel.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(row["iso3"], int(row["year"]))] = row
    return out


def fnum(row: dict, key: str) -> float | None:
    raw = row.get(key, "")
    if raw is None or raw == "":
        return None
    return float(raw)

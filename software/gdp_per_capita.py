"""GDP per capita, PPP, from OECD ENV-Growth 2025 totals and Wittgenstein v3.0 population.

``gdp_oecd_envgrowth2025.csv`` is the IIASA SSP database export (IAMC format) of
model ``OECD ENV-Growth 2025``, variable ``GDP|PPP``. Only the rows in billion
2017 US dollars are read. Scenario ``Historical Reference`` gives 1980–2025;
SSP1–SSP5 give 2025–2100. Years up to 2020 come from the historical rows, so
they are the same in every SSP; 2025 onward comes from each SSP.

``wcde_v3_age_sex.csv`` is the Wittgenstein Centre Data Explorer v3.0 export of
population in thousands by SSP, area, year, five-year age group and sex. The
national total is the row with Age ``All`` and Sex ``Both``. Per capita is

    gdp_pc_ppp = gdp_billion * 1e9 / (population_thousands * 1e3)

Names that differ from the study's ``countries`` table are listed in
``NAME_TO_STUDY``.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from typing import NamedTuple

MODEL = "OECD ENV-Growth 2025"
UNIT = "billion USD_2017/yr"
HISTORY = "Historical Reference"
FIRST_SSP_YEAR = 2025
YEARS = tuple(range(2010, 2101, 5))
SCENARIOS = (1, 2, 3, 4, 5)
WCDE_HEADER = ["Scenario", "Area", "Year", "Age", "Sex", "Population"]

# OECD and Wittgenstein names -> names in gdd.db countries.
NAME_TO_STUDY = {
    "Bahamas": "The Bahamas",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Brunei Darussalam": "Brunei",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Czechia": "Czech Republic",
    "Eswatini": "Swaziland",
    "Gambia": "The Gambia",
    "Iran (Islamic Republic of)": "Iran",
    "Lao People's Democratic Republic": "Laos",
    "Libyan Arab Jamahiriya": "Libya",
    "Micronesia": "Federated States of Micronesia",
    "Micronesia (Federated States of)": "Federated States of Micronesia",
    "North Macedonia": "Macedonia",
    "Occupied Palestinian Territory": "Palestine",
    "Republic of Korea": "South Korea",
    "Republic of Moldova": "Moldova",
    "Russian Federation": "Russia",
    "Syrian Arab Republic": "Syria",
    "Taiwan Province of China": "Taiwan",
    "The former Yugoslav Republic of Macedonia": "Macedonia",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United Republic of Tanzania": "Tanzania",
    "United States of America": "United States",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Viet Nam": "Vietnam",
}

COLUMNS = (
    "iso3",
    "scenario",
    "year",
    "gdp_billion_ppp",
    "population",
    "gdp_pc_ppp",
)


class GdpPc(NamedTuple):
    iso3: str
    scenario: int
    year: int
    gdp_billion_ppp: float
    population: int
    gdp_pc_ppp: float


def study_iso(db_path: Path) -> dict[str, str]:
    with sqlite3.connect(db_path) as con:
        return {name: iso for iso, name in con.execute("SELECT iso3, name FROM countries")}


def _iso(name: str, by_name: dict[str, str]) -> str | None:
    name = name.strip()
    return by_name.get(NAME_TO_STUDY.get(name, name))


def wcde_rows(path: Path):
    """Data rows of a Wittgenstein Data Explorer export, after its preamble."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if row == WCDE_HEADER:
                break
        else:
            raise ValueError(f"no {WCDE_HEADER} header in {path}")
        for row in reader:
            if len(row) == len(WCDE_HEADER):
                yield row


def population_totals(path: Path, by_name: dict[str, str]) -> dict[tuple[str, int, int], float]:
    """(iso3, scenario, year) -> national population, persons."""
    out = {}
    for scenario, area, year, age, sex, value in wcde_rows(path):
        if age != "All" or sex != "Both":
            continue
        iso = _iso(area, by_name)
        if iso is not None:
            out[(iso, int(scenario.removeprefix("SSP")), int(year))] = float(value) * 1000
    return out


def oecd_gdp(path: Path, by_name: dict[str, str]) -> dict[tuple[str, int, int], float]:
    """(iso3, scenario, year) -> GDP, billion 2017 PPP dollars."""
    history: dict[str, dict[int, float]] = {}
    paths: dict[tuple[str, int], dict[int, float]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            if record["model"] != MODEL or record["variable"] != "GDP|PPP" or record["unit"] != UNIT:
                continue
            iso = _iso(record["region"], by_name)
            if iso is None:
                continue
            series = {int(k): float(v) for k, v in record.items() if k.isdigit() and v.strip()}
            if record["scenario"] == HISTORY:
                history[iso] = series
            else:
                paths[(iso, int(record["scenario"].removeprefix("SSP")))] = series
    out = {}
    for (iso, scenario), series in paths.items():
        for year in YEARS:
            source = series if year >= FIRST_SSP_YEAR else history.get(iso, {})
            if year in source:
                out[(iso, scenario, year)] = source[year]
    return out


def gdp_per_capita(oecd_path: Path, population_path: Path, db_path: Path) -> list[GdpPc]:
    """One row per study country, SSP, and year present in both files."""
    by_name = study_iso(db_path)
    population = population_totals(population_path, by_name)
    rows = [
        GdpPc(iso, scenario, year, gdp, round(population[(iso, scenario, year)]),
              gdp * 1e9 / population[(iso, scenario, year)])
        for (iso, scenario, year), gdp in oecd_gdp(oecd_path, by_name).items()
        if population.get((iso, scenario, year), 0) > 0 and gdp > 0
    ]
    rows.sort(key=lambda row: (row.iso3, row.scenario, row.year))
    _check(rows)
    return rows


def _check(rows: list[GdpPc]) -> None:
    keys = {(row.iso3, row.scenario, row.year) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate country-scenario-year")
    if any(row.gdp_pc_ppp <= 0 for row in rows):
        raise ValueError("non-positive GDP per capita")
    years = {row.year for row in rows}
    if not years or years - set(YEARS):
        raise ValueError(f"unexpected years {sorted(years)}")


def missing_study_countries(rows: list[GdpPc], db_path: Path) -> list[str]:
    present = {row.iso3 for row in rows}
    return sorted(set(study_iso(db_path).values()) - present)


def write_csv(rows: list[GdpPc], dest) -> None:
    writer = csv.writer(dest)
    writer.writerow(COLUMNS)
    writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oecd", type=Path, help="gdp_oecd_envgrowth2025.csv")
    parser.add_argument("population", type=Path, help="wcde_v3_age_sex.csv")
    parser.add_argument("db", type=Path, help="gdd.db, for the study country names")
    parser.add_argument("-o", "--out", type=Path, help="CSV path (default: stdout)")
    args = parser.parse_args(argv)
    for path in (args.oecd, args.population, args.db):
        if not path.is_file():
            parser.error(f"not found: {path}")

    rows = gdp_per_capita(args.oecd, args.population, args.db)
    if args.out is None:
        write_csv(rows, sys.stdout)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as handle:
            write_csv(rows, handle)
    missing = missing_study_countries(rows, args.db)
    print(
        f"{len(rows)} rows, {len({r.iso3 for r in rows})} countries, "
        f"no per capita for {', '.join(missing) if missing else 'none'}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

"""Analysis panel in 2017 PPP dollars.

Historical income is World Bank GDP per capita, constant 2017 international
dollars. From 2020 onward each SSP keeps that country's WDI level in a base
year and applies OECD per-capita growth:

    gdp_pc(t) = WDI_base * OECD_pc(t) / OECD_pc(base)

OECD_pc is OECD ENV-Growth 2025 GDP divided by Wittgenstein v3.0 population,
so any level difference between the two dollar series cancels in the ratio.
The base year is 2015. Wittgenstein v3.0 starts in 2020 for a few small
countries; their base year is 2020. 2018 stays on observed WDI. Protein is the
GDD national median on the seven dietary waves. Population is blank where the
Wittgenstein file has no year.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gdp_per_capita import gdp_per_capita
from read_protein import national_protein

HIST_YEARS = (1990, 1995, 2000, 2005, 2010, 2015, 2018)
BASE_YEARS = (2015, 2020)
PROJ_YEARS = tuple(range(2020, 2101, 5))
SCENARIOS = (1, 2, 3, 4, 5)

# No World Bank 2017 PPP series, or no OECD and Wittgenstein path through 2100.
EXCLUDED = frozenset({
    "CUB", "ERI", "SSD", "SYR", "TWN", "VEN", "YEM",
    "AFG", "DMA", "MHL", "PSE",
})

COLUMNS = (
    "iso3",
    "scenario",
    "year",
    "gdp_pc_ppp_2017",
    "population",
    "protein_g_per_day",
    "income_source",
)


class PanelRow(NamedTuple):
    iso3: str
    scenario: int
    year: int
    gdp_pc_ppp_2017: float
    population: int | None
    protein_g_per_day: float | None
    income_source: str


def _wdi(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            series = {}
            for year in sorted({*HIST_YEARS, *BASE_YEARS}):
                raw = record.get(str(year), "").strip()
                if raw:
                    series[year] = float(raw)
            if series:
                out[record["iso3"]] = series
    return out


def base_year(iso: str, income: dict[str, dict[int, float]], oecd: dict) -> int | None:
    """First base year with WDI income and OECD per capita in every SSP."""
    for year in BASE_YEARS:
        if year in income.get(iso, {}) and all((iso, s, year) in oecd for s in SCENARIOS):
            return year
    return None


def build_panel(
    db_path: Path,
    wdi_path: Path,
    oecd_path: Path,
    population_path: Path,
) -> list[PanelRow]:
    """Study-country panel: WDI history, OECD growth after the base year, GDD protein."""
    income = _wdi(wdi_path)
    protein = {(row.iso3, row.year): row.protein_g_per_day for row in national_protein(db_path)}
    oecd = {
        (row.iso3, row.scenario, row.year): row
        for row in gdp_per_capita(oecd_path, population_path, db_path)
    }
    countries = sorted({iso for iso, _year in protein})
    rows: list[PanelRow] = []
    for iso in countries:
        if iso in EXCLUDED or iso not in income:
            continue
        series = income[iso]
        base = base_year(iso, income, oecd)
        for scenario in SCENARIOS:
            for year in HIST_YEARS:
                if year not in series:
                    continue
                pop_row = oecd.get((iso, scenario, year))
                rows.append(
                    PanelRow(
                        iso3=iso,
                        scenario=scenario,
                        year=year,
                        gdp_pc_ppp_2017=series[year],
                        population=None if pop_row is None else pop_row.population,
                        protein_g_per_day=protein.get((iso, year)),
                        income_source="wdi",
                    )
                )
            if base is None:
                continue
            anchor_oecd = oecd[(iso, scenario, base)].gdp_pc_ppp
            for year in PROJ_YEARS:
                projected = oecd.get((iso, scenario, year))
                if projected is None:
                    continue
                rows.append(
                    PanelRow(
                        iso3=iso,
                        scenario=scenario,
                        year=year,
                        gdp_pc_ppp_2017=series[base] * projected.gdp_pc_ppp / anchor_oecd,
                        population=projected.population,
                        protein_g_per_day=None,
                        income_source="oecd_indexed",
                    )
                )
    _check(rows, income, oecd)
    return rows


def _check(
    rows: list[PanelRow],
    income: dict[str, dict[int, float]],
    oecd: dict,
) -> None:
    seen = {(row.iso3, row.scenario, row.year) for row in rows}
    if len(seen) != len(rows):
        raise ValueError("duplicate country-scenario-year")
    countries = {row.iso3 for row in rows}
    for scenario in SCENARIOS:
        unprojected = countries - {row.iso3 for row in rows if row.scenario == scenario and row.year == PROJ_YEARS[-1]}
        if unprojected:
            raise ValueError(f"no SSP{scenario} path to {PROJ_YEARS[-1]} for {', '.join(sorted(unprojected))}")
    for row in rows:
        if row.gdp_pc_ppp_2017 <= 0:
            raise ValueError(f"non-positive income for {row.iso3} {row.year}")
        if row.year in HIST_YEARS and row.income_source != "wdi":
            raise ValueError(f"historical year {row.year} is not WDI")
        if row.year >= PROJ_YEARS[0]:
            base = base_year(row.iso3, income, oecd)
            expected = (
                income[row.iso3][base]
                * oecd[(row.iso3, row.scenario, row.year)].gdp_pc_ppp
                / oecd[(row.iso3, row.scenario, base)].gdp_pc_ppp
            )
            if abs(row.gdp_pc_ppp_2017 - expected) > 1e-6 * expected:
                raise ValueError(f"index broken for {row.iso3} SSP{row.scenario} {row.year}")
            if row.year == base and abs(row.gdp_pc_ppp_2017 - income[row.iso3][base]) > 1e-6:
                raise ValueError(f"{base} is not WDI for {row.iso3}")


def write_csv(rows: list[PanelRow], dest) -> None:
    writer = csv.writer(dest)
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow(
            [
                row.iso3,
                row.scenario,
                row.year,
                row.gdp_pc_ppp_2017,
                "" if row.population is None else row.population,
                "" if row.protein_g_per_day is None else row.protein_g_per_day,
                row.income_source,
            ]
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("wdi", type=Path, help="gdp_ppp_2017int_full.csv")
    parser.add_argument("oecd", type=Path, help="gdp_oecd_envgrowth2025.csv")
    parser.add_argument("population", type=Path, help="wcde_v3_age_sex.csv")
    parser.add_argument("-o", "--out", type=Path)
    args = parser.parse_args(argv)
    for path in (args.db, args.wdi, args.oecd, args.population):
        if not path.is_file():
            parser.error(f"not found: {path}")

    rows = build_panel(args.db, args.wdi, args.oecd, args.population)
    if args.out is None:
        write_csv(rows, sys.stdout)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as handle:
            write_csv(rows, handle)
    projected = {row.iso3 for row in rows if row.year == 2100}
    print(
        f"{len(rows)} rows, {len({r.iso3 for r in rows})} countries, "
        f"{len(projected)} with a 2100 projection",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

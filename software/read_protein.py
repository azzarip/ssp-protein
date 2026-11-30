"""Read national total-protein intake from the GDD extract in gdd.db.

The Global Dietary Database stores intake stratified by age, sex, urbanicity,
and education. Code 999 on each of those columns is the marginal for the whole
population, already aggregated by GDD. This script returns that cell only.

Do not average the stratified rows. They are not a substitute for the 999 cell.

Years in this extract are the GDD waves 1990, 1995, 2000, 2005, 2010, 2015,
and 2018, not an annual panel. ``protein_g_per_day`` is the published median
intake in grams per person per day, with the published 95% interval.

``countries`` is this study's lookup (name and the seven regions used in the
paper). ``total_proteins`` is the GDD extract. Region on the two tables matches
for every country in the 999 cell.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from typing import NamedTuple

# GDD marginal code: all ages, both sexes, urban and rural, all education.
ALL = 999

GDD_YEARS = (1990, 1995, 2000, 2005, 2010, 2015, 2018)

COLUMNS = (
    "iso3",
    "country",
    "region",
    "year",
    "protein_g_per_day",
    "lower_95",
    "upper_95",
)


class Intake(NamedTuple):
    iso3: str
    country: str
    region: str
    year: int
    protein_g_per_day: float
    lower_95: float
    upper_95: float


def national_protein(db_path: Path) -> list[Intake]:
    """One row per country and GDD year, whole-population total protein."""
    query = """
        SELECT
            c.iso3,
            c.name,
            c.region,
            p.year,
            p.median,
            p.lowerci_95,
            p.upperci_95
        FROM total_proteins AS p
        JOIN countries AS c ON c.iso3 = p.iso3
        WHERE p.age = ?
          AND p.female = ?
          AND p.urban = ?
          AND p.edu = ?
        ORDER BY c.iso3, p.year
    """
    with sqlite3.connect(db_path) as con:
        rows = [
            Intake(
                iso3=iso3,
                country=country,
                region=region,
                year=int(year),
                protein_g_per_day=float(median),
                lower_95=float(lower),
                upper_95=float(upper),
            )
            for iso3, country, region, year, median, lower, upper in con.execute(
                query, (ALL, ALL, ALL, ALL)
            )
        ]
        n_countries = con.execute("SELECT COUNT(*) FROM countries").fetchone()[0]

    _check(rows, n_countries)
    return rows


def _check(rows: list[Intake], n_countries: int) -> None:
    expected = n_countries * len(GDD_YEARS)
    if len(rows) != expected:
        raise ValueError(
            f"expected {expected} country-years ({n_countries} countries x "
            f"{len(GDD_YEARS)} GDD years), got {len(rows)}"
        )
    seen = {(r.iso3, r.year) for r in rows}
    if len(seen) != len(rows):
        raise ValueError("duplicate country-year in the national extract")
    years = {r.year for r in rows}
    if years != set(GDD_YEARS):
        raise ValueError(f"years {sorted(years)} != GDD waves {list(GDD_YEARS)}")
    bad = [r for r in rows if not (r.lower_95 <= r.protein_g_per_day <= r.upper_95)]
    if bad:
        raise ValueError(f"{len(bad)} rows have a median outside the 95% interval")
    if any(r.protein_g_per_day <= 0 for r in rows):
        raise ValueError("non-positive protein intake")


def write_csv(rows: list[Intake], dest) -> None:
    writer = csv.writer(dest)
    writer.writerow(COLUMNS)
    writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="path to gdd.db")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        help="CSV path (default: stdout)",
    )
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"database not found: {args.db}")

    rows = national_protein(args.db)
    if args.out is None:
        write_csv(rows, sys.stdout)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            write_csv(rows, f)
    countries = len({r.iso3 for r in rows})
    print(
        f"{len(rows)} rows, {countries} countries, years {GDD_YEARS[0]}-{GDD_YEARS[-1]}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

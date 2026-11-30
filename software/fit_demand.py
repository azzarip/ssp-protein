"""Protein demand for the five SSPs.

One equation for every scenario. The SSPs differ only through their GDP and
population paths. Y is GDP per capita in 2017 international dollars. log is
natural. c is a country.

    D_c(year) = D_c(2018) + b * (g(log Y_c(year)) - g(log Y_c(2018)))
    g(x)      = min(x, k)

Intake is anchored to each country's observed 2018 value. Income moves it at
b grams per day per log-point below the knot k and not at all above it.

b is the within-country slope: country fixed effects, standard errors
clustered by country. k is chosen on a grid of incomes by the smallest
residual sum of squares. Two diagnostics are reported next to b and are not
used in the projection: the slope above the knot when it is left free, and b
with year fixed effects added.

There is no time term. Seven dietary waves do not identify a time path of the
income slope, and any such path would be extrapolated 82 years.

The age_sex columns multiply the projection by the age-sex composition factor
of age_structure.py, so the projected population mix shifts national intake.

Historical intake and income do not depend on the SSP. The panel stores
that history once per scenario, so every estimate uses a single copy.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import age_structure

ANCHOR_YEAR = 2018
HORIZON = 2100
SCENARIOS = ("1", "2", "3", "4", "5")
FORMULA = "anchored_plateau"
KNOT_GRID = np.log(np.arange(5000, 40001, 1000, dtype=float))

FIT_COLUMNS = (
    "scenario",
    "formula",
    "region",
    "parameter",
    "estimate",
    "std_error",
)
PROJECTION_COLUMNS = (
    "iso3",
    "region",
    "scenario",
    "year",
    "gdp_pc_ppp_2017",
    "population",
    "protein_g_per_day",
    "protein_hat_g_per_day",
    "income_coefficient",
    "demand_million_tonnes",
    "age_sex_factor",
    "protein_hat_age_sex_g_per_day",
    "demand_age_sex_million_tonnes",
)


class PlateauFit(NamedTuple):
    knot: float
    slope: float
    se_slope: float
    slope_above: float
    se_slope_above: float
    slope_year_fe: float
    se_slope_year_fe: float
    n: int
    countries: int
    rmse: float
    rmse_linear: float
    profile: tuple[tuple[float, float], ...]


def plateau(log_y, knot: float):
    return np.minimum(log_y, knot)


def _demean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, index = np.unique(groups, return_inverse=True)
    means = np.bincount(index, weights=values) / np.bincount(index)
    return values - means[index]


def within(columns: list[np.ndarray], y: np.ndarray, country: np.ndarray):
    """Country fixed effects by demeaning. Standard errors clustered by country.

    Returns coefficients, standard errors, and the residual sum of squares.
    """
    x = np.column_stack([_demean(np.asarray(c, float), country) for c in columns])
    yd = _demean(y, country)
    n, k = x.shape
    if np.linalg.matrix_rank(x) < k:
        raise ValueError(f"within regression is not identified on {n} rows")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ yd
    residual = yd - x @ beta
    meat = np.zeros((k, k))
    groups = np.unique(country)
    for group in groups:
        keep = country == group
        score = x[keep].T @ residual[keep]
        meat += np.outer(score, score)
    g = groups.size
    scale = g / (g - 1) * (n - 1) / (n - k)
    cov = scale * xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(cov)), float(residual @ residual)


def estimate_plateau(
    log_y: np.ndarray,
    y: np.ndarray,
    country: np.ndarray,
    year: np.ndarray,
    grid: np.ndarray = KNOT_GRID,
) -> PlateauFit:
    profile = tuple(
        (float(knot), within([plateau(log_y, knot)], y, country)[2]) for knot in grid
    )
    knot = min(profile, key=lambda row: row[1])[0]
    (slope,), (se_slope,), sse = within([plateau(log_y, knot)], y, country)

    free, se_free, _ = within(
        [plateau(log_y, knot), np.maximum(log_y - knot, 0.0)], y, country
    )
    years = sorted(set(year.tolist()))[1:]
    dummies = [(year == value).astype(float) for value in years]
    year_fe, se_year_fe, _ = within([plateau(log_y, knot), *dummies], y, country)
    _, _, sse_linear = within([log_y], y, country)

    return PlateauFit(
        knot=knot,
        slope=float(slope),
        se_slope=float(se_slope),
        slope_above=float(free[1]),
        se_slope_above=float(se_free[1]),
        slope_year_fe=float(year_fe[0]),
        se_slope_year_fe=float(se_year_fe[0]),
        n=int(y.size),
        countries=int(np.unique(country).size),
        rmse=float(np.sqrt(sse / y.size)),
        rmse_linear=float(np.sqrt(sse_linear / y.size)),
        profile=profile,
    )


def anchored_prediction(
    fit: PlateauFit, log_y, anchor_protein, anchor_log_y
) -> tuple[np.ndarray, np.ndarray]:
    log_y = np.asarray(log_y, float)
    hat = anchor_protein + fit.slope * (
        plateau(log_y, fit.knot) - plateau(np.asarray(anchor_log_y, float), fit.knot)
    )
    coefficient = np.where(log_y < fit.knot, fit.slope, 0.0)
    return hat, coefficient


def _regions(db_path: Path) -> dict[str, str]:
    with sqlite3.connect(db_path) as con:
        found = dict(con.execute("SELECT iso3, region FROM countries"))
    if not found:
        raise ValueError(f"no countries in {db_path}")
    return found


def _read_panel(path: Path, region_of: dict[str, str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty panel: {path}")
    missing = sorted({row["iso3"] for row in rows if row["iso3"] not in region_of})
    if missing:
        raise ValueError(f"no region for {', '.join(missing)}")
    for row in rows:
        row["region"] = region_of[row["iso3"]]
    return rows


def _history(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One copy of 1990–2018. Protein and income are identical across SSPs."""
    return [
        row
        for row in rows
        if row["scenario"] == "1"
        and row["income_source"] == "wdi"
        and row["protein_g_per_day"] != ""
    ]


def history_arrays(rows: list[dict[str, str]]):
    year = np.array([int(row["year"]) for row in rows])
    log_y = np.log([float(row["gdp_pc_ppp_2017"]) for row in rows])
    y = np.array([float(row["protein_g_per_day"]) for row in rows])
    country = np.array([row["iso3"] for row in rows])
    region = np.array([row["region"] for row in rows])
    return year, log_y, y, country, region


def _check_shared_history(rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
    for row in rows:
        if row["income_source"] != "wdi":
            continue
        grouped.setdefault((row["iso3"], row["year"]), {})[row["scenario"]] = (
            row["gdp_pc_ppp_2017"],
            row["protein_g_per_day"],
        )
    if not grouped:
        raise ValueError("panel has no historical rows")
    for key, by_scenario in grouped.items():
        if set(by_scenario) != set(SCENARIOS):
            raise ValueError(f"{key} is not stored for every SSP")
        if len(set(by_scenario.values())) != 1:
            raise ValueError(f"historical income or protein differs across SSPs for {key}")


def _check_known_curve() -> None:
    rng = np.random.default_rng(0)
    years = np.array([1990, 1995, 2000, 2005, 2010, 2015, 2018])
    countries = 60
    year = np.tile(years, countries)
    country = np.repeat(np.arange(countries).astype(str), years.size)
    start = np.repeat(rng.uniform(7.0, 10.5, countries), years.size)
    growth = np.repeat(rng.uniform(0.0, 0.04, countries), years.size)
    log_y = start + growth * (year - years[0])
    effect = np.repeat(rng.uniform(-20.0, 20.0, countries), years.size)
    knot, slope = np.log(15000.0), 9.0
    y = 60.0 + effect + slope * plateau(log_y, knot)
    fit = estimate_plateau(log_y, y, country, year)
    if abs(fit.knot - knot) > 1e-9 or abs(fit.slope - slope) > 1e-6:
        raise AssertionError(f"plateau curve not recovered: knot {np.exp(fit.knot)}, slope {fit.slope}")


def _finite(fit: PlateauFit) -> None:
    values = (
        fit.knot, fit.slope, fit.se_slope, fit.slope_above, fit.se_slope_above,
        fit.slope_year_fe, fit.se_slope_year_fe, fit.rmse,
    )
    if not all(np.isfinite(values)):
        raise ValueError(f"non-finite fit {fit}")


def fit_history(history: list[dict[str, str]]) -> PlateauFit:
    _check_known_curve()
    year, log_y, y, country, _region = history_arrays(history)
    fit = estimate_plateau(log_y, y, country, year)
    _finite(fit)
    if fit.knot in (KNOT_GRID[0], KNOT_GRID[-1]):
        print(f"warning: knot at the edge of the grid, {np.exp(fit.knot):.0f}", file=sys.stderr)
    return fit


def _anchors(history: list[dict[str, str]]) -> dict[str, tuple[float, float]]:
    found = {
        row["iso3"]: (float(row["protein_g_per_day"]), float(np.log(float(row["gdp_pc_ppp_2017"]))))
        for row in history
        if row["year"] == str(ANCHOR_YEAR)
    }
    missing = sorted({row["iso3"] for row in history} - set(found))
    if missing:
        raise ValueError(f"no {ANCHOR_YEAR} intake for {', '.join(missing)}")
    return found


def project(rows: list[dict[str, str]], fit: PlateauFit, anchors, age_sex) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row["iso3"] not in anchors:
            raise ValueError(f"no {ANCHOR_YEAR} anchor for {row['iso3']}")
        anchor_protein, anchor_log_y = anchors[row["iso3"]]
        log_y = float(np.log(float(row["gdp_pc_ppp_2017"])))
        hat, coefficient = anchored_prediction(fit, log_y, anchor_protein, anchor_log_y)
        hat, coefficient = float(hat), float(coefficient)
        year = int(row["year"])
        factor = 1.0 if year <= age_structure.BASE else age_sex[(row["iso3"], int(row["scenario"]), year)]
        tonnes = tonnes_age_sex = ""
        if row["population"] != "":
            tonnes = hat * float(row["population"]) * 365 / 1e12
            tonnes_age_sex = tonnes * factor
        out.append(
            {
                "iso3": row["iso3"],
                "region": row["region"],
                "scenario": row["scenario"],
                "year": row["year"],
                "gdp_pc_ppp_2017": row["gdp_pc_ppp_2017"],
                "population": row["population"],
                "protein_g_per_day": row["protein_g_per_day"],
                "protein_hat_g_per_day": hat,
                "income_coefficient": coefficient,
                "demand_million_tonnes": tonnes,
                "age_sex_factor": factor,
                "protein_hat_age_sex_g_per_day": hat * factor,
                "demand_age_sex_million_tonnes": tonnes_age_sex,
            }
        )
    return out


def _check_projections(rows: list[dict[str, str]], fit: PlateauFit) -> None:
    countries_2100: dict[str, set[str]] = {scenario: set() for scenario in SCENARIOS}
    for row in rows:
        coefficient = float(row["income_coefficient"])
        if coefficient not in (fit.slope, 0.0):
            raise ValueError(f"unexpected income coefficient {coefficient} for {row['iso3']}")
        if row["year"] == str(ANCHOR_YEAR):
            if abs(float(row["protein_hat_g_per_day"]) - float(row["protein_g_per_day"])) > 1e-9:
                raise ValueError(f"{row['iso3']} SSP{row['scenario']} does not reproduce its anchor")
        if row["year"] == str(HORIZON):
            countries_2100[row["scenario"]].add(row["iso3"])
    sizes = {len(countries) for countries in countries_2100.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"2100 country counts differ by SSP: {sizes}")


def _fit_rows(fit: PlateauFit) -> list[tuple]:
    rows = [
        ("knot_gdp_pc_ppp_2017", float(np.exp(fit.knot)), ""),
        ("slope_below_knot", fit.slope, fit.se_slope),
        ("slope_above_knot_free", fit.slope_above, fit.se_slope_above),
        ("slope_below_knot_year_fe", fit.slope_year_fe, fit.se_slope_year_fe),
        ("n", fit.n, ""),
        ("countries", fit.countries, ""),
        ("rmse_within_g_per_day", fit.rmse, ""),
        ("rmse_within_no_knot_g_per_day", fit.rmse_linear, ""),
    ]
    return [("all", FORMULA, "world", name, value, se) for name, value, se in rows]


def write_fit(fit: PlateauFit, dest) -> None:
    writer = csv.writer(dest)
    writer.writerow(FIT_COLUMNS)
    writer.writerows(_fit_rows(fit))


def write_profile(fit: PlateauFit, dest) -> None:
    writer = csv.writer(dest)
    writer.writerow(("knot_gdp_pc_ppp_2017", "sse"))
    for knot, sse in fit.profile:
        writer.writerow((f"{np.exp(knot):.0f}", f"{sse:.10g}"))


def write_scenario(rows: list[dict[str, str]], dest) -> None:
    writer = csv.DictWriter(dest, fieldnames=PROJECTION_COLUMNS)
    writer.writeheader()
    for row in rows:
        out = dict(row)
        for key in ("protein_hat_g_per_day", "income_coefficient", "demand_million_tonnes", "age_sex_factor",
                    "protein_hat_age_sex_g_per_day", "demand_age_sex_million_tonnes"):
            if out[key] != "":
                out[key] = f"{float(out[key]):.10g}"
        writer.writerow(out)


def load_history(panel: Path, db_path: Path):
    rows = _read_panel(panel, _regions(db_path))
    _check_shared_history(rows)
    history = _history(rows)
    if not history:
        raise ValueError("no historical protein rows")
    return rows, history


def fit_scenarios(panel: Path, db_path: Path, population: Path, out_dir: Path) -> PlateauFit:
    rows, history = load_history(panel, db_path)
    fit = fit_history(history)
    age_sex = age_structure.factors(population, db_path, {row["iso3"] for row in rows})
    projected = project(rows, fit, _anchors(history), age_sex)
    _check_projections(projected, fit)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "fit.csv").open("w", newline="") as handle:
        write_fit(fit, handle)
    with (out_dir / "knot_profile.csv").open("w", newline="") as handle:
        write_profile(fit, handle)
    for scenario in SCENARIOS:
        scenario_rows = [row for row in projected if row["scenario"] == scenario]
        with (out_dir / f"ssp{scenario}.csv").open("w", newline="") as handle:
            write_scenario(scenario_rows, handle)
    return fit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="panel.csv from build_panel.py")
    parser.add_argument("db", type=Path, help="gdd.db, for the region and age-sex intake of each country")
    parser.add_argument("population", type=Path, help="wcde_v3_age_sex.csv, for the age-sex factor")
    parser.add_argument("-o", "--out", type=Path, required=True, help="directory for fit.csv, knot_profile.csv and ssp1.csv–ssp5.csv")
    args = parser.parse_args(argv)
    for path in (args.panel, args.db, args.population):
        if not path.is_file():
            parser.error(f"not found: {path}")

    fit = fit_scenarios(args.panel, args.db, args.population, args.out)
    print(
        f"{FORMULA} n={fit.n} countries={fit.countries} knot={np.exp(fit.knot):.0f} "
        f"slope={fit.slope:.3f} (se {fit.se_slope:.3f}) "
        f"free slope above knot={fit.slope_above:.3f} "
        f"slope with year FE={fit.slope_year_fe:.3f} (se {fit.se_slope_year_fe:.3f}) "
        f"rmse={fit.rmse:.3f} (no knot {fit.rmse_linear:.3f})",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

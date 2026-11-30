"""Tables, figures, and numbers for the Supplementary Information.

The script reads the same panel and imports the same estimator as
fit_demand.py and backtest.py. Nothing written here feeds the projection.

    python software/si_analysis.py dataset/panel.csv dataset/gdd.db \\
        --wdi dataset/gdp_ppp_2017int_full.csv \\
        --oecd-pc dataset/gdp_pc_oecd.csv \\
        --population dataset/wcde_v3_age_sex.csv \\
        -o new/si

Outputs, under the output directory:

    figures/   PDF figures
    tables/    LaTeX tabular environments, one per file
    data/      CSV of every resampling and simulation draw
    numbers.tex  \\newcommand for every number quoted in the SI text

Sections, in the order of the SI:

    sample        sample composition, intake and income by region
    slopes        pooled, between and within log-income slopes
    specification nested within-country models around the plateau
    knot          profile of the residual sum of squares over the knot
    partial fit   intake net of the country effect against income
    bootstrap     country bootstrap, knot chosen again in every draw
    simulation    recovery of knot and slope from the estimated model
    residuals     within residuals, year effects, back-cast error
    heterogeneity slope by region and with one region left out
    backtest      three forecast origins, paired country bootstrap
    income        WDI-OECD splice and the 2100 income range
    sensitivity   2100 intake under other slopes and anchors, and with GDD intervals
    population    2100 population, age-sex mapping check, base-year exceptions
    countries     the countries of the estimation sample

Random draws use one seed, so a rerun reproduces every number.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest import predictions
from fit_demand import (
    ANCHOR_YEAR,
    HORIZON,
    KNOT_GRID,
    SCENARIOS,
    estimate_plateau,
    history_arrays,
    load_history,
    plateau,
    within,
)
from read_protein import national_protein
import age_structure
from gdp_per_capita import NAME_TO_STUDY, study_iso, wcde_rows

SEED = 20261106
BOOTSTRAP_DRAWS = 1000
PAIRED_DRAWS = 2000
SIMULATION_DRAWS = 500
BACKTEST_ORIGINS = (2000, 2005, 2010)
LR_CRITICAL = 3.841458820694124  # chi-squared, 1 df, 95%
Z95 = NormalDist().inv_cdf(0.975)

REGIONS = ("Asia", "FSU", "HIC", "LAC", "MENA", "SAARC", "SSA")
REGION_COLORS = {
    "Asia": "#1b9e77",
    "FSU": "#d95f02",
    "HIC": "#7570b3",
    "LAC": "#e7298a",
    "MENA": "#66a61e",
    "SAARC": "#e6ab02",
    "SSA": "#a6761d",
}
MODELS = (
    "frozen",
    "anchored_plateau",
    "anchored_linear",
    "country_trend",
    "engel_constant_elasticity",
    "time_interaction",
)
MODEL_LABELS = {
    "frozen": "Frozen intake",
    "anchored_plateau": "Anchored plateau",
    "anchored_linear": "Anchored linear",
    "country_trend": "Country linear trend",
    "engel_constant_elasticity": "Pooled Engel",
    "time_interaction": "Pooled time interaction",
}
MODEL_COLORS = {
    "frozen": "#333333",
    "anchored_plateau": "#c0392b",
    "anchored_linear": "#e67e22",
    "country_trend": "#2980b9",
    "engel_constant_elasticity": "#27ae60",
    "time_interaction": "#8e44ad",
}

FULL_WIDTH = 6.5
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


# ---------------------------------------------------------------- output


class Output:
    """Writes figures, tables, CSV draws, and the LaTeX number macros."""

    def __init__(self, root: Path):
        self.root = root
        for sub in ("figures", "tables", "data"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        self.numbers: list[tuple[str, str]] = []

    def number(self, name: str, value: str) -> None:
        if not name.isalpha():
            raise ValueError(f"LaTeX macro names are letters only: {name}")
        self.numbers.append((name, value))

    def figure(self, fig, name: str) -> None:
        fig.savefig(self.root / "figures" / f"{name}.pdf")
        plt.close(fig)

    def table(self, name: str, align: str, header: list[str], rows: list[list[str]], groups=None) -> None:
        """booktabs tabular; ``groups`` maps a row index to a midrule placed before it."""
        lines = [f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
        for i, row in enumerate(rows):
            if groups and i in groups:
                lines.append(groups[i])
            lines.append(" & ".join(row) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (self.root / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def longtable(self, name: str, align: str, header: list[str], rows: list[list[str]], caption: str, label: str) -> None:
        head = " & ".join(header) + " \\\\"
        lines = [
            f"\\begin{{longtable}}{{@{{}}{align}@{{}}}}",
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
            "\\toprule", head, "\\midrule", "\\endfirsthead",
            "\\toprule", head, "\\midrule", "\\endhead",
            "\\bottomrule", "\\endlastfoot",
        ]
        lines += [" & ".join(row) + " \\\\" for row in rows]
        lines.append("\\end{longtable}")
        (self.root / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def csv(self, name: str, header: tuple[str, ...], rows) -> None:
        with (self.root / "data" / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def close(self) -> None:
        lines = ["% Written by software/si_analysis.py. Do not edit by hand."]
        lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in self.numbers]
        (self.root / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fixed(x: float, digits: int) -> str:
    """Rounded number with a typeset minus sign and no negative zero."""
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "\\ensuremath{-}")


def f1(x: float) -> str:
    return fixed(x, 1)


def f2(x: float) -> str:
    return fixed(x, 2)


def dollars(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def tex_escape(text: str) -> str:
    for char, repl in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        text = text.replace(char, repl)
    return text


# ---------------------------------------------------------------- estimation helpers


def group_index(country: np.ndarray) -> np.ndarray:
    _, index = np.unique(country, return_inverse=True)
    return index


def demean(x: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Subtract group means from a vector or from every column of a matrix."""
    counts = np.bincount(index)
    if x.ndim == 1:
        return x - (np.bincount(index, weights=x) / counts)[index]
    means = np.column_stack([np.bincount(index, weights=col) for col in x.T]) / counts[:, None]
    return x - means[index]


def knot_profile(log_y: np.ndarray, y: np.ndarray, index: np.ndarray, grid: np.ndarray = KNOT_GRID):
    """Within slope and residual sum of squares at every knot, without standard errors.

    Same estimator as fit_demand.estimate_plateau, vectorised over the grid so
    the bootstrap can call it a thousand times.
    """
    x = demean(np.minimum(log_y[:, None], grid[None, :]), index)
    yd = demean(y, index)
    xy = x.T @ yd
    xx = np.einsum("ij,ij->j", x, x)
    return xy / xx, yd @ yd - xy**2 / xx


def within_residuals(log_y, y, country, knot, slope):
    index = group_index(country)
    return demean(y, index) - slope * demean(plateau(log_y, knot), index)


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(low), float(high)


# ---------------------------------------------------------------- data


class Data:
    def __init__(self, panel: Path, db: Path):
        self.rows, history = load_history(panel, db)
        self.year, self.log_y, self.y, self.country, self.region = history_arrays(history)
        with sqlite3.connect(db) as con:
            self.names = dict(con.execute("SELECT iso3, name FROM countries"))
        self.region_of = dict(zip(self.country.tolist(), self.region.tolist()))
        self.countries = sorted(set(self.country.tolist()))
        self.rows_of = [np.flatnonzero(self.country == c) for c in self.countries]
        is_anchor = self.year == ANCHOR_YEAR
        self.anchor_protein = dict(zip(self.country[is_anchor], self.y[is_anchor]))
        self.anchor_log_y = dict(zip(self.country[is_anchor], self.log_y[is_anchor]))
        self.fit = estimate_plateau(self.log_y, self.y, self.country, self.year)

    def horizon(self, scenario: str):
        """2100 income and population for every country in one SSP."""
        rows = [r for r in self.rows if r["scenario"] == scenario and r["year"] == str(HORIZON)]
        iso = np.array([r["iso3"] for r in rows])
        return (
            iso,
            np.log([float(r["gdp_pc_ppp_2017"]) for r in rows]),
            np.array([float(r["population"]) for r in rows]),
        )


# ---------------------------------------------------------------- sections


def sample(data: Data, out: Output) -> None:
    years = sorted(set(data.year.tolist()))
    out.number("nRows", dollars(data.y.size))
    out.number("nCountries", str(len(data.countries)))
    out.number("nWaves", str(len(years)))
    per_country = np.bincount(group_index(data.country))
    out.number("nCountriesAllWaves", str(int((per_country == len(years)).sum())))
    out.number("nCountriesOneWave", str(int((per_country == 1).sum())))
    out.number("nWavesMin", str(int(per_country.min())))

    rows = []
    for name in (*REGIONS, "All"):
        keep = np.ones_like(data.y, bool) if name == "All" else data.region == name
        early, late = keep & (data.year == years[0]), keep & (data.year == ANCHOR_YEAR)
        rows.append(
            [
                name,
                str(len(set(data.country[keep].tolist()))),
                str(int(keep.sum())),
                f1(data.y[early].mean()),
                f1(data.y[late].mean()),
                dollars(np.median(np.exp(data.log_y[early]))),
                dollars(np.median(np.exp(data.log_y[late]))),
                f"{pct(np.mean(data.log_y[late] < data.fit.knot))}",
            ]
        )
    out.table(
        "sample",
        "lrrrrrrr",
        ["Region", "Countries", "Rows", "Intake 1990", "Intake 2018", "Income 1990", "Income 2018", "\\% below knot 2018"],
        rows,
        groups={len(REGIONS): "\\midrule"},
    )

    wave_rows = [[str(yr), str(int((data.year == yr).sum()))] for yr in years]
    out.table("waves", "lr", ["Wave", "Countries with intake and income"], wave_rows)


def slopes(data: Data, out: Output) -> None:
    index = group_index(data.country)
    x = np.column_stack([np.ones_like(data.log_y), data.log_y])
    pooled = np.linalg.lstsq(x, data.y, rcond=None)[0][1]
    counts = np.bincount(index)
    mean_y = np.bincount(index, weights=data.y) / counts
    mean_x = np.bincount(index, weights=data.log_y) / counts
    between = np.linalg.lstsq(np.column_stack([np.ones_like(mean_x), mean_x]), mean_y, rcond=None)[0][1]
    (within_slope,), (within_se,), _ = within([data.log_y], data.y, data.country)
    share = np.sum(counts * (mean_y - data.y.mean()) ** 2) / np.sum((data.y - data.y.mean()) ** 2)

    out.number("slopePooled", f2(pooled))
    out.number("slopeBetween", f2(between))
    out.number("slopeWithin", f2(within_slope))
    out.number("slopeWithinSE", f2(within_se))
    out.number("betweenShare", pct(share))
    out.number("sdIntake", f1(data.y.std()))
    resid = data.y - x @ np.linalg.lstsq(x, data.y, rcond=None)[0]
    out.number("rmsePooled", f1(np.sqrt(np.mean(resid**2))))


def specification(data: Data, out: Output) -> None:
    fit, n = data.fit, data.y.size
    g = plateau(data.log_y, fit.knot)
    above = np.maximum(data.log_y - fit.knot, 0.0)
    years = sorted(set(data.year.tolist()))[1:]
    dummies = [(data.year == yr).astype(float) for yr in years]
    rmse = lambda sse: f2(np.sqrt(sse / n))
    est = lambda b, se: f"{f2(b)} ({f2(se)})"

    b, se, sse = within([data.log_y], data.y, data.country)
    rows = [["(1) Linear", est(b[0], se[0]), "$=$ below", "no", rmse(sse)]]
    b, se, sse = within([g], data.y, data.country)
    rows.append(["(2) Plateau, used", est(b[0], se[0]), "0 (imposed)", "no", rmse(sse)])
    b, se, sse = within([g, above], data.y, data.country)
    rows.append(["(3) Plateau, free above", est(b[0], se[0]), est(b[1], se[1]), "no", rmse(sse)])
    b, se, sse = within([data.log_y, *dummies], data.y, data.country)
    rows.append(["(4) Linear, year FE", est(b[0], se[0]), "$=$ below", "yes", rmse(sse)])
    out.number("slopeLinearYearFE", f2(b[0]))
    out.number("slopeLinearYearFESE", f2(se[0]))
    b, se, sse = within([g, *dummies], data.y, data.country)
    rows.append(["(5) Plateau, year FE", est(b[0], se[0]), "0 (imposed)", "yes", rmse(sse)])
    b, se, sse = within([g, above, *dummies], data.y, data.country)
    rows.append(["(6) Plateau, free above, year FE", est(b[0], se[0]), est(b[1], se[1]), "yes", rmse(sse)])
    out.table(
        "specification",
        "lllll",
        ["Model", "Slope below $k$", "Slope above $k$", "Year FE", "Within RMSE"],
        rows,
    )

    out.number("knotHat", dollars(np.exp(fit.knot)))
    out.number("slopeHat", f2(fit.slope))
    out.number("slopeHatSE", f2(fit.se_slope))
    out.number("slopeAbove", f2(fit.slope_above))
    out.number("slopeAboveSE", f2(fit.se_slope_above))
    out.number("slopeYearFE", f2(fit.slope_year_fe))
    out.number("slopeYearFESE", f2(fit.se_slope_year_fe))
    out.number("rmseKnot", f2(fit.rmse))
    out.number("rmseLinear", f2(fit.rmse_linear))
    out.number("shareBelowKnot", pct(np.mean(data.log_y < fit.knot)))
    out.number("gridLow", dollars(np.exp(KNOT_GRID[0])))
    out.number("gridHigh", dollars(np.exp(KNOT_GRID[-1])))
    out.number("gridSize", str(KNOT_GRID.size))

    b, se, _ = within([g, *dummies], data.y, data.country)
    effects, effect_se = b[1:], se[1:]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH / 2, 2.2))
    ax.axhline(0, color="0.6", lw=0.6)
    ax.errorbar(years, effects, yerr=Z95 * effect_se, fmt="o", color="#c0392b", ms=3, capsize=2, lw=0.8)
    ax.set_xlabel("GDD wave")
    ax.set_ylabel("Year effect relative to 1990 (g/day)")
    out.figure(fig, "year_effects")
    out.number("yearEffectLast", f1(effects[-1]))
    out.number("yearEffectLastSE", f1(effect_se[-1]))


def knot(data: Data, out: Output) -> None:
    index = group_index(data.country)
    slope, sse = knot_profile(data.log_y, data.y, index)
    best = int(np.argmin(sse))
    if abs(KNOT_GRID[best] - data.fit.knot) > 1e-12 or abs(slope[best] - data.fit.slope) > 1e-9:
        raise AssertionError("vectorised profile disagrees with fit_demand.estimate_plateau")
    dof = data.y.size - len(data.countries) - 1
    variance = sse[best] / dof
    lr = (sse - sse[best]) / variance
    inside = KNOT_GRID[lr <= LR_CRITICAL]
    dollars_grid = np.exp(KNOT_GRID)

    out.number("lrLow", dollars(np.exp(inside.min())))
    out.number("lrHigh", dollars(np.exp(inside.max())))
    out.number("slopeAtLrLow", f2(slope[KNOT_GRID == inside.min()][0]))
    out.number("slopeAtLrHigh", f2(slope[KNOT_GRID == inside.max()][0]))
    out.number("sseRange", f1(100 * (sse.max() - sse.min()) / sse.min()))
    out.csv("knot_profile", ("knot_gdp_pc_ppp_2017", "slope", "sse", "lr"),
            [(f"{d:.0f}", f"{b:.6f}", f"{s:.4f}", f"{l:.4f}") for d, b, s, l in zip(dollars_grid, slope, sse, lr)])

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.3))
    a.plot(dollars_grid / 1000, lr, color="#c0392b", lw=1.2)
    a.axhline(LR_CRITICAL, color="0.4", ls="--", lw=0.8)
    a.axvspan(np.exp(inside.min()) / 1000, np.exp(inside.max()) / 1000, color="#c0392b", alpha=0.08, lw=0)
    a.set_xlabel("Knot $k$ (thousand 2017 int.\\$)")
    a.set_ylabel("LR$(k)$")
    a.set_title("(a) Profile of the residual sum of squares", loc="left")
    a.text(dollars_grid[-1] / 1000, LR_CRITICAL, " 3.84", va="bottom", ha="right", fontsize=7, color="0.3")
    b.plot(dollars_grid / 1000, slope, color="#2c3e50", lw=1.2)
    b.plot(dollars_grid[best] / 1000, slope[best], "o", color="#c0392b", ms=4)
    b.axvspan(np.exp(inside.min()) / 1000, np.exp(inside.max()) / 1000, color="#c0392b", alpha=0.08, lw=0)
    b.set_xlabel("Knot $k$ (thousand 2017 int.\\$)")
    b.set_ylabel("Slope below the knot $b(k)$ (g/day)")
    b.set_title("(b) Slope at each knot", loc="left")
    out.figure(fig, "knot_profile")


def resample_fit(data: Data, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """One country-bootstrap draw: resample countries, choose the knot again, re-estimate the slope."""
    size = len(data.rows_of)
    pick = rng.integers(0, size, size)
    rows = np.concatenate([data.rows_of[p] for p in pick])
    index = np.repeat(np.arange(size), [data.rows_of[p].size for p in pick])
    slope, sse = knot_profile(data.log_y[rows], y[rows], index)
    best = int(np.argmin(sse))
    return KNOT_GRID[best], slope[best]


def country_bootstrap(data: Data, y: np.ndarray, rng: np.random.Generator):
    draws = np.array([resample_fit(data, y, rng) for _ in range(BOOTSTRAP_DRAWS)])
    return draws[:, 0], draws[:, 1]


def world_intake(anchor, anchor_log_y, log_y, population, k, b, factor=1.0):
    """Population-weighted 2100 intake, g/day, and total, Mt/year, for one SSP."""
    hat = factor * (anchor + b * (np.minimum(log_y, k) - np.minimum(anchor_log_y, k)))
    return np.sum(hat * population) / population.sum(), np.sum(hat * population) * 365 / 1e12


def bootstrap(data: Data, out: Output, rng: np.random.Generator) -> None:
    knots, slopes = country_bootstrap(data, data.y, rng)
    data.boot = (knots, slopes)

    out.csv("bootstrap_draws", ("draw", "knot_gdp_pc_ppp_2017", "slope_below_knot"),
            [(i, f"{np.exp(k):.0f}", f"{b:.6f}") for i, (k, b) in enumerate(zip(knots, slopes))])
    k_low, k_high = percentile_interval(np.exp(knots))
    b_low, b_high = percentile_interval(slopes)
    out.number("bootDraws", dollars(BOOTSTRAP_DRAWS))
    out.number("bootKnotLow", dollars(k_low))
    out.number("bootKnotHigh", dollars(k_high))
    out.number("bootKnotMedian", dollars(np.median(np.exp(knots))))
    out.number("bootSlopeLow", f2(b_low))
    out.number("bootSlopeHigh", f2(b_high))
    out.number("bootSlopeSD", f2(slopes.std(ddof=1)))
    out.number("bootEdgeShare", pct(np.mean((knots == KNOT_GRID[0]) | (knots == KNOT_GRID[-1]))))
    out.number("bootSlopePositive", pct(np.mean(slopes > 0)))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.1))
    edges = np.exp(np.r_[KNOT_GRID[0] - 0.01, (KNOT_GRID[1:] + KNOT_GRID[:-1]) / 2, KNOT_GRID[-1] + 0.01]) / 1000
    a.hist(np.exp(knots) / 1000, bins=edges, color="#7f8c8d")
    a.axvline(np.exp(data.fit.knot) / 1000, color="#c0392b", lw=1)
    a.set_xlabel("Knot (thousand 2017 int.\\$)")
    a.set_ylabel("Draws")
    a.set_title("(a) Knot", loc="left")
    b.hist(slopes, bins=40, color="#7f8c8d")
    b.axvline(data.fit.slope, color="#c0392b", lw=1)
    b.set_xlabel("Slope below the knot (g/day)")
    b.set_title("(b) Slope", loc="left")
    c.scatter(np.exp(knots) / 1000, slopes, s=3, color="#2c3e50", alpha=0.3, lw=0)
    c.plot(np.exp(data.fit.knot) / 1000, data.fit.slope, "o", color="#c0392b", ms=4)
    c.set_xlabel("Knot (thousand 2017 int.\\$)")
    c.set_ylabel("Slope (g/day)")
    c.set_title("(c) Joint", loc="left")
    fig.tight_layout()
    out.figure(fig, "bootstrap")

    rows = []
    for scenario in SCENARIOS:
        iso, log_y, population = data.horizon(scenario)
        anchor = np.array([data.anchor_protein[c] for c in iso])
        anchor_log_y = np.array([data.anchor_log_y[c] for c in iso])
        world = lambda k, b: world_intake(anchor, anchor_log_y, log_y, population, k, b)
        point = world(data.fit.knot, data.fit.slope)
        draws = np.array([world(k, b) for k, b in zip(knots, slopes)])
        i_low, i_high = percentile_interval(draws[:, 0], 0.90)
        t_low, t_high = percentile_interval(draws[:, 1], 0.90)
        above = np.mean(log_y >= data.fit.knot)
        rows.append([f"SSP{scenario}", pct(above), f1(point[0]), f"{f1(i_low)}--{f1(i_high)}",
                     f"{point[1]:.0f}", f"{t_low:.0f}--{t_high:.0f}"])
    out.table(
        "bootstrap_projection",
        "lrrrrr",
        ["Scenario", "\\% above knot", "Intake (g/day)", "5--95\\%", "Total (Mt)", "5--95\\%"],
        rows,
    )


def simulation(data: Data, out: Output, rng: np.random.Generator) -> None:
    fit = data.fit
    index = group_index(data.country)
    g = plateau(data.log_y, fit.knot)
    resid = within_residuals(data.log_y, data.y, data.country, fit.knot, fit.slope)
    level = data.y - fit.slope * g - resid
    size = index.max() + 1
    knots = np.empty(SIMULATION_DRAWS)
    slopes = np.empty(SIMULATION_DRAWS)
    covered = np.empty(SIMULATION_DRAWS, bool)
    covered_oracle = np.empty(SIMULATION_DRAWS, bool)
    for draw in range(SIMULATION_DRAWS):
        sign = rng.choice((-1.0, 1.0), size)[index]
        y = level + fit.slope * g + resid * sign
        sim = estimate_plateau(data.log_y, y, data.country, data.year)
        knots[draw], slopes[draw] = sim.knot, sim.slope
        covered[draw] = abs(sim.slope - fit.slope) <= Z95 * sim.se_slope
        (b,), (se,), _ = within([g], y, data.country)
        covered_oracle[draw] = abs(b - fit.slope) <= Z95 * se

    out.csv("simulation_draws", ("draw", "knot_gdp_pc_ppp_2017", "slope_below_knot", "covered"),
            [(i, f"{np.exp(k):.0f}", f"{b:.6f}", int(c)) for i, (k, b, c) in enumerate(zip(knots, slopes, covered))])
    out.number("simDraws", str(SIMULATION_DRAWS))
    out.number("simSlopeBias", f2(slopes.mean() - fit.slope))
    out.number("simSlopeSD", f2(slopes.std(ddof=1)))
    out.number("simKnotExact", pct(np.mean(np.isclose(knots, fit.knot))))
    k_low, k_high = percentile_interval(np.exp(knots))
    out.number("simKnotLow", dollars(k_low))
    out.number("simKnotHigh", dollars(k_high))
    out.number("simCoverage", pct(covered.mean()))
    out.number("simCoverageOracle", pct(covered_oracle.mean()))


def residuals(data: Data, out: Output) -> None:
    fit = data.fit
    resid = within_residuals(data.log_y, data.y, data.country, fit.knot, fit.slope)
    fitted = data.y - resid
    years = sorted(set(data.year.tolist()))

    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.4))
    a, b, c, d = axes.ravel()
    for name in REGIONS:
        keep = data.region == name
        a.scatter(fitted[keep], resid[keep], s=4, lw=0, alpha=0.7, color=REGION_COLORS[name], label=name)
    a.axhline(0, color="0.5", lw=0.6)
    a.set_xlabel("Fitted intake (g/day)")
    a.set_ylabel("Within residual (g/day)")
    a.set_title("(a) Residual against fitted", loc="left")
    a.legend(ncol=4, frameon=False, markerscale=2, loc="upper left", fontsize=6)
    b.boxplot([resid[data.year == yr] for yr in years], tick_labels=[str(yr) for yr in years],
              flierprops={"markersize": 2}, medianprops={"color": "#c0392b"})
    b.axhline(0, color="0.5", lw=0.6)
    b.set_title("(b) By wave", loc="left")
    c.boxplot([resid[data.region == r] for r in REGIONS], tick_labels=list(REGIONS),
              flierprops={"markersize": 2}, medianprops={"color": "#c0392b"})
    c.axhline(0, color="0.5", lw=0.6)
    c.set_ylabel("Within residual (g/day)")
    c.set_title("(c) By region", loc="left")
    ordered = np.sort(resid / resid.std())
    theory = [NormalDist().inv_cdf((i + 0.5) / ordered.size) for i in range(ordered.size)]
    d.plot(theory, ordered, ".", ms=2, color="#2c3e50")
    d.plot([-3.5, 3.5], [-3.5, 3.5], color="#c0392b", lw=0.8)
    d.set_xlabel("Normal quantile")
    d.set_ylabel("Standardised residual")
    d.set_title("(d) Normal Q--Q", loc="left")
    fig.tight_layout()
    out.figure(fig, "residuals")

    order = np.lexsort((data.year, data.country))
    c_sorted, r_sorted = data.country[order], resid[order]
    same = c_sorted[1:] == c_sorted[:-1]
    out.number("residLagCorr", f2(np.corrcoef(r_sorted[1:][same], r_sorted[:-1][same])[0, 1]))
    out.number("residSkew", f2(np.mean(((resid - resid.mean()) / resid.std()) ** 3)))
    out.number("residKurt", f2(np.mean(((resid - resid.mean()) / resid.std()) ** 4)))
    out.number("residShareThree", f1(100 * np.mean(np.abs(resid / resid.std()) > 3)))

    index = group_index(data.country)
    rms = np.sqrt(np.bincount(index, weights=resid**2) / np.bincount(index))
    worst = np.argsort(rms)[::-1][:12]
    rows = []
    for i in worst:
        iso = data.countries[i]
        keep = data.country == iso
        rows.append([tex_escape(data.names[iso]), iso, data.region_of[iso], str(int(keep.sum())),
                     f1(data.y[keep].min()), f1(data.y[keep].max()), f1(rms[i])])
    out.table("worst_countries", "lllrrrr",
              ["Country", "ISO3", "Region", "Waves", "Min intake", "Max intake", "RMS residual"], rows)

    anchor = np.array([data.anchor_protein[c] for c in data.country])
    anchor_log_y = np.array([data.anchor_log_y[c] for c in data.country])
    backcast = anchor + fit.slope * (plateau(data.log_y, fit.knot) - plateau(anchor_log_y, fit.knot))
    error = backcast - data.y
    rows = []
    for yr in years[:-1]:
        keep = data.year == yr
        rows.append([str(yr), str(ANCHOR_YEAR - yr), str(int(keep.sum())),
                     f1(np.sqrt(np.mean(error[keep] ** 2))), f1(error[keep].mean())])
    out.table("backcast", "lrrrr", ["Wave", "Years before anchor", "Countries", "RMSE (g/day)", "Bias (g/day)"], rows)


def heterogeneity(data: Data, out: Output) -> None:
    fit = data.fit
    g = plateau(data.log_y, fit.knot)
    rows = []
    for name in REGIONS:
        keep = data.region == name
        below = int(np.sum(data.log_y[keep] < fit.knot))
        if np.abs(demean(g[keep], group_index(data.country[keep]))).max() < 1e-9:
            regional = "not identified"
        else:
            (b,), (se,), _ = within([g[keep]], data.y[keep], data.country[keep])
            regional = f"{f2(b)} ({f2(se)})"
        drop = estimate_plateau(data.log_y[~keep], data.y[~keep], data.country[~keep], data.year[~keep])
        rows.append([name, f"{below} of {int(keep.sum())}", regional, dollars(np.exp(drop.knot)),
                     f"{f2(drop.slope)} ({f2(drop.se_slope)})"])
    out.table(
        "heterogeneity",
        "lrlrl",
        ["Region", "Rows below $k$", "Slope in region, $k$ fixed", "Knot without region", "Slope without region"],
        rows,
    )

    knots, slopes = [], []
    for iso in data.countries:
        keep = data.country != iso
        slope, sse = knot_profile(data.log_y[keep], data.y[keep], group_index(data.country[keep]))
        best = int(np.argmin(sse))
        knots.append(KNOT_GRID[best])
        slopes.append(slope[best])
    knots, slopes = np.array(knots), np.array(slopes)
    out.number("jackSlopeMin", f2(slopes.min()))
    out.number("jackSlopeMinIso", data.countries[int(np.argmin(slopes))])
    out.number("jackSlopeMax", f2(slopes.max()))
    out.number("jackSlopeMaxIso", data.countries[int(np.argmax(slopes))])
    out.number("jackKnotLow", dollars(np.exp(knots.min())))
    out.number("jackKnotHigh", dollars(np.exp(knots.max())))
    out.number("jackKnotSame", str(int(np.isclose(knots, fit.knot).sum())))
    out.csv("jackknife_country", ("dropped_iso3", "knot_gdp_pc_ppp_2017", "slope_below_knot"),
            [(c, f"{np.exp(k):.0f}", f"{b:.6f}") for c, k, b in zip(data.countries, knots, slopes)])

    resid = within_residuals(data.log_y, data.y, data.country, fit.knot, fit.slope)
    index = group_index(data.country)
    rms = np.sqrt(np.bincount(index, weights=resid**2) / np.bincount(index))
    for count, name in ((2, "Two"), (5, "Five")):
        dropped = [data.countries[i] for i in np.argsort(rms)[::-1][:count]]
        keep = ~np.isin(data.country, dropped)
        trimmed = estimate_plateau(data.log_y[keep], data.y[keep], data.country[keep], data.year[keep])
        out.number(f"trim{name}Knot", dollars(np.exp(trimmed.knot)))
        out.number(f"trim{name}Slope", f2(trimmed.slope))
        out.number(f"trim{name}SlopeSE", f2(trimmed.se_slope))
        out.number(f"trim{name}Rmse", f2(trimmed.rmse))


def partial_fit(data: Data, out: Output) -> None:
    """Intake net of the country effect against income, with the fitted plateau."""
    fit = data.fit
    g = plateau(data.log_y, fit.knot)
    index = group_index(data.country)
    counts = np.bincount(index)
    effect = (np.bincount(index, weights=data.y - fit.slope * g) / counts)[index]
    net = data.y - effect
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.6, 2.6))
    for name in REGIONS:
        keep = data.region == name
        ax.scatter(np.exp(data.log_y[keep]), net[keep], s=4, lw=0, alpha=0.7, color=REGION_COLORS[name], label=name)
    line = np.linspace(data.log_y.min(), data.log_y.max(), 300)
    ax.plot(np.exp(line), fit.slope * plateau(line, fit.knot), color="#c0392b", lw=1.4)
    ax.axvline(np.exp(fit.knot), color="#c0392b", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(np.percentile(net, 0.5) - 5, np.percentile(net, 99.5) + 5)
    ax.set_xlabel("GDP per capita (2017 int.\\$, log scale)")
    ax.set_ylabel("Intake net of country effect (g/day)")
    ax.legend(ncol=2, frameon=False, markerscale=2, fontsize=6, loc="lower right")
    out.figure(fig, "partial_fit")
    out.number("partialClipped", str(int(np.sum((net < np.percentile(net, 0.5) - 5) | (net > np.percentile(net, 99.5) + 5)))))


def _split(data: Data, origin: int):
    is_train = data.year <= origin
    trained = set(data.country[is_train].tolist())
    is_test = ~is_train & np.isin(data.country, list(trained))
    part = lambda keep: (data.year[keep], data.log_y[keep], data.y[keep], data.country[keep], data.region[keep])
    return part(is_train), part(is_test)


def _paired(errors: dict[str, np.ndarray], country: np.ndarray, rng: np.random.Generator):
    """Country-cluster bootstrap of RMSE(model) - RMSE(frozen) on the same test rows."""
    index = group_index(country)
    size = index.max() + 1
    counts = np.bincount(index).astype(float)
    sse = {m: np.bincount(index, weights=e**2) for m, e in errors.items()}
    weights = np.stack([np.bincount(rng.integers(0, size, size), minlength=size) for _ in range(PAIRED_DRAWS)])
    n = weights @ counts
    rmse = {m: np.sqrt((weights @ s) / n) for m, s in sse.items()}
    return {m: rmse[m] - rmse["frozen"] for m in errors if m != "frozen"}


def backtest(data: Data, out: Output, rng: np.random.Generator) -> None:
    by_horizon = []
    summary = {}
    for origin in BACKTEST_ORIGINS:
        train, test = _split(data, origin)
        t_year, _t_log_y, t_y, t_country, t_region = test
        predicted = predictions(train, test)
        errors = {m: predicted[m] - t_y for m in MODELS}
        diff = _paired(errors, t_country, rng)
        summary[origin] = (errors, diff, t_country, t_region, t_year)
        for m in MODELS:
            for yr in sorted(set(t_year.tolist())):
                keep = t_year == yr
                e = errors[m][keep]
                by_horizon.append((origin, yr, yr - origin, m, int(keep.sum()), float(np.sqrt(np.mean(e**2))), float(e.mean())))
    out.csv("backtest_by_horizon", ("origin", "test_year", "horizon", "model", "n", "rmse_g_per_day", "bias_g_per_day"),
            [(o, y, h, m, n, f"{r:.6g}", f"{b:.6g}") for o, y, h, m, n, r, b in by_horizon])

    rows = []
    for m in MODELS:
        row = [MODEL_LABELS[m]]
        for origin in BACKTEST_ORIGINS:
            errors, diff, *_ = summary[origin]
            e = errors[m]
            row.append(f1(np.sqrt(np.mean(e**2))))
            row.append(f1(e.mean()))
            if m == "frozen":
                row.append("--")
            else:
                low, high = percentile_interval(diff[m])
                row.append(f"{f1(np.sqrt(np.mean(e**2)) - np.sqrt(np.mean(errors['frozen']**2)))} [{f1(low)}, {f1(high)}]")
        rows.append(row)
    header = ["Model"]
    for origin in BACKTEST_ORIGINS:
        header += [f"RMSE", "Bias", "$\\Delta$ RMSE [95\\%]"]
    top = " & ".join(["", *[f"\\multicolumn{{3}}{{c}}{{Origin {o}, $n={summary[o][0]['frozen'].size}$}}" for o in BACKTEST_ORIGINS]])
    rules = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(BACKTEST_ORIGINS)))
    lines = ["\\begin{tabular}{@{}l" + "rrr" * len(BACKTEST_ORIGINS) + "@{}}", "\\toprule", top + " \\\\", rules,
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out.root / "tables" / "backtest_origins.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    errors, diff, t_country, t_region, t_year = summary[2010]
    rows = []
    for m in MODELS:
        row = [MODEL_LABELS[m]]
        for name in (*REGIONS, "All"):
            keep = np.ones_like(t_region, bool) if name == "All" else t_region == name
            row.append(f1(np.sqrt(np.mean(errors[m][keep] ** 2))))
        rows.append(row)
    counts = ["$n$", *[str(int((t_region == r).sum())) for r in REGIONS], str(t_region.size)]
    out.table("backtest_regions", "l" + "r" * (len(REGIONS) + 1), ["Model", *REGIONS, "All"], [counts, *rows],
              groups={1: "\\midrule"})

    low, high = percentile_interval(diff["anchored_plateau"])
    out.number("btPlateauMinusFrozen", f2(np.sqrt(np.mean(errors["anchored_plateau"] ** 2)) - np.sqrt(np.mean(errors["frozen"] ** 2))))
    out.number("btPlateauMinusFrozenLow", f2(low))
    out.number("btPlateauMinusFrozenHigh", f2(high))
    out.number("btPlateauWorseShare", pct(np.mean(diff["anchored_plateau"] > 0)))
    out.number("btRows", str(t_region.size))
    out.number("btCountries", str(len(set(t_country.tolist()))))
    out.number("pairedDraws", dollars(PAIRED_DRAWS))
    frozen_bias = errors["frozen"]
    out.number("btFrozenRMSE", f2(np.sqrt(np.mean(frozen_bias**2))))
    out.number("btPlateauRMSE", f2(np.sqrt(np.mean(errors["anchored_plateau"] ** 2))))
    out.number("btFrozenBias", f2(frozen_bias.mean()))
    out.number("btPlateauBias", f2(errors["anchored_plateau"].mean()))
    observed_change = -frozen_bias
    out.number("btShareRose", pct(np.mean(observed_change > 0)))

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    width = 0.8 / len(MODELS)
    for i, m in enumerate(MODELS):
        values = [np.sqrt(np.mean(errors[m][t_region == r] ** 2)) for r in REGIONS]
        a.bar(np.arange(len(REGIONS)) + (i - len(MODELS) / 2 + 0.5) * width, values, width,
              color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    a.set_xticks(np.arange(len(REGIONS)), REGIONS)
    a.set_ylabel("RMSE, 2015 and 2018 (g/day)")
    a.set_title("(a) Origin 2010, by region", loc="left")
    for m in MODELS:
        for origin, marker in zip(BACKTEST_ORIGINS, ("s", "^", "o")):
            pts = sorted((h, r) for o, _y, h, mm, _n, r, _b in by_horizon if o == origin and mm == m)
            b.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=3, lw=0.9, color=MODEL_COLORS[m],
                   alpha=1.0 if origin == 2010 else 0.55)
    b.set_xlabel("Years ahead of the forecast origin")
    b.set_ylabel("RMSE (g/day)")
    b.set_ylim(bottom=0)
    b.legend(handles=[plt.Line2D([], [], color="0.3", marker=mk, lw=0, ms=3, label=f"Origin {o}")
                      for o, mk in zip(BACKTEST_ORIGINS, ("s", "^", "o"))], frameon=False, fontsize=6, loc="upper left")
    b.set_title("(b) By horizon", loc="left")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(MODELS), frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.figure(fig, "backtest")


def income(wdi_path: Path, oecd_pc_path: Path, data: Data, out: Output) -> None:
    wdi: dict[str, dict[int, float]] = {}
    with wdi_path.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            wdi[record["iso3"]] = {int(k): float(v) for k, v in record.items() if k.isdigit() and v.strip()}
    oecd: dict[tuple[str, int, int], float] = {}
    with oecd_pc_path.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            oecd[(record["iso3"], int(record["scenario"]), int(record["year"]))] = float(record["gdp_pc_ppp"])

    ratios = {}
    for yr in (2010, 2015):
        ratios[yr] = np.array([wdi[c][yr] / oecd[(c, 2, yr)] for c in data.countries if (c, 2, yr) in oecd and yr in wdi.get(c, {})])
        p10, p50, p90 = np.percentile(ratios[yr], [10, 50, 90])
        out.number(f"ratio{'Ten' if yr == 2010 else 'Fifteen'}Median", f2(p50))
        out.number(f"ratio{'Ten' if yr == 2010 else 'Fifteen'}Low", f2(p10))
        out.number(f"ratio{'Ten' if yr == 2010 else 'Fifteen'}High", f2(p90))
        out.number(f"ratio{'Ten' if yr == 2010 else 'Fifteen'}Min", f2(ratios[yr].min()))
        out.number(f"ratio{'Ten' if yr == 2010 else 'Fifteen'}Max", f2(ratios[yr].max()))

    spread = []
    for c in data.countries:
        values = [oecd[(c, s, 2015)] for s in range(1, 6) if (c, s, 2015) in oecd]
        if len(values) == 5:
            spread.append(max(values) / min(values) - 1)
    out.number("oecdScenarioSpreadMax", f"{100 * max(spread):.1f}")

    history_max = data.log_y.max()
    out.number("incomeMaxHistory", dollars(np.exp(history_max)))
    out.number("incomeMaxHistoryIso", data.country[np.argmax(data.log_y)])
    rows = []
    boxes = []
    for scenario in SCENARIOS:
        iso, log_y, population = data.horizon(scenario)
        boxes.append(np.exp(log_y) / 1000)
        rows.append([f"SSP{scenario}", str(iso.size), dollars(np.exp(np.median(log_y))), pct(np.mean(log_y >= data.fit.knot)),
                     pct(np.sum(population[log_y >= data.fit.knot]) / population.sum()), pct(np.mean(log_y > history_max)),
                     f2(population.sum() / 1e9)])
        word = ("One", "Two", "Three", "Four", "Five")[int(scenario) - 1]
        out.number(f"aboveMaxSSP{word}", pct(np.mean(log_y > history_max)))
        out.number(f"aboveKnotSSP{word}", pct(np.mean(log_y >= data.fit.knot)))
    out.table("income_2100", "lrrrrrr",
              ["Scenario", "Countries", "Median income", "\\% countries above $k$", "\\% people above $k$",
               "\\% above sample max", "Population (bn)"], rows)

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.4))
    a.hist(ratios[2015], bins=np.logspace(np.log10(0.3), np.log10(4), 30), color="#7f8c8d")
    a.set_xscale("log")
    low, high = a.get_xlim()
    ticks = [t for t in (0.5, 1, 2, 4) if low <= t <= high]
    a.set_xticks(ticks, [f"{t:g}" for t in ticks])
    a.minorticks_off()
    a.axvline(np.median(ratios[2015]), color="#c0392b", lw=1)
    a.set_xlabel("WDI / OECD GDP per capita, 2015, SSP2")
    a.set_ylabel("Countries")
    a.set_title("(a) WDI and OECD levels, 2015", loc="left")
    hist = np.exp(data.log_y) / 1000
    b.boxplot([hist, *boxes], tick_labels=["1990–2018", *[f"SSP{s}" for s in SCENARIOS]],
              flierprops={"markersize": 2}, medianprops={"color": "#c0392b"})
    b.set_yscale("log")
    low, high = b.get_ylim()
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if low <= t <= high]
    b.set_yticks(ticks, [f"{t:g}" for t in ticks])
    b.minorticks_off()
    b.axhline(np.exp(data.fit.knot) / 1000, color="#c0392b", ls="--", lw=0.8)
    b.axhline(np.exp(history_max) / 1000, color="0.4", ls=":", lw=0.8)
    b.set_ylabel("GDP per capita (thousand 2017 int.\\$)")
    b.set_title("(b) Historical and 2100 income", loc="left")
    fig.tight_layout()
    out.figure(fig, "income")


def sensitivity(db: Path, population_path: Path, data: Data, out: Output, rng: np.random.Generator) -> None:
    """2100 world intake under other slopes, anchors and age-sex mix, and with GDD intake uncertainty."""
    fit = data.fit
    age_sex = age_structure.factors(population_path, db, set(data.countries))
    index = group_index(data.country)
    (b_linear,), _, _ = within([data.log_y], data.y, data.country)
    level = np.bincount(index, weights=data.y - fit.slope * plateau(data.log_y, fit.knot)) / np.bincount(index)
    level = dict(zip(data.countries, level))
    wave = lambda yr: {c: (y, ly) for c, y, ly in zip(data.country[data.year == yr], data.y[data.year == yr],
                                                       data.log_y[data.year == yr])}
    w15, w18 = wave(2015), wave(ANCHOR_YEAR)
    mean_anchor = {c: tuple(np.mean([w15.get(c, w18[c]), w18[c]], axis=0)) for c in data.countries}
    main_anchor = {c: (data.anchor_protein[c], data.anchor_log_y[c]) for c in data.countries}
    fitted_anchor = {c: (level[c] + fit.slope * min(data.anchor_log_y[c], fit.knot), data.anchor_log_y[c])
                     for c in data.countries}
    variants = (
        ("Plateau, 2018 anchor (main)", main_anchor, fit.knot, fit.slope, False),
        (f"Plateau, year-FE slope ({f2(fit.slope_year_fe)})", main_anchor, fit.knot, fit.slope_year_fe, False),
        (f"Linear, no knot ({f2(b_linear)})", main_anchor, np.inf, b_linear, False),
        ("Plateau, anchor mean of 2015 and 2018", mean_anchor, fit.knot, fit.slope, False),
        ("Plateau, anchor fitted country level", fitted_anchor, fit.knot, fit.slope, False),
        ("Plateau, age-sex composition", main_anchor, fit.knot, fit.slope, True),
    )
    horizon = {s: data.horizon(s) for s in SCENARIOS}
    rows, intake, totals = [], {}, {}
    for label, anchors, k, b, by_age_sex in variants:
        values = []
        for s in SCENARIOS:
            iso, log_y, population = horizon[s]
            a = np.array([anchors[c][0] for c in iso])
            a_log_y = np.array([anchors[c][1] for c in iso])
            factor = np.array([age_sex[(c, int(s), HORIZON)] for c in iso]) if by_age_sex else 1.0
            values.append(world_intake(a, a_log_y, log_y, population, k, b, factor))
        intake[label] = np.array([v[0] for v in values])
        totals[label] = np.array([v[1] for v in values])
        rows.append([label, *[f1(v[0]) for v in values], f1(np.ptp(intake[label])), f"{values[2][1]:.0f}", f"{values[4][1]:.0f}"])
    out.table("sensitivity", "lrrrrrrrr",
              ["Variant", *[f"SSP{s}" for s in SCENARIOS], "SSP range", "SSP3 (Mt)", "SSP5 (Mt)"], rows,
              groups={1: "\\midrule"})
    main = intake[variants[0][0]]
    shift = {label: values - main for label, values in intake.items()}
    out.number("sensMainRange", f1(np.ptp(main)))
    out.number("sensYearFEShift", f1(shift[variants[1][0]].mean()))
    out.number("sensLinearShiftSSPFive", f1(shift[variants[2][0]][4]))
    out.number("sensLinearShiftSSPThree", f1(shift[variants[2][0]][2]))
    out.number("sensLinearRange", f1(np.ptp(intake[variants[2][0]])))
    out.number("sensMeanAnchorShift", f1(np.abs(shift[variants[3][0]]).max()))
    out.number("sensFittedAnchorShift", f1(np.abs(shift[variants[4][0]]).max()))
    age_label = variants[5][0]
    out.number("ageSexRange", f1(np.ptp(intake[age_label])))
    for j, word in enumerate(("One", "Two", "Three", "Four", "Five")):
        out.number(f"ageSexShiftSSP{word}", f1(shift[age_label][j]))
    out.number("ageSexDemandRatioThreeOne", f2(totals[age_label][2] / totals[age_label][0]))
    factors_2100 = np.array([[age_sex[(c, int(s), HORIZON)] for c in data.countries] for s in SCENARIOS])
    out.number("ageSexFactorLow", f2(factors_2100.min()))
    out.number("ageSexFactorHigh", f2(factors_2100.max()))
    out.number("popRatioThreeOne", f2(horizon["3"][2].sum() / horizon["1"][2].sum()))
    out.number("demandRatioThreeOne", f2(totals[variants[0][0]][2] / totals[variants[0][0]][0]))

    published = {(r.iso3, r.year): (r.protein_g_per_day, r.lower_95, r.upper_95) for r in national_protein(db)}
    med, low, high = np.array([published[(c, int(yr))] for c, yr in zip(data.country, data.year)]).T
    if not np.allclose(med, data.y):
        raise AssertionError("GDD medians in gdd.db disagree with the panel")
    mu, sigma = np.log(med), (np.log(high) - np.log(low)) / (2 * Z95)
    is_anchor = data.year == ANCHOR_YEAR

    def draws(y_of_draw):
        """Country bootstrap per draw on perturbed intake; anchors are the perturbed 2018 values."""
        result = np.empty((BOOTSTRAP_DRAWS, len(SCENARIOS)))
        for d in range(BOOTSTRAP_DRAWS):
            y = y_of_draw()
            knots, slopes = resample_fit(data, y, rng)
            anchor = dict(zip(data.country[is_anchor], y[is_anchor]))
            for j, s in enumerate(SCENARIOS):
                iso, log_y, population = horizon[s]
                result[d, j] = world_intake(np.array([anchor[c] for c in iso]),
                                            np.array([data.anchor_log_y[c] for c in iso]), log_y, population,
                                            knots, slopes)[0]
        return result

    knots, slopes = data.boot
    parameter = np.empty((BOOTSTRAP_DRAWS, len(SCENARIOS)))
    for j, s in enumerate(SCENARIOS):
        iso, log_y, population = horizon[s]
        a = np.array([data.anchor_protein[c] for c in iso])
        a_log_y = np.array([data.anchor_log_y[c] for c in iso])
        parameter[:, j] = [world_intake(a, a_log_y, log_y, population, k, b)[0] for k, b in zip(knots, slopes)]
    independent = draws(lambda: np.exp(mu + sigma * rng.standard_normal(mu.size)))
    correlated = draws(lambda: np.exp(mu + sigma * rng.standard_normal(len(data.countries))[index]))

    rows = []
    for label, result in (("Parameters only (Table~\\ref{tab:bootproj})", parameter),
                          ("+ GDD intervals, independent across waves", independent),
                          ("+ GDD intervals, one draw per country", correlated)):
        cells = []
        for j in range(len(SCENARIOS)):
            lo, hi = percentile_interval(result[:, j], 0.90)
            cells.append(f"{f1(lo)}--{f1(hi)}")
        rows.append([label, *cells])
    out.table("gdd_uncertainty", "l" + "r" * len(SCENARIOS), ["Draws", *[f"SSP{s}" for s in SCENARIOS]], rows)
    width = lambda r: np.mean([np.diff(percentile_interval(r[:, j], 0.90))[0] for j in range(len(SCENARIOS))])
    out.number("gddWidthParameter", f1(width(parameter)))
    out.number("gddWidthIndependent", f1(width(independent)))
    out.number("gddWidthCorrelated", f1(width(correlated)))
    out.number("gddSigmaMedian", f2(np.median(sigma)))
    out.csv("gdd_uncertainty_draws", ("draw", "set", *[f"ssp{s}" for s in SCENARIOS]),
            [(d, name, *[f"{v:.4f}" for v in r[d]]) for name, r in
             (("parameter", parameter), ("independent", independent), ("correlated", correlated))
             for d in range(BOOTSTRAP_DRAWS)])

def population(path: Path, db: Path, data: Data, out: Output) -> None:
    """World population in 2100, and a check of the age-sex mapping against GDD national intake."""
    by_name = study_iso(db)
    world = {}
    weighted, people = {}, {}
    intake = age_structure.stratum_intake(db)
    for scenario, area, year, age, sex, value in wcde_rows(path):
        if area == "World" and year == str(HORIZON) and age == "All" and sex == "Both":
            world[scenario.removeprefix("SSP")] = float(value) * 1000
        iso = by_name.get(NAME_TO_STUDY.get(area.strip(), area.strip()))
        if scenario == "SSP2" and year == str(age_structure.BASE) and iso in data.anchor_protein and age != "All" and sex != "Both":
            d = intake[iso][(age_structure.wcde_group(age), age_structure.SEX[sex])]
            weighted[iso] = weighted.get(iso, 0.0) + float(value) * d
            people[iso] = people.get(iso, 0.0) + float(value)
    rows = []
    for label, values in (
        (f"This study, {len(data.countries)} countries", {s: data.horizon(s)[2].sum() for s in SCENARIOS}),
        ("Wittgenstein Centre v3.0, world", world),
    ):
        rows.append([label, *[f2(values[s] / 1e9) for s in SCENARIOS]])
    out.table("population", "l" + "r" * len(SCENARIOS), ["Source", *[f"SSP{s}" for s in SCENARIOS]], rows)
    share = np.array([data.horizon(s)[2].sum() / world[s] for s in SCENARIOS])
    out.number("popShareLow", pct(share.min()))
    out.number("popShareHigh", pct(share.max()))

    gap = np.array([weighted[c] / people[c] / data.anchor_protein[c] - 1 for c in data.countries])
    out.number("ageSexGapMedian", f1(100 * np.median(np.abs(gap))))
    out.number("ageSexGapNinety", f1(100 * np.percentile(np.abs(gap), 90)))

    base2020 = sorted({r["iso3"] for r in data.rows if r["scenario"] == "1" and r["year"] == "2015" and r["population"] == ""})
    out.number("nBaseTwentyTwenty", str(len(base2020)))
    out.number("baseTwentyTwentyNames", ", ".join(tex_escape(data.names[c]) for c in base2020))


def countries(data: Data, out: Output) -> None:
    rows = []
    for name in REGIONS:
        for iso in sorted((c for c in data.countries if data.region_of[c] == name), key=lambda c: data.names[c]):
            keep = data.country == iso
            rows.append([name, iso, tex_escape(data.names[iso]), str(int(keep.sum())), f1(data.anchor_protein[iso]),
                         dollars(np.exp(data.anchor_log_y[iso]))])
    out.longtable("countries", "lllrrr", ["Region", "ISO3", "Country", "Waves", "Intake 2018", "Income 2018"], rows,
                  f"The {len(data.countries)} countries of the estimation sample. Waves: number of GDD waves with both intake and World Bank "
                  "income. Intake: GDD national median, g/capita/day. Income: GDP per capita, 2017 int.\\ \\$ PPP.",
                  "tab:countries")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path, help="panel.csv from build_panel.py")
    parser.add_argument("db", type=Path, help="gdd.db")
    parser.add_argument("--wdi", type=Path, required=True, help="gdp_ppp_2017int_full.csv")
    parser.add_argument("--oecd-pc", type=Path, required=True, help="gdp_pc_oecd.csv from gdp_per_capita.py")
    parser.add_argument("--population", type=Path, required=True, help="wcde_v3_age_sex.csv")
    parser.add_argument("-o", "--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)
    for path in (args.panel, args.db, args.wdi, args.oecd_pc, args.population):
        if not path.is_file():
            parser.error(f"not found: {path}")

    rng = np.random.default_rng(SEED)
    data = Data(args.panel, args.db)
    out = Output(args.out)
    out.number("seed", str(SEED))
    steps = (
        ("sample", lambda: sample(data, out)),
        ("slopes", lambda: slopes(data, out)),
        ("specification", lambda: specification(data, out)),
        ("knot", lambda: knot(data, out)),
        ("partial fit", lambda: partial_fit(data, out)),
        ("bootstrap", lambda: bootstrap(data, out, rng)),
        ("simulation", lambda: simulation(data, out, rng)),
        ("residuals", lambda: residuals(data, out)),
        ("heterogeneity", lambda: heterogeneity(data, out)),
        ("backtest", lambda: backtest(data, out, rng)),
        ("income", lambda: income(args.wdi, args.oecd_pc, data, out)),
        ("sensitivity", lambda: sensitivity(args.db, args.population, data, out, rng)),
        ("population", lambda: population(args.population, args.db, data, out)),
        ("countries", lambda: countries(data, out)),
    )
    for name, step in steps:
        print(f"{name}...", file=sys.stderr)
        step()
    out.close()


if __name__ == "__main__":
    main()

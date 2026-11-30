"""Diagnostics required by the referee report on main_new.tex.

Reads the same panel and the same within estimator as fit_demand.py.
Writes LaTeX numbers and tables under new/si/, and a plain-text summary.

    python software/revision_analysis.py
"""

from __future__ import annotations

import sqlite3
import sys
from math import erfc, log, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_demand import (  # noqa: E402
    ANCHOR_YEAR,
    KNOT_GRID,
    SCENARIOS,
    estimate_plateau,
    history_arrays,
    load_history,
    plateau,
    within,
)
from read_protein import national_protein  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "dataset" / "panel.csv"
DB = ROOT / "dataset" / "gdd.db"
RESULTS = ROOT / "results"
BOOT = ROOT / "new" / "si" / "data" / "bootstrap_draws.csv"
OUT_NUM = ROOT / "new" / "si" / "revision_numbers.tex"
OUT_TAB = ROOT / "new" / "si" / "tables"
SUMMARY = ROOT / "new" / "revision_summary.txt"

SEED = 20261107
DRAWS = 999
TRIM = 0.10
Z95 = 1.959963984540054
LN2 = log(2)

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)
    print(text)


def tex_dollars(value: float) -> str:
    return f"{value:,.0f}".replace(",", "{,}")


def f1(value: float) -> str:
    return f"{value:.1f}"


def f2(value: float) -> str:
    return f"{value:.2f}"


def pct(share: float) -> str:
    return f"{100 * share:.0f}"


def spell(name: str) -> str:
    """LaTeX command names cannot contain digits."""
    words = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
    return "".join(words[int(char)] if char.isdigit() else char for char in name)


def normal_p(z: float) -> float:
    """Two-sided p-value from a standard normal statistic."""
    return erfc(abs(z) / sqrt(2))


def group_index(country: np.ndarray) -> np.ndarray:
    _, index = np.unique(country, return_inverse=True)
    return index


def demean(values: np.ndarray, index: np.ndarray, counts: np.ndarray) -> np.ndarray:
    means = np.bincount(index, weights=values) / counts
    return values - means[index]


def design(columns: list[np.ndarray], index: np.ndarray, counts: np.ndarray):
    xd = np.column_stack([demean(column, index, counts) for column in columns])
    gram = xd.T @ xd
    if np.linalg.matrix_rank(gram) < gram.shape[0]:
        raise ValueError("within design is singular")
    return xd, np.linalg.inv(gram)


def fit_yd(xd: np.ndarray, xtx_inv: np.ndarray, yd: np.ndarray):
    beta = xtx_inv @ (xd.T @ yd)
    resid = yd - xd @ beta
    return float(resid @ resid), beta


def world(hat: np.ndarray, population: np.ndarray) -> tuple[float, float]:
    total = float(hat @ population)
    return total / float(population.sum()), total * 365 / 1e12


def aic_of(sse: float, n: int, parameters: int) -> float:
    return n * log(sse / n) + 2 * parameters


def main() -> None:
    rows, history = load_history(PANEL, DB)
    year, log_y, y, country, region = history_arrays(history)
    order = np.lexsort((year, country))
    year, log_y, y, country, region = (array[order] for array in (year, log_y, y, country, region))
    index = group_index(country)
    counts = np.bincount(index)
    n, g = int(y.size), int(counts.size)
    yd = demean(y, index, counts)
    fit = estimate_plateau(log_y, y, country, year)

    say(f"sample n={n} countries={g} knot={np.exp(fit.knot):.0f} slope={fit.slope:.4f} se={fit.se_slope:.4f}")
    say(f"slope above {fit.slope_above:.4f} se {fit.se_slope_above:.4f}")
    say(f"rmse knot {fit.rmse:.4f} linear {fit.rmse_linear:.4f}")

    tables = sqlite3.connect(DB).execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    say("gdd tables: " + ", ".join(name for name, in tables))

    numbers: dict[str, str] = {}

    def put(name: str, value: str) -> None:
        numbers[spell(name)] = value

    # --- inference at the selected knot ---
    z_above = fit.slope_above / fit.se_slope_above
    z_equal = (fit.slope_above - fit.slope) / fit.se_slope_above
    put("revSlopeAboveP", f"{normal_p(z_above):.2f}")
    put("revSlopeAboveLo", f2(fit.slope_above - Z95 * fit.se_slope_above))
    put("revSlopeAboveHi", f2(fit.slope_above + Z95 * fit.se_slope_above))
    put("revDoubling", f2(fit.slope * LN2))
    say(
        f"Wald slope-above=0: z={z_above:.2f} p={normal_p(z_above):.3f} "
        f"CI {fit.slope_above - Z95 * fit.se_slope_above:.2f} to {fit.slope_above + Z95 * fit.se_slope_above:.2f}"
    )
    say(
        f"Wald slope-above=slope-below, ignoring covariance: z={z_equal:.2f} p={normal_p(z_equal):.3f} "
        "(descriptive only; the formal test is the Hansen bootstrap)"
    )

    xd_lin, inv_lin = design([log_y], index, counts)
    sse_lin, beta_lin = fit_yd(xd_lin, inv_lin, yd)
    iid_var = (sse_lin / (n - g - 1)) * inv_lin[0, 0]
    (slope_lin,), (se_lin,), sse_lin_check = within([log_y], y, country)
    if abs(sse_lin - sse_lin_check) > 1e-6:
        raise AssertionError(f"linear SSE mismatch {sse_lin} vs {sse_lin_check}")
    ratio = fit.se_slope / se_lin if False else None
    # Clustered SE of the linear slope, for the effective-sample comparison.
    se_cluster_lin = se_lin
    se_iid_lin = float(np.sqrt(iid_var))
    n_eff = n * (se_iid_lin / se_cluster_lin) ** 2
    put("revLinearSECluster", f2(se_cluster_lin))
    put("revLinearSEIid", f2(se_iid_lin))
    put("revNeff", f"{n_eff:.0f}")
    put("revSeRatio", f2(se_cluster_lin / se_iid_lin))
    say(f"linear slope {slope_lin:.3f} clustered SE {se_cluster_lin:.3f} iid SE {se_iid_lin:.3f} n_eff {n_eff:.0f}")

    z_year = fit.slope_year_fe / fit.se_slope_year_fe
    years_fe = sorted(set(year.tolist()))[1:]
    dummies = [(year == value).astype(float) for value in years_fe]
    beta_lin_year, se_lin_year, _ = within([log_y, *dummies], y, country)
    slope_lin_year, se_lin_year = float(beta_lin_year[0]), float(se_lin_year[0])
    put("revYearFEP", f"{normal_p(z_year):.3f}")
    put("revLinearYearFEP", f"{normal_p(slope_lin_year / se_lin_year):.2f}")
    say(
        f"year-FE plateau slope {fit.slope_year_fe:.3f} se {fit.se_slope_year_fe:.3f} p={normal_p(z_year):.3f}; "
        f"linear {slope_lin_year:.3f} se {se_lin_year:.3f} p={normal_p(slope_lin_year / se_lin_year):.3f}"
    )
    sse_plat, beta_plat = fit_yd(*design([plateau(log_y, fit.knot)], index, counts), yd)
    se_iid_plat = float(np.sqrt((sse_plat / (n - g - 1)) * design([plateau(log_y, fit.knot)], index, counts)[1][0, 0]))
    put("revPlateauSEIid", f2(se_iid_plat))
    put("revPlateauNeff", f"{n * (se_iid_plat / fit.se_slope) ** 2:.0f}")
    say(f"plateau iid SE {se_iid_plat:.3f} clustered {fit.se_slope:.3f} n_eff {n * (se_iid_plat / fit.se_slope) ** 2:.0f}")

    # --- designs on the knot grid ---
    share_below = np.array([np.mean(log_y <= knot) for knot in KNOT_GRID])
    keep = (share_below >= TRIM) & (share_below <= 1 - TRIM)
    say(f"Hansen trim {TRIM:.0%}: {int(keep.sum())} of {KNOT_GRID.size} knots, "
        f"${np.exp(KNOT_GRID[keep][0]):.0f} to ${np.exp(KNOT_GRID[keep][-1]):.0f}")

    kink_designs = []
    plat_designs = []
    for knot in KNOT_GRID:
        kink_designs.append(design([plateau(log_y, knot), np.maximum(log_y - knot, 0.0)], index, counts))
        plat_designs.append(design([plateau(log_y, knot)], index, counts))

    def sup_stats(yd_draw: np.ndarray):
        sse0, _ = fit_yd(xd_lin, inv_lin, yd_draw)
        kink = np.empty(KNOT_GRID.size)
        plat = np.empty(KNOT_GRID.size)
        for i, (kink_d, plat_d) in enumerate(zip(kink_designs, plat_designs)):
            kink[i] = fit_yd(*kink_d, yd_draw)[0]
            plat[i] = fit_yd(*plat_d, yd_draw)[0]
        kink_t = np.where(keep, n * (sse0 - kink) / kink, -np.inf)
        plat_t = np.where(keep, n * (sse0 - plat) / plat, -np.inf)
        return float(kink_t.max()), float(plat_t.max()), int(np.argmax(kink_t)), int(np.argmax(plat_t))

    f_kink, f_plat, i_kink, i_plat = sup_stats(yd)
    say(f"sup-F kink {f_kink:.2f} at ${np.exp(KNOT_GRID[i_kink]):.0f}; "
        f"sup-F plateau {f_plat:.2f} at ${np.exp(KNOT_GRID[i_plat]):.0f}")

    # Residual-vector bootstrap under the linear null. Vectors are swapped
    # only between countries with the same number of waves.
    resid_lin = yd - xd_lin @ beta_lin
    vectors = [resid_lin[index == i] for i in range(g)]
    by_length: dict[int, list[int]] = {}
    for i, vector in enumerate(vectors):
        by_length.setdefault(vector.size, []).append(i)
    rng = np.random.default_rng(SEED)
    boot_kink = np.empty(DRAWS)
    boot_plat = np.empty(DRAWS)
    fitted = xd_lin @ beta_lin
    for draw in range(DRAWS):
        parts = []
        for i, vector in enumerate(vectors):
            donor = by_length[vector.size][int(rng.integers(len(by_length[vector.size])))]
            parts.append(vectors[donor])
        y_star = fitted + np.concatenate(parts)
        boot_kink[draw], boot_plat[draw], _, _ = sup_stats(y_star)
        if draw % 200 == 0:
            say(f"  hansen draw {draw}")
    p_kink = (1 + np.sum(boot_kink >= f_kink)) / (DRAWS + 1)
    p_plat = (1 + np.sum(boot_plat >= f_plat)) / (DRAWS + 1)
    put("revHansenDraws", f"{DRAWS}")
    put("revHansenF", f1(f_kink))
    put("revHansenP", f"{p_kink:.2f}")
    put("revPlateauF", f1(f_plat))
    put("revPlateauP", f"{p_plat:.2f}")
    put("revTrim", pct(TRIM))
    say(f"Hansen kink vs linear: F={f_kink:.2f} bootstrap p={p_kink:.3f}")
    say(f"Plateau vs linear: F={f_plat:.2f} bootstrap p={p_plat:.3f}")

    # --- alternative forms, fitted once ---
    forms: dict[str, dict] = {}

    def remember(name: str, parameters: int, sse: float, predict):
        forms[name] = {"p": parameters, "sse": sse, "rmse": sqrt(sse / n), "aic": aic_of(sse, n, parameters), "predict": predict}

    remember("linear", 1, sse_lin, lambda ly, b=float(beta_lin[0]): b * ly)

    sse_q, beta_q = fit_yd(*design([log_y, log_y ** 2], index, counts), yd)
    b1, b2 = (float(v) for v in beta_q)
    vertex = np.exp(-b1 / (2 * b2)) if b2 != 0 else np.nan
    remember("quadratic", 2, sse_q, lambda ly, b1=b1, b2=b2: b1 * ly + b2 * ly ** 2)
    say(f"quadratic b1={b1:.3f} b2={b2:.3f} vertex income={vertex:.0f} rmse={sqrt(sse_q / n):.3f}")
    put("revQuadB1", f2(b1))
    put("revQuadB2", f2(b2))
    put("revQuadVertex", tex_dollars(vertex))

    best_ll = None
    m_grid = np.linspace(log(3_000), log(60_000), 25)
    s_grid = np.linspace(0.3, 2.0, 18)
    for mid in m_grid:
        for scale in s_grid:
            curve = 1 / (1 + np.exp(-(log_y - mid) / scale))
            sse, beta = fit_yd(*design([curve], index, counts), yd)
            if best_ll is None or sse < best_ll[0]:
                best_ll = (sse, float(beta[0]), float(mid), float(scale))
    sse_ll, b_ll, m_ll, s_ll = best_ll
    remember(
        "loglogistic",
        3,
        sse_ll,
        lambda ly, b=b_ll, m=m_ll, s=s_ll: b / (1 + np.exp(-(ly - m) / s)),
    )
    say(f"log-logistic b={b_ll:.2f} midpoint=${np.exp(m_ll):.0f} scale={s_ll:.2f} rmse={sqrt(sse_ll / n):.3f}")
    put("revLogisticB", f2(b_ll))
    put("revLogisticMid", tex_dollars(np.exp(m_ll)))
    put("revLogisticS", f2(s_ll))

    best_mm = None
    for level in np.exp(KNOT_GRID):
        curve = np.exp(log_y) / (np.exp(log_y) + level)
        sse, beta = fit_yd(*design([curve], index, counts), yd)
        if best_mm is None or sse < best_mm[0]:
            best_mm = (sse, float(beta[0]), float(level))
    sse_mm, b_mm, k_mm = best_mm
    remember(
        "michaelis",
        2,
        sse_mm,
        lambda ly, b=b_mm, k=k_mm: b * np.exp(ly) / (np.exp(ly) + k),
    )
    say(f"michaelis b={b_mm:.2f} k=${k_mm:.0f} rmse={sqrt(sse_mm / n):.3f}")
    put("revMmB", f2(b_mm))
    put("revMmK", tex_dollars(k_mm))

    sse_p, _ = fit_yd(*design([plateau(log_y, fit.knot)], index, counts), yd)
    remember("plateau", 2, sse_p, lambda ly, b=fit.slope, k=fit.knot: b * np.minimum(ly, k))
    say("form RMSE " + ", ".join(f"{name} {row['rmse']:.3f} AIC {row['aic']:.1f}" for name, row in forms.items()))

    # --- country trajectories ---
    anchors = {
        row["iso3"]: (float(row["protein_g_per_day"]), float(row["gdp_pc_ppp_2017"]))
        for row in history
        if int(row["year"]) == ANCHOR_YEAR
    }
    india_d, india_y = anchors["IND"]
    put("revIndiaY", tex_dollars(india_y))
    put("revIndiaD", f1(india_d))
    put("revIndiaStep", f1(fit.slope * log(13_000 / india_y)))
    slope_at = {}
    for knot in KNOT_GRID:
        sse, beta = fit_yd(*design([plateau(log_y, knot)], index, counts), yd)
        slope_at[float(knot)] = float(beta[0])
    knot_30 = log(30_000)
    gain_30 = slope_at[knot_30] * log(30_000 / india_y)
    put("revIndiaGain30", f1(gain_30))
    put("revSlopeAt30", f2(slope_at[knot_30]))
    say(f"India 2018 income {india_y:.0f} intake {india_d:.2f}; doubling {fit.slope * LN2:.2f}; "
        f"step to 13k {fit.slope * log(13_000 / india_y):.2f}; "
        f"self-consistent 30k gain {gain_30:.2f} at slope {slope_at[knot_30]:.2f}")

    # Bootstrap draws already stored by si_analysis.py. Apply them; do not redraw.
    draw_rows = np.loadtxt(BOOT, delimiter=",", skiprows=1)
    draw_knot = np.log(draw_rows[:, 1])
    draw_slope = draw_rows[:, 2]

    def projected(iso, income, predict):
        protein, y0 = anchors[iso]
        return protein + predict(log(income)) - predict(log(y0))

    # Collect 2100 and paths.
    by_scen: dict[str, list[dict]] = {s: [] for s in SCENARIOS}
    for row in rows:
        if row["population"] == "" or row["iso3"] not in anchors:
            continue
        by_scen[row["scenario"]].append(row)

    def frame(scenario: str, year_wanted: int):
        chosen = [row for row in by_scen[scenario] if int(row["year"]) == year_wanted]
        iso = np.array([row["iso3"] for row in chosen])
        income = np.array([float(row["gdp_pc_ppp_2017"]) for row in chosen])
        pop = np.array([float(row["population"]) for row in chosen])
        return iso, income, pop

    def hats(iso, income, predict):
        return np.array([projected(code, y_i, predict) for code, y_i in zip(iso, income)])

    form_2100 = {name: {} for name in forms}
    country_span = {}
    for name, spec in forms.items():
        lows, highs = [], []
        for scenario in SCENARIOS:
            iso, income, pop = frame(scenario, 2100)
            hat = hats(iso, income, spec["predict"])
            form_2100[name][scenario] = world(hat, pop)
            lows.append(hat.min())
            highs.append(hat.max())
        country_span[name] = (min(lows), max(highs))
        say(f"  2100 {name}: " + " ".join(f"SSP{s} {form_2100[name][s][0]:.2f}" for s in SCENARIOS)
            + f" country {country_span[name][0]:.1f} to {country_span[name][1]:.1f}")

    usable = [name for name, span in country_span.items() if span[0] > 0 and span[1] < 200]
    say("forms inside 30-160 g: " + ", ".join(usable))
    weights = np.array([np.exp(-0.5 * (forms[name]["aic"] - min(forms[u]["aic"] for u in usable))) for name in usable])
    weights /= weights.sum()
    averaged = {}
    for scenario in SCENARIOS:
        intake = sum(weights[i] * form_2100[name][scenario][0] for i, name in enumerate(usable))
        tonnes = sum(weights[i] * form_2100[name][scenario][1] for i, name in enumerate(usable))
        averaged[scenario] = (intake, tonnes)
        put(f"revAvgSSP{scenario}", f1(intake))
    avg_vals = [averaged[s][0] for s in SCENARIOS]
    put("revAvgRange", f1(max(avg_vals) - min(avg_vals)))
    say("AIC weights " + ", ".join(f"{name} {w:.2f}" for name, w in zip(usable, weights)))
    say("averaged " + " ".join(f"SSP{s} {averaged[s][0]:.2f}" for s in SCENARIOS))

    # Frozen, age-sex, saturated, trimmed.
    frozen = {}
    saturated = {}
    agesex = {}
    for scenario in SCENARIOS:
        iso, income, pop = frame(scenario, 2100)
        frozen_hat = np.array([anchors[code][0] for code in iso])
        frozen[scenario] = world(frozen_hat, pop)
        sat_hat = np.array([
            anchors[code][0] + fit.slope * (fit.knot - min(log(anchors[code][1]), fit.knot))
            for code in iso
        ])
        saturated[scenario] = world(sat_hat, pop)
        # Age-sex from the stored projection, same countries.
        import csv
        with (RESULTS / f"ssp{scenario}.csv").open(newline="", encoding="utf-8") as handle:
            stored = [rec for rec in csv.DictReader(handle) if rec["year"] == "2100"]
        pop_s = np.array([float(rec["population"]) for rec in stored])
        hat_s = np.array([float(rec["protein_hat_age_sex_g_per_day"]) for rec in stored])
        agesex[scenario] = world(hat_s, pop_s)
        say(f"SSP{scenario} frozen {frozen[scenario][0]:.2f} ({frozen[scenario][1]:.1f} Mt) "
            f"saturated {saturated[scenario][0]:.2f} age-sex {agesex[scenario][0]:.2f} ({agesex[scenario][1]:.1f} Mt)")

    # Trimmed slope, projected for every country.
    resid = yd - demean(fit.slope * plateau(log_y, fit.knot), index, counts)
    rms = np.sqrt(np.bincount(index, weights=resid ** 2) / counts)
    countries = np.array([country[index == i][0] for i in range(g)])
    for count, label in ((2, "Two"), (5, "Five")):
        dropped = countries[np.argsort(rms)[::-1][:count]]
        keep_row = ~np.isin(country, dropped)
        trimmed = estimate_plateau(log_y[keep_row], y[keep_row], country[keep_row], year[keep_row])
        predict = lambda ly, b=trimmed.slope, k=trimmed.knot: b * np.minimum(ly, k)
        intakes = []
        for scenario in SCENARIOS:
            iso, income, pop = frame(scenario, 2100)
            intakes.append(world(hats(iso, income, predict), pop)[0])
        say(f"trim {label} drop {','.join(dropped)} knot {np.exp(trimmed.knot):.0f} "
            f"slope {trimmed.slope:.2f} 2100 " + " ".join(f"{v:.2f}" for v in intakes))
        put(f"revTrim{label}Countries", ", ".join(dropped))
        for scenario, intake in zip(SCENARIOS, intakes):
            put(f"revTrim{label}SSP{scenario}", f1(intake))

    # Jumps.
    jumps = []
    for code in countries:
        keep_row = country == code
        yy, vv = year[keep_row], y[keep_row]
        if yy.size < 2:
            continue
        change = np.abs(np.diff(vv)).max()
        jumps.append((change, code, float(vv.min()), float(vv.max())))
    jumps.sort(reverse=True)
    say("largest wave jumps: " + "; ".join(f"{code} {chg:.1f} ({lo:.1f}-{hi:.1f})" for chg, code, lo, hi in jumps[:6]))
    put("revJumpOne", jumps[0][1])
    put("revJumpOneG", f1(jumps[0][0]))
    put("revJumpTwo", jumps[1][1])
    put("revJumpTwoG", f1(jumps[1][0]))

    # Bootstrap distribution of world intake, paired differences, peaks, India.
    import csv
    paths = {}
    for scenario in SCENARIOS:
        with (RESULTS / f"ssp{scenario}.csv").open(newline="", encoding="utf-8") as handle:
            stored = [rec for rec in csv.DictReader(handle) if rec["population"]]
        years = sorted({int(rec["year"]) for rec in stored if int(rec["year"]) >= 2020})
        paths[scenario] = {}
        for yr in years:
            block = [rec for rec in stored if int(rec["year"]) == yr]
            paths[scenario][yr] = (
                np.array([rec["iso3"] for rec in block]),
                np.array([float(rec["gdp_pc_ppp_2017"]) for rec in block]),
                np.array([float(rec["population"]) for rec in block]),
            )

    intake_draws = {s: np.empty(draw_knot.size) for s in SCENARIOS}
    tonne_draws = {s: np.empty(draw_knot.size) for s in SCENARIOS}
    peak_draws = {s: np.empty(draw_knot.size, dtype=int) for s in SCENARIOS}
    india_draws = {s: np.empty(draw_knot.size) for s in SCENARIOS}
    for i, (knot, slope) in enumerate(zip(draw_knot, draw_slope)):
        predict = lambda ly, b=slope, k=knot: b * np.minimum(ly, k)
        for scenario in SCENARIOS:
            iso, income, pop = paths[scenario][2100]
            hat = hats(iso, income, predict)
            intake_draws[scenario][i], tonne_draws[scenario][i] = world(hat, pop)
            tonnes_by_year = []
            for yr in paths[scenario]:
                iso_y, income_y, pop_y = paths[scenario][yr]
                tonnes_by_year.append(world(hats(iso_y, income_y, predict), pop_y)[1])
            peak_draws[scenario][i] = list(paths[scenario])[int(np.argmax(tonnes_by_year))]
            india_at = next(j for j, code in enumerate(iso) if code == "IND")
            india_draws[scenario][i] = hat[india_at] - anchors["IND"][0]
    point = {s: form_2100["plateau"][s] for s in SCENARIOS}
    say("bootstrap median vs point:")
    for scenario in SCENARIOS:
        draws = intake_draws[scenario]
        lo, hi = np.quantile(draws, [0.05, 0.95])
        put(f"revMedSSP{scenario}", f1(np.median(draws)))
        put(f"revLoSSP{scenario}", f1(lo))
        put(f"revHiSSP{scenario}", f1(hi))
        put(f"revPointSSP{scenario}", f1(point[scenario][0]))
        put(f"revMtSSP{scenario}", f"{point[scenario][1]:.0f}")
        tlo, thi = np.quantile(tonne_draws[scenario], [0.05, 0.95])
        put(f"revMtLoSSP{scenario}", f"{tlo:.0f}")
        put(f"revMtHiSSP{scenario}", f"{thi:.0f}")
        put(f"revMtMedSSP{scenario}", f"{np.median(tonne_draws[scenario]):.0f}")
        skew = (draws.mean() - np.median(draws)) / draws.std(ddof=1)
        say(f"  SSP{scenario} point {point[scenario][0]:.2f} median {np.median(draws):.2f} "
            f"{lo:.2f}-{hi:.2f} skew-proxy {skew:.2f}")
        peaks = peak_draws[scenario]
        put(f"revPeakSSP{scenario}", str(int(np.median(peaks))))
        put(f"revPeakLoSSP{scenario}", str(int(np.quantile(peaks, 0.05))))
        put(f"revPeakHiSSP{scenario}", str(int(np.quantile(peaks, 0.95))))
        say(f"  peak SSP{scenario} median {np.median(peaks):.0f} "
            f"5-95 {np.quantile(peaks, 0.05):.0f}-{np.quantile(peaks, 0.95):.0f}")

    range_draws = np.max([intake_draws[s] for s in SCENARIOS], axis=0) - np.min([intake_draws[s] for s in SCENARIOS], axis=0)
    put("revRangeMed", f1(np.median(range_draws)))
    put("revRangeLo", f1(np.quantile(range_draws, 0.05)))
    put("revRangeHi", f1(np.quantile(range_draws, 0.95)))
    say(f"paired range median {np.median(range_draws):.2f} "
        f"5-95 {np.quantile(range_draws, 0.05):.2f}-{np.quantile(range_draws, 0.95):.2f}")
    for scenario in SCENARIOS:
        if scenario == "1":
            continue
        diff = intake_draws[scenario] - intake_draws["1"]
        put(f"revDiffSSP{scenario}", f1(np.median(diff)))
        put(f"revDiffLoSSP{scenario}", f1(np.quantile(diff, 0.05)))
        put(f"revDiffHiSSP{scenario}", f1(np.quantile(diff, 0.95)))
        say(f"  SSP{scenario}-SSP1 median {np.median(diff):.2f} "
            f"5-95 {np.quantile(diff, 0.05):.2f} to {np.quantile(diff, 0.95):.2f}")

    for scenario in ("1", "3", "5"):
        put(f"revIndiaGainSSP{scenario}", f1(np.median(india_draws[scenario])))
        put(f"revIndiaGainLoSSP{scenario}", f1(np.quantile(india_draws[scenario], 0.05)))
        put(f"revIndiaGainHiSSP{scenario}", f1(np.quantile(india_draws[scenario], 0.95)))
        say(f"India gain SSP{scenario} median {np.median(india_draws[scenario]):.2f} "
            f"5-95 {np.quantile(india_draws[scenario], 0.05):.2f} to {np.quantile(india_draws[scenario], 0.95):.2f}")

    # 2050 growth from 2020, plateau.
    predict_main = forms["plateau"]["predict"]
    for scenario in SCENARIOS:
        iso0, income0, pop0 = frame(scenario, 2020)
        iso1, income1, pop1 = frame(scenario, 2050)
        w0 = world(hats(iso0, income0, predict_main), pop0)
        w1 = world(hats(iso1, income1, predict_main), pop1)
        put(f"revY2020SSP{scenario}", f1(w0[0]))
        put(f"revY2050SSP{scenario}", f1(w1[0]))
        put(f"revMt2020SSP{scenario}", f"{w0[1]:.0f}")
        put(f"revMt2050SSP{scenario}", f"{w1[1]:.0f}")
        put(f"revGrowSSP{scenario}", f"{100 * (w1[1] / w0[1] - 1):.0f}")
        say(f"SSP{scenario} 2020 {w0[0]:.2f} g {w0[1]:.1f} Mt -> 2050 {w1[0]:.2f} g {w1[1]:.1f} Mt "
            f"({100 * (w1[1] / w0[1] - 1):.1f}% tonnes)")

    # Shapley decomposition of SSP3 - SSP1 tonnes into population size,
    # population shares, and intake.
    def state(scenario: str):
        iso, income, pop = frame(scenario, 2100)
        hat = hats(iso, income, predict_main)
        return pop.sum(), pop / pop.sum(), hat

    s1, s3 = state("1"), state("3")

    def tonnes_of(scale, shares, intake):
        return scale * float(shares @ intake) * 365 / 1e12

    from itertools import permutations
    factors = ("scale", "shares", "intake")
    bag = {name: [] for name in factors}
    base_states = {"1": s1, "3": s3}
    for perm in permutations(factors):
        current = [s1[0], s1[1], s1[2]]
        previous = tonnes_of(*current)
        for factor in perm:
            slot = factors.index(factor)
            current[slot] = s3[slot]
            updated = tonnes_of(*current)
            bag[factor].append(updated - previous)
            previous = updated
    parts = {name: float(np.mean(vals)) for name, vals in bag.items()}
    gap = tonnes_of(*s3) - tonnes_of(*s1)
    say(f"Shapley gap {gap:.2f} = size {parts['scale']:.2f} + shares {parts['shares']:.2f} + intake {parts['intake']:.2f}")
    if abs(sum(parts.values()) - gap) > 1e-6:
        raise AssertionError("Shapley parts do not sum to the gap")
    put("revGap", f"{gap:.0f}")
    put("revGapSize", f"{parts['scale']:.0f}")
    put("revGapShares", f"{parts['shares']:.0f}")
    put("revGapIntake", f"{parts['intake']:.0f}")
    put("revGapSizeShare", f"{100 * parts['scale'] / gap:.0f}")
    put("revGapSharesShare", f"{100 * parts['shares'] / gap:.0f}")
    put("revGapIntakeShare", f"{100 * parts['intake'] / gap:.0f}")

    # Same gap under the other forms, for the functional-form sensitivity.
    for name in forms:
        def state_form(scenario: str, spec=forms[name]):
            iso, income, pop = frame(scenario, 2100)
            return pop.sum(), pop / pop.sum(), hats(iso, income, spec["predict"])
        a, b = state_form("1"), state_form("3")
        form_gap = tonnes_of(*b) - tonnes_of(*a)
        put(f"revFormGap{name}", f"{form_gap:.0f}")
        say(f"  SSP3-SSP1 tonnes under {name}: {form_gap:.1f}")

    # Splice continuity. The base year is the one build_panel uses: 2015, or
    # 2020 where the OECD series starts later. For a 2015 base, compare
    # observed 2018 income with the log-linear bridge to spliced 2020.
    from build_panel import _wdi, base_year
    from gdp_per_capita import gdp_per_capita

    income_wdi = _wdi(ROOT / "dataset" / "gdp_ppp_2017int_full.csv")
    oecd_map = {
        (row.iso3, row.scenario, row.year): row
        for row in gdp_per_capita(
            ROOT / "dataset" / "gdp_oecd_envgrowth2025.csv",
            ROOT / "dataset" / "wcde_v3_age_sex.csv",
            DB,
        )
    }
    spliced = {}
    for row in rows:
        if row["scenario"] == "1" and row["income_source"] == "oecd_indexed" and row["year"] == "2020":
            spliced[row["iso3"]] = float(row["gdp_pc_ppp_2017"])
    base_2020 = []
    gaps, grams, pops = [], [], []
    covid_grams = []
    pop_2020 = frame("1", 2020)
    pop_of = dict(zip(pop_2020[0].tolist(), pop_2020[2].tolist()))
    for code, y2020 in spliced.items():
        series = income_wdi.get(code, {})
        y2018 = series.get(2018)
        y2015 = series.get(2015)
        if y2018 is None or base_year(code, income_wdi, oecd_map) is None:
            continue
        if base_year(code, income_wdi, oecd_map) == 2020:
            change = fit.slope * (
                plateau(np.array([log(y2020)]), fit.knot)[0] - plateau(np.array([log(y2018)]), fit.knot)[0]
            )
            base_2020.append((code, y2018, y2020, change))
            covid_grams.append(change)
            continue
        log_implied = log(y2015) + 0.6 * (log(y2020) - log(y2015))
        gap_log = log(y2018) - log_implied
        shift = fit.slope * (
            plateau(np.array([log_implied]), fit.knot)[0] - plateau(np.array([log(y2018)]), fit.knot)[0]
        )
        gaps.append(gap_log)
        grams.append(shift)
        pops.append(pop_of.get(code, np.nan))
    gaps, grams, pops = np.array(gaps), np.array(grams), np.array(pops)
    finite = np.isfinite(pops)
    weighted_g = float(np.average(grams[finite], weights=pops[finite]))
    say(f"splice n={gaps.size} log gap median {np.median(gaps):.3f} "
        f"5-95 {np.quantile(gaps, 0.05):.3f} to {np.quantile(gaps, 0.95):.3f}")
    say(f"gram shift median {np.median(grams):.3f} 5-95 {np.quantile(grams, 0.05):.3f} to {np.quantile(grams, 0.95):.3f} "
        f"pop-weighted {weighted_g:.3f}")
    say("t0=2020 countries: " + "; ".join(
        f"{code} 2018 {y0:.0f} -> 2020 {y1:.0f} ({100 * (y1 / y0 - 1):+.0f}%)" for code, y0, y1, _ in base_2020
    ))
    put("revSpliceN", str(int(gaps.size)))
    put("revSpliceLogMed", f2(np.median(gaps)))
    put("revSpliceLogLo", f2(np.quantile(gaps, 0.05)))
    put("revSpliceLogHi", f2(np.quantile(gaps, 0.95)))
    put("revSpliceGMed", f2(np.median(grams)))
    put("revSpliceGLo", f2(np.quantile(grams, 0.05)))
    put("revSpliceGHi", f2(np.quantile(grams, 0.95)))
    put("revSpliceGWorld", f2(weighted_g))
    if base_2020:
        ratios = np.array([y1 / y0 for _, y0, y1, _ in base_2020])
        covid = np.array(covid_grams)
        put("revCovidN", str(len(base_2020)))
        put("revCovidMed", f"{100 * (np.median(ratios) - 1):.0f}")
        put("revCovidMin", f"{100 * (ratios.min() - 1):.0f}")
        put("revCovidMax", f"{100 * (ratios.max() - 1):.0f}")
        put("revCovidGMed", f2(float(np.median(covid))))
        put("revCovidGLo", f2(float(covid.min())))
        put("revCovidGHi", f2(float(covid.max())))
        say(f"t0=2020 gram change median {np.median(covid):.2f} range {covid.min():.2f} to {covid.max():.2f}")

    # Posterior median of a lognormal estimate versus its posterior mean.
    iso_p, _, pop_p = frame("1", 2020)
    pop_of = dict(zip(iso_p.tolist(), pop_p.tolist()))
    ratios = []
    weights_p = []
    for rec in national_protein(DB):
        if rec.year != 2018 or rec.iso3 not in pop_of:
            continue
        sig = (log(rec.upper_95) - log(rec.lower_95)) / (2 * Z95)
        ratio = float(np.exp(sig ** 2 / 2))
        ratios.append(ratio)
        weights_p.append(pop_of[rec.iso3])
    ratios, weights_p = np.array(ratios), np.array(weights_p)
    mean_ratio = float(np.average(ratios, weights=weights_p))
    put("revMeanRatio", f2(mean_ratio))
    put("revMeanRatioPct", f1(100 * (mean_ratio - 1)))
    say(f"posterior-mean / posterior-median, 2020-population-weighted: {mean_ratio:.4f}")

    # Income-model bound: full saturation minus the OECD path.
    for scenario in SCENARIOS:
        room = saturated[scenario][0] - point[scenario][0]
        put(f"revRoomSSP{scenario}", f1(room))
        put(f"revSatSSP{scenario}", f1(saturated[scenario][0]))
        put(f"revFrozenSSP{scenario}", f1(frozen[scenario][0]))
        put(f"revFrozenMtSSP{scenario}", f"{frozen[scenario][1]:.0f}")
        put(f"revAgeSSP{scenario}", f1(agesex[scenario][0]))
        put(f"revAgeMtSSP{scenario}", f"{agesex[scenario][1]:.0f}")
        say(f"room above OECD path SSP{scenario}: {room:.2f} g (saturated {saturated[scenario][0]:.2f})")

    # Supply equivalent at Bodirsky's 2050 demand/intake ratio of 1.33.
    for scenario in ("2",):
        put("revSupplyFactor", "1.33")
    # numbers for the forms table
    order_names = ("plateau", "linear", "quadratic", "loglogistic", "michaelis")
    labels = {
        "plateau": "Plateau, imposed",
        "linear": "Linear in log income",
        "quadratic": "Quadratic in log income",
        "loglogistic": "Log-logistic",
        "michaelis": "Michaelis--Menten in income",
    }
    for name in order_names:
        spec = forms[name]
        put(f"revRmse{name}", f2(spec["rmse"]))
        put(f"revAic{name}", f"{spec['aic']:.1f}")
        for scenario in SCENARIOS:
            put(f"rev{name}SSP{scenario}", f1(form_2100[name][scenario][0]))
        vals = [form_2100[name][s][0] for s in SCENARIOS]
        put(f"rev{name}Range", f1(max(vals) - min(vals)))

    # Write outputs.
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    header = "% Written by software/revision_analysis.py. Do not edit by hand.\n"
    body = "\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items())
    OUT_NUM.write_text(header + body + "\n", encoding="utf-8")

    def row_cells(name: str) -> str:
        cells = [labels[name], f2(forms[name]["rmse"]), f"{forms[name]['aic']:.0f}"]
        cells += [f1(form_2100[name][s][0]) for s in SCENARIOS]
        cells.append(f1(max(form_2100[name][s][0] for s in SCENARIOS) - min(form_2100[name][s][0] for s in SCENARIOS)))
        return " & ".join(cells) + r" \\"

    form_tex = "\n".join(row_cells(name) for name in order_names)
    (OUT_TAB / "revision_forms.tex").write_text(form_tex + "\n", encoding="utf-8")

    demand_lines = []
    for scenario in SCENARIOS:
        demand_lines.append(
            f"SSP{scenario} & {float(frame(scenario, 2100)[2].sum()) / 1e9:.2f} & "
            f"{f1(point[scenario][0])} & {f1(np.median(intake_draws[scenario]))} & "
            f"{f1(np.quantile(intake_draws[scenario], 0.05))}--{f1(np.quantile(intake_draws[scenario], 0.95))} & "
            f"{point[scenario][1]:.0f} & "
            f"{np.quantile(tonne_draws[scenario], 0.05):.0f}--{np.quantile(tonne_draws[scenario], 0.95):.0f} & "
            f"{f1(agesex[scenario][0])} & {agesex[scenario][1]:.0f} & "
            f"{f1(frozen[scenario][0])} & {frozen[scenario][1]:.0f} \\\\"
        )
    (OUT_TAB / "revision_demand.tex").write_text("\n".join(demand_lines) + "\n", encoding="utf-8")

    decomp = (
        f"Population size & {parts['scale']:.0f} & {100 * parts['scale'] / gap:.0f}\\% \\\\\n"
        f"Population distribution & {parts['shares']:.0f} & {100 * parts['shares'] / gap:.0f}\\% \\\\\n"
        f"Income, through intake & {parts['intake']:.0f} & {100 * parts['intake'] / gap:.0f}\\% \\\\\n"
        f"\\midrule\nSSP3 minus SSP1 & {gap:.0f} & 100\\% \\\\"
    )
    (OUT_TAB / "revision_decomp.tex").write_text(decomp + "\n", encoding="utf-8")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"wrote {OUT_NUM}")


if __name__ == "__main__":
    main()

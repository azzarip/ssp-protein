"""Protein-energy share, Gate G1, and the saturating partial-adjustment model.

pi is the energy-weighted protein share of the diet. The long-run curve is
pooled nonlinear least squares with a Mundlak term. Kappa is chosen on the
hold-out grid, never by in-sample least squares with country effects.
"""

from __future__ import annotations

import csv
import sqlite3
import sys
from collections import defaultdict

import numpy as np

from age_structure import UNDER_FIVE, _gdd_group
from fit_demand import anchored_prediction, estimate_plateau, load_history
from model_data import DATA, EXPECTED_AGES, RESULTS, annual_income, fnum, read_supply, share_year, standard_energy, study_isos
from model_fit import fit_fixed_ceiling, fit_fixed_level, fit_saturating, grid_best, predict_path, select_kappa, sse_at_ceiling, star

STARTS = [(0.08, 0.15, 6000, 1.0, 0.0), (0.10, 0.18, 12000, 1.4, 0.0), (0.12, 0.22, 25000, 2.0, 0.0)]
ORIGINS = (2000, 2005, 2010)


def _strata(db):
    found = set()
    grouped = defaultdict(list)
    query = """
        SELECT iso3, age, female, year, median, lowerci_95, upperci_95
        FROM total_proteins
        WHERE urban = 999 AND edu = 999 AND age <> 999 AND female <> 999
    """
    with sqlite3.connect(db) as con:
        for iso, age, female, year, median, lower, upper in con.execute(query):
            if median is None:
                continue
            age = round(float(age), 1)
            found.add(age)
            lower = None if lower is None else float(lower)
            upper = None if upper is None else float(upper)
            grouped[(iso, int(year))].append((age, int(female), float(median), lower, upper))
    if found != EXPECTED_AGES:
        raise ValueError(f"GDD ages deviate from Section 0: {sorted(found ^ EXPECTED_AGES)}")
    return grouped


def _rho(cells, draw=None, bound="median"):
    acc = defaultdict(lambda: [0.0, 0.0])
    for i, (age, female, median, lower, upper) in enumerate(cells):
        lo = median if lower is None else lower
        hi = median if upper is None else upper
        if draw is not None:
            value = float(np.clip(draw[i], min(lo, hi), max(lo, hi)))
        elif bound == "upper":
            value = hi
        elif bound == "lower":
            value = lo
        else:
            value = median
        weight = UNDER_FIVE.get(age, 1.0)
        slot = acc[(_gdd_group(age), female)]
        slot[0] += weight * value / standard_energy(age)
        slot[1] += weight
    rho = {key: num / den for key, (num, den) in acc.items() if den > 0}
    for sex in (0, 1):
        if ("95--99", sex) in rho:
            rho[("100+", sex)] = rho[("95--99", sex)]
    return rho


def _pi(share, rho, e_ref):
    num = den = 0.0
    for key, weight in share.items():
        if key not in rho or key not in e_ref:
            return None
        num += weight * rho[key] * e_ref[key]
        den += weight * e_ref[key]
    return None if den <= 0 else 4.0 * num / den


def observed(e_ref, shares, db=None):
    """Country-wave protein-energy shares and 2018 stratum densities."""
    strata = _strata(db or DATA / "gdd.db")
    with sqlite3.connect(db or DATA / "gdd.db") as con:
        income = {iso: int(code) for iso, code in con.execute("SELECT iso3, income_class FROM countries")}
    rows, rho_2018, skipped = [], {}, 0
    for (iso, year), cells in strata.items():
        share = shares.get((iso, 2, share_year(year)))
        if not share:
            skipped += 1
            continue
        rho = _rho(cells)
        value = _pi(share, rho, e_ref)
        if value is None:
            skipped += 1
            continue
        rows.append({
            "iso3": iso, "year": year, "pi": value,
            "share_year": share_year(year), "income_class": income.get(iso, ""),
        })
        if year == 2018:
            rho_2018[iso] = rho
    print(f"pi rows={len(rows)} skipped={skipped}", file=sys.stderr)
    return rows, rho_2018, income, strata


def _smooth(supply, iso, year, column):
    found = []
    for offset in (-1, 0, 1):
        value = fnum(supply.get((iso, year + offset), {}), column)
        if value is not None and value > 0:
            found.append(value)
    return float(np.mean(found)) if found else None


def gate_g1(pi_rows, supply=None):
    """omega = averaged Food Balance protein / absolute intake. Intake = ADER * pi / 4."""
    supply = supply if supply is not None else read_supply()
    pi = {(row["iso3"], int(row["year"])): float(row["pi"]) for row in pi_rows}
    out = []
    for (iso, year), share in pi.items():
        if year != 2018:
            continue
        ader = fnum(supply.get((iso, 2018), {}), "ader_kcal")
        des = fnum(supply.get((iso, 2018), {}), "des_kcal")
        protein = _smooth(supply, iso, 2018, "protein_supply_g")
        pop = fnum(supply.get((iso, 2018), {}), "population") or 0.0
        if not ader or not protein or ader <= 0 or share <= 0:
            continue
        intake = ader * share / 4.0
        out.append((iso, intake, protein, protein / intake, "" if not des else des / ader, pop))
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "g1_reconciliation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "I_g", "S_g", "omega", "omega_E"))
        for iso, intake, protein, omega, omega_e, _pop in out:
            energy = "" if omega_e == "" else f"{omega_e:.6g}"
            writer.writerow((iso, f"{intake:.6g}", f"{protein:.6g}", f"{omega:.6g}", energy))
    omega = np.array([row[3] for row in out], float)
    weight = np.array([row[5] for row in out], float)
    below = float(np.mean(omega < 1)) if omega.size else float("nan")
    order = np.argsort(omega)
    cumulative = np.cumsum(weight[order])
    median = float(omega[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])]) if weight.sum() else float("nan")
    passed = bool(below <= 0.10 and median > 1)
    print(f"G1 {'pass' if passed else 'fail'}: share omega<1 = {below:.3f}, weighted median = {median:.3f}, n={len(out)}", file=sys.stderr)
    return {"pass": passed, "below": below, "median": median, "n": len(out), "rows": out}


def _pi_bound(strata, shares, e_ref, bound: str) -> dict[str, float]:
    """2018 protein-energy share with every GDD stratum set to one confidence bound."""
    out = {}
    for (iso, year), cells in strata.items():
        if year != 2018:
            continue
        share = shares.get((iso, 2, share_year(year)))
        if not share:
            continue
        value = _pi(share, _rho(cells, bound=bound), e_ref)
        if value:
            out[iso] = value
    return out


def _share_below(pi_map: dict[str, float], supply) -> tuple[float, int]:
    omega = []
    for iso, share in pi_map.items():
        ader = fnum(supply.get((iso, 2018), {}), "ader_kcal")
        protein = _smooth(supply, iso, 2018, "protein_supply_g")
        if not ader or not protein or ader <= 0 or share <= 0:
            continue
        omega.append(protein / (ader * share / 4.0))
    if not omega:
        return float("nan"), 0
    return float(np.mean(np.array(omega) < 1)), len(omega)


def _income_bins(g1_rows):
    """Omega against 2018 income, in quintiles of income."""
    wages = annual_income()
    kept = []
    for iso, _intake, _protein, omega, _energy, _pop in g1_rows:
        income = wages.get((iso, 2018))
        if income and income > 0:
            kept.append((iso, float(income), float(omega)))
    kept.sort(key=lambda item: item[1])
    edges = [int(round(i * len(kept) / 5)) for i in range(6)]
    table = []
    assigned = []
    for quintile in range(5):
        block = kept[edges[quintile]:edges[quintile + 1]]
        if not block:
            continue
        income = np.array([row[1] for row in block])
        omega = np.array([row[2] for row in block])
        table.append({
            "quintile": str(quintile + 1),
            "n": str(len(block)),
            "income_min": f"{float(income.min()):.8g}",
            "income_max": f"{float(income.max()):.8g}",
            "median_omega": f"{float(np.median(omega)):.6g}",
            "share_below_1": f"{float(np.mean(omega < 1)):.6g}",
        })
        for iso, inc, om in block:
            assigned.append((iso, inc, om, quintile + 1))
    with (RESULTS / "g1_income.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "income", "log_income", "omega", "quintile"))
        for iso, inc, om, quintile in assigned:
            writer.writerow((iso, f"{inc:.8g}", f"{np.log(inc):.6g}", f"{om:.6g}", quintile))
    with (RESULTS / "g1_quintiles.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("quintile", "n", "income_min", "income_max", "median_omega", "share_below_1"))
        writer.writeheader()
        writer.writerows(table)
    print(
        "G1 income quintiles: " + "; ".join(
            f"Q{row['quintile']} median {row['median_omega']} share<1 {row['share_below_1']}" for row in table
        ),
        file=sys.stderr,
    )
    return table


def _join(pi_rows, history):
    pi = {(row["iso3"], int(row["year"])): float(row["pi"]) for row in pi_rows}
    kept = []
    for row in history:
        income = float(row["gdp_pc_ppp_2017"])
        key = (row["iso3"], int(row["year"]))
        if key in pi and income > 0:
            kept.append((key[0], key[1], income, pi[key]))
    if len(kept) < 50:
        raise ValueError(f"only {len(kept)} country-waves have pi and income")
    iso, year, income, outcome = (np.array(column) for column in zip(*kept))
    return iso, year.astype(int), income.astype(float), outcome.astype(float)


def _plateau_rmse(iso, year, income, outcome, origin):
    train = year <= origin
    fit = estimate_plateau(np.log(income[train]), outcome[train], iso[train], year[train])
    last_pi, last_log = {}, {}
    for code, yr, y, value in zip(iso[train], year[train], income[train], outcome[train]):
        if code not in last_pi or yr >= last_log[code][0]:
            last_pi[code] = float(value)
            last_log[code] = (int(yr), float(np.log(y)))
    test = (year > origin) & np.isin(iso, list(last_pi))
    if not np.any(test):
        return float("nan"), 0
    codes = iso[test]
    pred = anchored_prediction(
        fit, np.log(income[test]),
        np.array([last_pi[code] for code in codes]),
        np.array([last_log[code][1] for code in codes]),
    )[0]
    error = pred - outcome[test]
    return float(np.sqrt(np.mean(error ** 2))), int(error.size)


def _high_income_pi(pi_rows, supply, income_class):
    num = den = 0.0
    for row in pi_rows:
        if row["year"] != 2018 or income_class.get(row["iso3"]) != 4:
            continue
        pop = fnum(supply.get((row["iso3"], 2018), {}), "population") or 0.0
        num += row["pi"] * pop
        den += pop
    if den <= 0:
        raise ValueError("no population for the high-income protein share")
    return num / den


def fit_density(e_ref, shares):
    pi_rows, rho_2018, income_class, strata = observed(e_ref, shares)
    supply = read_supply()
    g1 = gate_g1(pi_rows, supply)
    upper = _share_below(_pi_bound(strata, shares, e_ref, "upper"), supply)
    lower = _share_below(_pi_bound(strata, shares, e_ref, "lower"), supply)
    g1["below_upper"], g1["n_upper"] = upper
    g1["below_lower"], g1["n_lower"] = lower
    _income_bins(g1.pop("rows"))
    print(
        f"G1 bounds: share omega<1 is {upper[0]:.3f} at the upper CI and {lower[0]:.3f} at the lower CI",
        file=sys.stderr,
    )
    panel_rows, history = load_history(DATA / "panel.csv", DATA / "gdd.db")
    iso, year, income, outcome = _join(pi_rows, history)
    curve, choice = select_kappa(year, income, outcome, iso, 0.35, STARTS, ORIGINS)
    hi = _high_income_pi(pi_rows, supply, income_class)
    g3 = bool(np.isfinite(curve.p_delta) and curve.p_delta < 0.05)
    main = fit_fixed_ceiling(income, outcome, iso, min(hi, 0.35)) if g3 else curve
    profile = [(level, sse_at_ceiling(income, outcome, iso, level)) for level in (0.14, 0.16, 0.18, 0.20, 0.24, 0.28, 0.32)]
    plateau = [_plateau_rmse(iso, year, income, outcome, origin) for origin in ORIGINS]
    panel = {}
    for row in panel_rows:
        if row["gdp_pc_ppp_2017"]:
            panel[(row["iso3"], int(row["scenario"]), int(row["year"]))] = (float(row["gdp_pc_ppp_2017"]), row["population"])
    pi_2018 = {row["iso3"]: float(row["pi"]) for row in pi_rows if row["year"] == 2018}
    countries = [
        code for code in study_isos()
        if code in pi_2018 and (code, 1, 2018) in panel and all((code, scenario, 2100) in panel for scenario in range(1, 6))
    ]
    projections = {scenario: [] for scenario in range(1, 6)}
    outside = below_floor = 0
    for scenario in range(1, 6):
        for code in countries:
            anchor_income = panel[(code, 1, 2018)][0]
            years, incomes = [2018], [anchor_income]
            for yr in range(2020, 2101, 5):
                if (code, scenario, yr) in panel:
                    years.append(yr)
                    incomes.append(panel[(code, scenario, yr)][0])
            path = predict_path(years, incomes, pi_2018[code], anchor_income, main, choice.half_life)
            for yr, y, value in zip(years, incomes, path):
                if value < 0 or value > 0.35:
                    outside += 1
                if value < main.level0:
                    below_floor += 1
                projections[scenario].append((
                    code, yr, y, panel[(code, scenario, yr)][1], float(value),
                    float(star(y, main.level0, main.level_inf, main.y_h, main.gamma)),
                ))
    _write(curve, main, choice, g1, g3, hi, profile, plateau, projections, pi_rows, rho_2018, outside, below_floor)
    return {
        "g1": g1, "g3": g3, "curve": curve, "main": main, "choice": choice,
        "high_income_pi": hi, "outside": outside, "below_floor": below_floor,
        "countries": len(countries), "plateau": plateau, "strata": strata,
        "pi_rows": pi_rows, "rho_2018": rho_2018,
    }


def _write(curve, main, choice, g1, g3, hi, profile, plateau, projections, pi_rows, rho_2018, outside, below_floor):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "pi_observed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("iso3", "year", "pi", "share_year", "income_class"))
        writer.writeheader()
        for row in sorted(pi_rows, key=lambda item: (item["iso3"], item["year"])):
            writer.writerow({**row, "pi": f"{row['pi']:.8g}"})
    with (RESULTS / "rho_2018.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "group", "sex", "rho"))
        for iso, rho in sorted(rho_2018.items()):
            for (group, sex), value in sorted(rho.items()):
                writer.writerow((iso, group, "female" if sex else "male", f"{value:.8g}"))
    with (RESULTS / "density_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        rows = (
            ("pi0", main.level0, main.se[0]), ("pi_inf", main.level_inf, main.se[1]),
            ("y_h", main.y_h, main.se[2]), ("gamma", main.gamma, main.se[3]),
            ("delta", curve.delta, curve.se[4]), ("p_delta", curve.p_delta, ""),
            ("half_life", choice.half_life, ""), ("half_life_assumed", int(choice.assumed), ""),
            ("g3_fixed_effects", int(g3), ""), ("high_income_pi_2018", hi, ""),
            ("g1_pass", int(g1["pass"]), ""), ("g1_share_below_1", g1["below"], ""),
            ("g1_share_below_1_upperci", g1.get("below_upper", ""), ""),
            ("g1_share_below_1_lowerci", g1.get("below_lower", ""), ""),
            ("g1_weighted_median_omega", g1["median"], ""), ("n", main.n, ""),
            ("countries", main.countries, ""), ("sse", main.sse, ""),
            ("cre_pi0", curve.level0, curve.se[0]), ("cre_pi_inf", curve.level_inf, curve.se[1]),
            ("projected_outside_0_0.35", outside, ""), ("projected_below_pi0", below_floor, ""),
        )
        writer.writerows(rows)
        for level, sse in profile:
            writer.writerow((f"profile_sse_at_{level:.2f}", sse, ""))
    with (RESULTS / "density_backtest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("origin", "model", "half_life", "rmse", "n"))
        for origin, half, rmse, n in choice.table:
            label = "inf" if half == float("inf") else f"{half:g}"
            model = "frozen" if half == float("inf") else ("static" if half == 0 else "partial")
            writer.writerow((int(origin), model, label, f"{rmse:.6g}", n))
        for origin, (rmse, n) in zip(ORIGINS, plateau):
            writer.writerow((origin, "plateau", "", f"{rmse:.6g}", n))
    for scenario, rows in projections.items():
        with (RESULTS / f"density_projection_ssp{scenario}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("iso3", "year", "gdp_pc_ppp_2017", "population", "pi", "pi_star"))
            for code, yr, y, pop, value, fitted in rows:
                writer.writerow((code, yr, f"{y:.8g}", pop, f"{value:.8g}", f"{fitted:.8g}"))
    (RESULTS / "branch.txt").write_text("intake\n" if g1["pass"] else "supply\n", encoding="utf-8")
    print(
        f"curve {main.kind} pi0={main.level0:.4f} pi_inf={main.level_inf:.4f} "
        f"Yh={main.y_h:.0f} gamma={main.gamma:.3f} delta={curve.delta:.4f} p={curve.p_delta:.3f} "
        f"half={choice.half_life} assumed={choice.assumed} G3={g3} below_floor={below_floor}",
        file=sys.stderr,
    )


SUPPLY_STARTS = [(40.0, 120.0, 8000.0, 0.8, 0.0), (50.0, 150.0, 14000.0, 1.2, 0.0), (55.0, 110.0, 15000.0, 1.5, 0.0)]
SUPPLY_ORIGINS = (1995, 2000, 2005, 2010)
NEW_ORIGINS = (2014, 2016, 2018)


def supply_arrays(year_min=1990, year_max=2022, methods=("old_spliced", "new")):
    """Country-year protein supply and World Bank income for the supply curve."""
    supply = read_supply()
    wages = annual_income()
    iso, year, income, outcome = [], [], [], []
    allowed = set(methods)
    for (code, yr), row in supply.items():
        if row.get("method") not in allowed or not year_min <= yr <= year_max:
            continue
        protein = fnum(row, "protein_supply_g")
        wage = wages.get((code, yr))
        if protein and wage and protein > 0 and wage > 0:
            iso.append(code)
            year.append(yr)
            income.append(wage)
            outcome.append(protein)
    if len(iso) < 50:
        raise ValueError(f"supply curve sample has {len(iso)} rows")
    return np.array(iso), np.array(year), np.array(income, float), np.array(outcome, float)


def projection_inputs():
    """Anchor each country on 2018, or the nearest year in 2017-2020, and keep SSP paths."""
    wages = annual_income()
    raw = {}
    with (RESULTS / "anchors.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw[row["iso3"]] = row
    panel_rows, _history = load_history(DATA / "panel.csv", DATA / "gdd.db")
    panel = {}
    for row in panel_rows:
        if row["gdp_pc_ppp_2017"]:
            panel[(row["iso3"], int(row["scenario"]), int(row["year"]))] = (float(row["gdp_pc_ppp_2017"]), row["population"])
    anchors = {}
    for iso, row in raw.items():
        year = int(row["anchor_year"])
        found = panel.get((iso, 1, year))
        income = found[0] if found else wages.get((iso, year))
        if not income or income <= 0 or not row["protein_supply_g"]:
            continue
        if not all((iso, scenario, 2100) in panel and panel[(iso, scenario, 2100)][1] for scenario in range(1, 6)):
            continue
        anchors[iso] = {
            "year": year,
            "grams": float(row["protein_supply_g"]),
            "income": float(income),
            "population": row["population"],
            "animal": row["animal_supply_g"],
            "vegetal": row["vegetal_supply_g"],
            "loss": row["loss_share"],
            "loss_food": row["loss_share_food"],
        }
    return anchors, panel, sorted(anchors)


def _path_years(iso, scenario, anchor, panel):
    year0 = anchor["year"]
    years = [year0]
    incomes = [anchor["income"]]
    for yr in range(2020, 2101, 5):
        if yr <= year0:
            continue
        found = panel.get((iso, scenario, yr))
        if found:
            years.append(yr)
            incomes.append(found[0])
    return years, incomes


def _population(iso, scenario, year, panel, anchor):
    found = panel.get((iso, scenario if year >= 2020 else 1, year))
    if found and found[1]:
        return found[1]
    if year == anchor["year"] and anchor["population"]:
        return anchor["population"]
    return ""


def retail_2100(curve, half, countries, anchors, panel, mu_half=None) -> dict[int, float]:
    """Million tonnes of retail protein in 2100, by SSP."""
    out = {}
    for scenario in range(1, 6):
        total = 0.0
        for iso in countries:
            anchor = anchors[iso]
            years, incomes = _path_years(iso, scenario, anchor, panel)
            path = predict_path(years, incomes, anchor["grams"], anchor["income"], curve, half, mu_half)
            if years[-1] != 2100:
                continue
            people = float(panel[(iso, scenario, 2100)][1])
            total += float(path[-1]) * people * 365.0 / 1e12
        out[scenario] = total
    return out


def _write_projection(curve, half, countries, anchors, panel, stem="supply_projection"):
    for scenario in range(1, 6):
        with (RESULTS / f"{stem}_ssp{scenario}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("iso3", "year", "gdp_pc_ppp_2017", "population", "s_g", "s_star"))
            for iso in countries:
                anchor = anchors[iso]
                years, incomes = _path_years(iso, scenario, anchor, panel)
                path = predict_path(years, incomes, anchor["grams"], anchor["income"], curve, half)
                for year, income, value in zip(years, incomes, path):
                    people = _population(iso, scenario, year, panel, anchor)
                    fitted = float(star(income, curve.level0, curve.level_inf, curve.y_h, curve.gamma))
                    writer.writerow((iso, year, f"{income:.8g}", people, f"{float(value):.6g}", f"{fitted:.6g}"))


def _backtest_rows(choice):
    rows = []
    for origin, half, rmse, n in choice.table:
        label = "inf" if half == float("inf") else f"{half:g}"
        rows.append((int(origin), label, f"{rmse:.6g}", n))
    return rows


def _high_income_supply(income_class) -> float:
    supply = read_supply()
    num = den = 0.0
    for iso, code in income_class.items():
        if code != 4:
            continue
        row = supply.get((iso, 2018), {})
        protein = fnum(row, "protein_supply_g")
        people = fnum(row, "population")
        if protein and people:
            num += protein * people
            den += people
    if den <= 0:
        raise ValueError("no 2018 population for the high-income protein supply")
    return num / den


def _fit_record(curve, choice, extra=()):
    raw_half, _raw_rmse = grid_best(choice.table)
    rows = [
        ("s0", curve.level0, curve.se[0]), ("s_inf", curve.level_inf, curve.se[1]),
        ("y_h", curve.y_h, curve.se[2]), ("gamma", curve.gamma, curve.se[3]),
        ("delta", curve.delta, curve.se[4]), ("p_delta", curve.p_delta, ""),
        ("half_life", choice.half_life, ""), ("half_life_assumed", int(choice.assumed), ""),
        ("grid_half_life", "inf" if raw_half == float("inf") else f"{raw_half:g}", ""),
        ("best_rmse", choice.rmse, ""), ("n", curve.n, ""), ("countries", curve.countries, ""),
        ("sse", curve.sse, ""),
    ]
    return rows + list(extra)


def fit_branch_s():
    """Anchored saturating model of Food Balance g/cap/day. Used when Gate G1 fails.

    The curve is fit on the spliced 1990-2022 sample. Gate G3 is the Mundlak
    test on that fit. The S-infinity profile and the new-methodology refit are
    sensitivities.
    """
    from build_supply import coverage

    iso, year, income, outcome = supply_arrays()
    curve, choice = select_kappa(year, income, outcome, iso, None, SUPPLY_STARTS, SUPPLY_ORIGINS)
    raw_half, _raw = grid_best(choice.table)
    peak = int(np.argmax(outcome))
    print(
        f"branch S half={choice.half_life:g} assumed={choice.assumed} grid={raw_half} "
        f"S0={curve.level0:.1f} Sinf={curve.level_inf:.1f} delta={curve.delta:.2f} p={curve.p_delta:.3f} "
        f"max={outcome[peak]:.1f} ({iso[peak]} {int(year[peak])})",
        file=sys.stderr,
    )
    with sqlite3.connect(DATA / "gdd.db") as con:
        income_class = {code: int(group) for code, group in con.execute("SELECT iso3, income_class FROM countries")}
    hi = _high_income_supply(income_class)
    g3 = bool(np.isfinite(curve.p_delta) and curve.p_delta < 0.05)
    main = fit_fixed_ceiling(income, outcome, iso, hi) if g3 else curve
    anchors, panel, countries = projection_inputs()
    only_2018 = [code for code in countries if anchors[code]["year"] == 2018]
    _write_projection(main, choice.half_life, countries, anchors, panel)
    fixed = fit_fixed_ceiling(income, outcome, iso, hi) if not g3 else main
    new_iso, new_year, new_income, new_outcome = supply_arrays(2010, 2022, ("new",))
    new_curve, new_choice = select_kappa(new_year, new_income, new_outcome, new_iso, None, SUPPLY_STARTS, NEW_ORIGINS)
    new_g3 = bool(np.isfinite(new_curve.p_delta) and new_curve.p_delta < 0.05)
    new_main = fit_fixed_ceiling(new_income, new_outcome, new_iso, hi) if new_g3 else new_curve

    def pack(variant, fitted, half, sample, mu_half=None):
        tonnes = retail_2100(fitted, half, sample, anchors, panel, mu_half)
        return [(variant, scenario, f"{tonnes[scenario]:.6g}", len(sample), half if half != float("inf") else "inf") for scenario in range(1, 6)]

    sensitivity = []
    sensitivity += pack("headline", main, choice.half_life, countries)
    sensitivity += pack("immediate", main, 0, countries)
    sensitivity += pack("freeze", main, float("inf"), countries)
    sensitivity += pack("half_10", main, 10, countries)
    sensitivity += pack("half_50", main, 50, countries)
    sensitivity += pack("mu_25", main, choice.half_life, countries, 25)
    sensitivity += pack("mu_50", main, choice.half_life, countries, 50)
    sensitivity += pack("fixed_effects", fixed, choice.half_life, countries)
    sensitivity += pack("anchor_2018_only", main, choice.half_life, only_2018)
    sensitivity += pack("new_only", new_main, new_choice.half_life, countries)
    profile = []
    for level in range(110, 201, 10):
        fitted = fit_fixed_level(income, outcome, iso, float(level), compute_se=False)
        tonnes = retail_2100(fitted, choice.half_life, countries, anchors, panel)
        profile.append((level, fitted.sse, tonnes[1], tonnes[3]))
        if level in (110, 200):
            sensitivity += pack(f"sinf_{level}", fitted, choice.half_life, countries)
    covered = coverage(countries)
    with (RESULTS / "coverage.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(covered[0]))
        writer.writeheader()
        writer.writerows(covered)
    with (RESULTS / "supply_backtest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("origin", "half_life", "rmse", "n"))
        writer.writerows(_backtest_rows(choice))
    with (RESULTS / "supply_backtest_new.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("origin", "half_life", "rmse", "n"))
        writer.writerows(_backtest_rows(new_choice))
    with (RESULTS / "supply_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        writer.writerows(_fit_record(main, choice, (
            ("cre_s0", curve.level0, curve.se[0]),
            ("cre_s_inf", curve.level_inf, curve.se[1]),
            ("cre_y_h", curve.y_h, curve.se[2]),
            ("cre_gamma", curve.gamma, curve.se[3]),
            ("cre_delta", curve.delta, curve.se[4]),
            ("cre_p_delta", curve.p_delta, ""),
            ("g3_fixed_effects", int(g3), ""),
            ("high_income_s_2018", hi, ""),
            ("max_observed", float(outcome[peak]), ""),
            ("max_observed_iso", iso[peak], ""),
            ("max_observed_year", int(year[peak]), ""),
            ("new_only_half_life", new_choice.half_life, ""),
            ("new_only_s_inf", new_curve.level_inf, new_curve.se[1]),
            ("new_only_rmse", new_choice.rmse, ""),
        )))
    with (RESULTS / "supply_profile.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("s_inf", "sse", "ssp1_retail_mt", "ssp3_retail_mt"))
        for level, sse, ssp1, ssp3 in profile:
            writer.writerow((level, f"{sse:.8g}", f"{ssp1:.6g}", f"{ssp3:.6g}"))
    with (RESULTS / "supply_sensitivity.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("variant", "scenario", "retail_mt", "countries", "half_life"))
        writer.writerows(sensitivity)
    print(f"branch S countries={len(countries)} of which {len(countries) - len(only_2018)} use a neighbour anchor", file=sys.stderr)
    return {
        "curve": curve, "main": main, "choice": choice, "g3": g3,
        "high_income_s": hi, "countries": countries, "anchors": anchors, "panel": panel,
        "max_observed": float(outcome[peak]), "max_iso": iso[peak], "max_year": int(year[peak]),
        "grid_half": raw_half, "new_choice": new_choice, "new_curve": new_curve, "new_main": new_main, "new_g3": new_g3,
        "profile": profile, "sample": (iso, year, income, outcome),
    }


def fit_composition():
    """Food Balance protein energy share, 4 * grams / DES, on the spliced years."""
    supply = read_supply()
    wages = annual_income()
    iso, year, income, outcome = [], [], [], []
    for (code, yr), row in supply.items():
        protein = fnum(row, "protein_supply_g")
        des = fnum(row, "des_kcal")
        wage = wages.get((code, yr))
        if not protein or not des or not wage or des <= 0 or not 1990 <= yr <= 2022:
            continue
        iso.append(code)
        year.append(yr)
        income.append(wage)
        outcome.append(4.0 * protein / des)
    code = np.array(iso)
    y = np.array(year)
    wages_a = np.array(income, float)
    share = np.array(outcome, float)
    fitted = fit_saturating(wages_a, share, code, 0.35, STARTS)
    gdd = {}
    fit_path = RESULTS / "density_fit.csv"
    if fit_path.is_file():
        with fit_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["quantity"] in ("pi0", "pi_inf", "cre_pi0", "cre_pi_inf"):
                    gdd[row["quantity"]] = row["estimate"]
    with (RESULTS / "composition_observed.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "year", "income", "log_income", "protein_energy_share"))
        for code_i, yr, inc, value in zip(code, y, wages_a, share):
            writer.writerow((code_i, int(yr), f"{inc:.8g}", f"{np.log(inc):.6g}", f"{value:.6g}"))
    with (RESULTS / "composition_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        writer.writerows((
            ("floor", fitted.level0, fitted.se[0]), ("ceiling", fitted.level_inf, fitted.se[1]),
            ("y_h", fitted.y_h, fitted.se[2]), ("gamma", fitted.gamma, fitted.se[3]),
            ("delta", fitted.delta, fitted.se[4]), ("p_delta", fitted.p_delta, ""),
            ("n", fitted.n, ""), ("countries", fitted.countries, ""), ("sse", fitted.sse, ""),
            ("gdd_pi0", gdd.get("pi0", gdd.get("cre_pi0", "")), ""),
            ("gdd_pi_inf", gdd.get("pi_inf", gdd.get("cre_pi_inf", "")), ""),
        ))
    print(
        f"composition floor={fitted.level0:.3f} ceiling={fitted.level_inf:.3f} "
        f"GDD pi {gdd.get('pi0', '')} to {gdd.get('pi_inf', '')}",
        file=sys.stderr,
    )
    return {"fit": fitted, "gdd": gdd}


if __name__ == "__main__":
    from energy import country_energy
    summary = country_energy()
    fit_density(summary["e_ref"], summary["shares"])
    if not (RESULTS / "branch.txt").read_text(encoding="utf-8").startswith("intake"):
        fit_branch_s()
        fit_composition()

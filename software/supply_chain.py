"""Waste multiplier omega and pre-retail loss share.

omega is retail protein supply per unit of reported intake. It is not food waste:
the gap also contains inedible parts and misreporting. The loss share is a
fractional logit in log income. Neither equation imposes the sign of the slope.
"""

from __future__ import annotations

import csv
import sys

import numpy as np

from density_model import _smooth
from fit_demand import load_history
from model_data import DATA, RESULTS, annual_income, fnum, read_supply
from model_fit import expit, fit_fractional_logit, fit_omega, project_loss, project_omega

WAVES = (2010, 2015, 2018)


def _pi_table():
    out = {}
    with (RESULTS / "pi_observed.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(row["iso3"], int(row["year"]))] = float(row["pi"])
    return out


def _sample():
    supply = read_supply()
    pi = _pi_table()
    history = {(row["iso3"], int(row["year"])): float(row["gdp_pc_ppp_2017"]) for row in load_history(DATA / "panel.csv", DATA / "gdd.db")[1]}
    rows = []
    for iso, year in pi:
        if year not in WAVES:
            continue
        ader = fnum(supply.get((iso, year), {}), "ader_kcal")
        protein = _smooth(supply, iso, year, "protein_supply_g")
        income = history.get((iso, year))
        if not ader or not protein or not income or ader <= 0:
            continue
        intake = ader * pi[(iso, year)] / 4.0
        if intake <= 0:
            continue
        rows.append((iso, year, income, protein / intake))
    return rows, supply


def _loss_sample(column="loss_share"):
    supply = read_supply()
    wages = annual_income()
    rows = []
    for (iso, year), row in supply.items():
        share = fnum(row, column)
        income = wages.get((iso, year))
        if share is None or income is None or not 2010 <= year <= 2022 or share < 0 or share >= 1:
            continue
        rows.append((iso, year, income, share))
    return rows


def _animal_sample():
    """Animal share of retail protein. Historic years are already spliced series by series."""
    supply = read_supply()
    wages = annual_income()
    rows = []
    for (iso, year), row in supply.items():
        protein = fnum(row, "protein_supply_g")
        animal = fnum(row, "animal_supply_g")
        income = wages.get((iso, year))
        if not protein or animal is None or not income or not 1990 <= year <= 2022 or protein <= 0:
            continue
        share = animal / protein
        if 0 < share < 1:
            rows.append((iso, year, income, share))
    return rows


def _project(panel, anchors, omega_2018, eps, zeta, beta, beta_a):
    """Loss and animal share move with log income from each country's anchor year."""
    out = {scenario: [] for scenario in range(1, 6)}
    bad_omega = bad_ell = bad_animal = 0
    for scenario in range(1, 6):
        for iso, anchor in anchors.items():
            if not anchor["loss"]:
                continue
            ell0 = float(anchor["loss"])
            if not 0 <= ell0 < 1:
                continue
            animal = float(anchor["animal"]) if anchor["animal"] else None
            a0 = animal / anchor["grams"] if animal and anchor["grams"] > 0 else None
            if a0 is not None and not 0 < a0 < 1:
                a0 = None
            y0 = anchor["income"]
            years = [anchor["year"]]
            for year in range(2020, 2101, 5):
                if year > anchor["year"]:
                    years.append(year)
            for year in years:
                if year == anchor["year"]:
                    income, population = y0, anchor["population"]
                else:
                    found = panel.get((iso, scenario, year))
                    if not found:
                        continue
                    income, population = found
                if iso in omega_2018 and (iso, 1, 2018) in panel:
                    omega = float(project_omega(omega_2018[iso], income, panel[(iso, 1, 2018)][0], eps, zeta))
                    if not 0.8 <= omega <= 2.5:
                        bad_omega += 1
                else:
                    omega = ""
                ell = float(project_loss(ell0, income, y0, beta))
                if ell < 0 or ell >= 0.5:
                    bad_ell += 1
                lam = 1.0 / (1.0 - ell) if ell < 1 else ""
                if a0 is None:
                    animal_share = ""
                else:
                    animal_share = float(project_loss(a0, income, y0, beta_a))
                    if not 0 < animal_share < 1:
                        bad_animal += 1
                out[scenario].append((iso, year, income, population, omega, ell, lam, animal_share))
    return out, bad_omega, bad_ell, bad_animal


def fit_chain() -> dict:
    rows, supply = _sample()
    if len(rows) < 30:
        raise ValueError(f"omega sample has {len(rows)} rows")
    iso, _year, income, omega = (np.array(column) for column in zip(*rows))
    eps, zeta, se, sse, n, countries = fit_omega(income.astype(float), omega.astype(float), iso)
    loss_rows = _loss_sample()
    code, year, wage, share = (np.array(column) for column in zip(*loss_rows))
    theta, se_l, nll, n_l, g_l = fit_fractional_logit(np.log(wage.astype(float)), share.astype(float), code)
    alt = _loss_sample("loss_share_food")
    if len(alt) > 30:
        code_a, _y, wage_a, share_a = (np.array(column) for column in zip(*alt))
        theta_a, se_a, *_rest = fit_fractional_logit(np.log(wage_a.astype(float)), share_a.astype(float), code_a)
    else:
        theta_a, se_a = np.full(3, np.nan), np.full(3, np.nan)
    animal_rows = _animal_sample()
    if len(animal_rows) < 30:
        raise ValueError(f"animal-share sample has {len(animal_rows)} rows")
    code_s, _ys, wage_s, share_s = (np.array(column) for column in zip(*animal_rows))
    theta_s, se_s, nll_s, n_s, g_s = fit_fractional_logit(np.log(wage_s.astype(float)), share_s.astype(float), code_s)

    from density_model import projection_inputs
    anchors, panel, _countries = projection_inputs()
    omega_2018 = {code: value for code, yr, _inc, value in rows if yr == 2018}
    projected, bad_omega, bad_ell, bad_animal = _project(
        panel, anchors, omega_2018, eps, zeta, float(theta[1]), float(theta_s[1]),
    )
    _write(
        eps, zeta, se, sse, n, countries, theta, se_l, nll, n_l, g_l, theta_a, se_a,
        theta_s, se_s, nll_s, n_s, g_s, projected, bad_omega, bad_ell, bad_animal,
    )
    return {
        "eps": eps, "zeta": zeta, "se": se, "beta": float(theta[1]), "se_beta": float(se_l[1]),
        "delta": float(theta[2]), "alpha": float(theta[0]), "bad_omega": bad_omega, "bad_ell": bad_ell,
        "n_omega": n, "n_loss": n_l, "loss_countries": g_l, "beta_food": float(theta_a[1]),
        "beta_animal": float(theta_s[1]), "se_animal": float(se_s[1]), "n_animal": n_s,
        "animal_countries": g_s, "bad_animal": bad_animal,
    }


def _write(eps, zeta, se, sse, n, countries, theta, se_l, nll, n_l, g_l, theta_a, se_a, theta_s, se_s, nll_s, n_s, g_s, projected, bad_omega, bad_ell, bad_animal):
    with (RESULTS / "omega_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        writer.writerows((
            ("eps", eps, se[0]), ("zeta", zeta, se[1]), ("sse", sse, ""),
            ("n", n, ""), ("countries", countries, ""),
        ))
    with (RESULTS / "loss_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        writer.writerows((
            ("alpha", theta[0], se_l[0]), ("beta", theta[1], se_l[1]),
            ("delta", theta[2], se_l[2]), ("nll", nll, ""), ("n", n_l, ""),
            ("countries", g_l, ""), ("beta_food_plus_loss", theta_a[1], se_a[1]),
            ("projected_omega_outside", bad_omega, ""), ("projected_ell_outside", bad_ell, ""),
            ("animal_beta", theta_s[1], se_s[1]), ("animal_n", n_s, ""), ("animal_countries", g_s, ""),
            ("projected_animal_outside", bad_animal, ""),
        ))
    with (RESULTS / "animal_fit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "estimate", "std_error"))
        writer.writerows((
            ("alpha", theta_s[0], se_s[0]), ("beta", theta_s[1], se_s[1]),
            ("delta", theta_s[2], se_s[2]), ("nll", nll_s, ""), ("n", n_s, ""), ("countries", g_s, ""),
        ))
    for scenario, rows in projected.items():
        with (RESULTS / f"multipliers_ssp{scenario}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("iso3", "year", "gdp_pc_ppp_2017", "population", "omega", "loss_share", "lambda", "animal_share"))
            for iso, year, income, population, omega, ell, lam, animal_share in rows:
                omega_text = "" if omega == "" else f"{omega:.6g}"
                share_text = "" if animal_share == "" else f"{animal_share:.6g}"
                writer.writerow((iso, year, f"{income:.8g}", population, omega_text, f"{ell:.6g}", f"{lam:.6g}" if lam != "" else "", share_text))
    print(
        f"omega eps={eps:.3f} (se {se[0]:.3f}) zeta={zeta:.0f} n={n}; "
        f"loss beta={theta[1]:.3f} (se {se_l[1]:.3f}) food-denominator beta={theta_a[1]:.3f}; "
        f"animal beta={theta_s[1]:.3f} (se {se_s[1]:.3f}) n={n_s}; "
        f"outside omega={bad_omega} ell={bad_ell} animal={bad_animal}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    fit_chain()

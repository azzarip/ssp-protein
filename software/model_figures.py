"""Figures for the supply projection. Reads the result files and writes pdfs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model_data import NEW, RESULTS
from model_fit import star

OUT = NEW / "si" / "figures"
COLOURS = {1: "#0072B2", 2: "#009E73", 3: "#D55E00", 4: "#CC79A7", 5: "#56B4E9"}


def _rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def fan() -> None:
    totals = _rows(RESULTS / "world_totals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharex=True)
    paths = NEW / "si" / "data" / "model_bootstrap_paths.csv"
    bands = {}
    if paths.is_file():
        bucket: dict[tuple, list] = {}
        for row in _rows(paths):
            bucket.setdefault((int(row["scenario"]), int(row["year"])), []).append(
                (float(row["retail_mt"]), float(row["primary_mt"]))
            )
        for key, values in bucket.items():
            array = np.array(values)
            bands[key] = np.quantile(array, [0.05, 0.95], axis=0)
    for scenario in range(1, 6):
        rows = [row for row in totals if int(row["scenario"]) == scenario and int(row["year"]) >= 2020]
        rows.sort(key=lambda row: int(row["year"]))
        years = [int(row["year"]) for row in rows]
        for axis, key in ((axes[0], "supply_mt"), (axes[1], "primary_mt")):
            axis.plot(years, [float(row[key]) for row in rows], color=COLOURS[scenario], label=f"SSP{scenario}")
        if bands and scenario in (1, 3):
            retail = np.array([bands[(scenario, year)][:, 0] for year in years])
            primary = np.array([bands[(scenario, year)][:, 1] for year in years])
            axes[0].fill_between(years, retail[:, 0], retail[:, 1], color=COLOURS[scenario], alpha=0.15, linewidth=0)
            axes[1].fill_between(years, primary[:, 0], primary[:, 1], color=COLOURS[scenario], alpha=0.15, linewidth=0)
    axes[0].set_ylabel("Retail protein, Mt")
    axes[1].set_ylabel("Pre-loss protein, Mt")
    axes[1].legend(frameon=False, fontsize=8, title=None)
    _save(fig, "fan_supply.pdf")


def supply_curve() -> None:
    fit = {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "supply_fit.csv")}
    level0, level_inf = float(fit["s0"]), float(fit["s_inf"])
    y_h, gamma = float(fit["y_h"]), float(fit["gamma"])
    from model_data import annual_income
    income, grams = [], []
    wages = annual_income()
    for row in _rows(RESULTS / "supply_panel.csv"):
        wage = wages.get((row["iso3"], int(row["year"])))
        if row["protein_supply_g"] and wage and 1990 <= int(row["year"]) <= 2022:
            income.append(wage)
            grams.append(float(row["protein_supply_g"]))
    income_a = np.array(income)
    grid = np.exp(np.linspace(np.log(income_a.min()), np.log(np.quantile(income_a, 0.99)), 200))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(np.log(income_a), grams, s=4, alpha=0.15, color="#0072B2", linewidths=0, label="Country-years")
    ax.plot(np.log(grid), star(grid, level0, level_inf, y_h, gamma), color="#D55E00", linewidth=1.6, label="Fitted curve")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("log GDP per capita, 2017 PPP dollars")
    ax.set_ylabel("Retail protein, g/capita/day")
    _save(fig, "supply_curve.pdf")


def omega_income() -> None:
    rows = _rows(RESULTS / "g1_income.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(
        [float(row["log_income"]) for row in rows],
        [float(row["omega"]) for row in rows],
        s=16, color="#4C78A8",
    )
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_xlabel("log GDP per capita, 2018")
    ax.set_ylabel("Protein supply / ADER-scaled intake")
    _save(fig, "omega_income.pdf")


def shapley() -> None:
    rows = {row["kind"]: row for row in _rows(RESULTS / "shapley.csv")}
    row = rows["supply"]
    labels = ["Population", "Country shares", "Grams per person", "Loss share"]
    keys = ("population", "shares", "grams", "lambda")
    values = np.array([float(row[key]) for key in keys])
    draw_keys = (
        "shap_supply_pop", "shap_supply_shares", "shap_supply_supply", "shap_supply_lambda",
    )
    draws = _rows(NEW / "si" / "data" / "model_bootstrap_draws.csv")
    samples = np.array([[float(draw[key]) for key in draw_keys] for draw in draws])
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=0)
    yerr = np.vstack((values - lo, hi - values))
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    colours = ["#0072B2" if value >= 0 else "#D55E00" for value in values]
    ax.barh(labels, values, color=colours, xerr=yerr, capsize=3, ecolor="0.2", error_kw={"linewidth": 0.8})
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("SSP3 minus SSP1, Mt retail protein")
    _save(fig, "shapley.pdf")


def backtest() -> None:
    buckets: dict[str, list[float]] = {}
    for row in _rows(RESULTS / "supply_backtest.csv"):
        buckets.setdefault(row["half_life"], []).append(float(row["rmse"]))
    order = [key for key in ("0", "5", "10", "25", "50", "100", "inf") if key in buckets]
    means = [float(np.mean(buckets[key])) for key in order]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(range(len(order)), means, marker="o", color="#0072B2")
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel("Half-life, years")
    ax.set_ylabel("Mean out-of-sample RMSE, g/day")
    _save(fig, "supply_backtest.pdf")


def profile() -> None:
    rows = _rows(RESULTS / "supply_profile.csv")
    level = [float(row["s_inf"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(level, [float(row["ssp1_retail_mt"]) for row in rows], marker="o", label="SSP1", color=COLOURS[1])
    ax.plot(level, [float(row["ssp3_retail_mt"]) for row in rows], marker="o", label="SSP3", color=COLOURS[3])
    fit = {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "supply_fit.csv")}
    if fit.get("s_inf"):
        ax.axvline(float(fit["s_inf"]), color="black", linewidth=0.8, label="Fitted ceiling")
    ax.set_xlabel("Fixed ceiling, g/capita/day")
    ax.set_ylabel("2100 retail protein, Mt")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "supply_profile.pdf")


def composition() -> None:
    from model_data import annual_income
    wages = annual_income()
    fao = _rows(RESULTS / "composition_observed.csv")
    gdd = []
    for row in _rows(RESULTS / "pi_observed.csv"):
        wage = wages.get((row["iso3"], int(row["year"])))
        if wage:
            gdd.append((np.log(wage), float(row["pi"])))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fao_x = np.array([float(row["log_income"]) for row in fao])
    ax.scatter(fao_x, [float(row["protein_energy_share"]) for row in fao], s=4, alpha=0.15, label="Food Balance", color="#0072B2")
    fit = {row["quantity"]: float(row["estimate"]) for row in _rows(RESULTS / "composition_fit.csv") if row["estimate"]}
    grid = np.exp(np.linspace(fao_x.min(), fao_x.max(), 200))
    ax.plot(np.log(grid), star(grid, fit["floor"], fit["ceiling"], fit["y_h"], fit["gamma"]), color="#0072B2", lw=1.4, label="Food Balance curve")
    if gdd:
        log_y, share = zip(*gdd)
        ax.scatter(log_y, share, s=10, alpha=0.35, label="Survey", color="#D55E00")
    gdd_fit = {row["quantity"]: float(row["estimate"]) for row in _rows(RESULTS / "density_fit.csv") if row["estimate"]}
    ax.plot(
        np.log(grid),
        star(grid, gdd_fit["pi0"], gdd_fit["pi_inf"], gdd_fit["y_h"], gdd_fit["gamma"]),
        color="#D55E00", lw=1.4, label="Survey curve",
    )
    ax.set_xlabel("log GDP per capita, 2017 PPP dollars")
    ax.set_ylabel("Protein share of energy")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "composition_income.pdf")


def animal() -> None:
    from model_data import annual_income
    wages = annual_income()
    log_y, share = [], []
    for row in _rows(RESULTS / "supply_panel.csv"):
        if not row["animal_supply_g"] or not row["protein_supply_g"]:
            continue
        wage = wages.get((row["iso3"], int(row["year"])))
        protein = float(row["protein_supply_g"])
        if wage and protein > 0 and 1990 <= int(row["year"]) <= 2022:
            ratio = float(row["animal_supply_g"]) / protein
            if 0 < ratio < 1:
                log_y.append(np.log(wage))
                share.append(ratio)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    coef = {row["quantity"]: float(row["estimate"]) for row in _rows(RESULTS / "animal_fit.csv") if row["estimate"]}
    log_y_a = np.array(log_y)
    ax.scatter(log_y_a, share, s=4, alpha=0.15, color="#0072B2", label="Country-years")
    grid = np.linspace(log_y_a.min(), log_y_a.max(), 200)
    ax.plot(grid, 1 / (1 + np.exp(-(coef["alpha"] + coef["beta"] * grid))), color="#D55E00", lw=1.4, label="Fitted logit")
    ax.set_xlabel("log GDP per capita, 2017 PPP dollars")
    ax.set_ylabel("Animal share of retail protein")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "animal_share.pdf")


def waste_hist() -> None:
    rows = [float(row["w"]) for row in _rows(RESULTS / "waste_country.csv") if row["source"] == "unep_2024"]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.hist(rows, bins=20, color="#0072B2")
    ax.set_xlabel("Retail waste share of food mass, 2022")
    ax.set_ylabel("Countries")
    _save(fig, "waste_share.pdf")


def main() -> None:
    fan()
    supply_curve()
    omega_income()
    shapley()
    backtest()
    profile()
    composition()
    animal()
    waste_hist()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()

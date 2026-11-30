"""Wide figures for the model slides. Reads saved results and writes pdfs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model_data import NEW, RESULTS, annual_income
from model_fit import expit, star

OUT = NEW / "slides" / "figures"
SSP1 = "#0072B2"
SSP3 = "#D55E00"
INK = "#233038"
CLOUD = "#7A93A7"

plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _kv(path: Path) -> dict[str, str]:
    return {row["quantity"]: row["estimate"] for row in _rows(path)}


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    preview = OUT / "_preview"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / name.replace(".pdf", ".png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def omega() -> None:
    rows = _rows(RESULTS / "g1_income.csv")
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.scatter(
        [float(row["log_income"]) for row in rows],
        [float(row["omega"]) for row in rows],
        s=36, color=SSP1, alpha=0.75, linewidths=0, zorder=3,
    )
    ax.axhline(1, color=INK, linewidth=1)
    ax.set_xlabel("Log income, 2018")
    ax.set_ylabel("Available protein / scaled intake")
    _save(fig, "omega_income.pdf")


def supply_curve() -> None:
    fit = _kv(RESULTS / "supply_fit.csv")
    wages = annual_income()
    income, grams = [], []
    for row in _rows(RESULTS / "supply_panel.csv"):
        wage = wages.get((row["iso3"], int(row["year"])))
        if row["protein_supply_g"] and wage and 1990 <= int(row["year"]) <= 2022:
            income.append(wage)
            grams.append(float(row["protein_supply_g"]))
    income_a = np.array(income, float)
    grid = np.exp(np.linspace(np.log(income_a.min()), np.log(np.quantile(income_a, 0.995)), 300))
    fitted = star(grid, float(fit["s0"]), float(fit["s_inf"]), float(fit["y_h"]), float(fit["gamma"]))
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.scatter(np.log(income_a), grams, s=8, color=CLOUD, alpha=0.35, linewidths=0)
    ax.plot(np.log(grid), fitted, color=SSP3, linewidth=2.4)
    ax.set_xlabel("Log income")
    ax.set_ylabel("Available protein, g/person/day")
    ax.set_ylim(0, 180)
    _save(fig, "supply_curve.pdf")


def fan() -> None:
    totals = [row for row in _rows(RESULTS / "world_totals.csv") if int(row["year"]) >= 2020]
    bands: dict[tuple[int, int], np.ndarray] = {}
    bucket: dict[tuple[int, int], list] = {}
    for row in _rows(NEW / "si" / "data" / "model_bootstrap_paths.csv"):
        bucket.setdefault((int(row["scenario"]), int(row["year"])), []).append(
            (float(row["retail_mt"]), float(row["primary_mt"]))
        )
    for key, values in bucket.items():
        bands[key] = np.quantile(np.array(values), [0.05, 0.95], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharex=True)
    for scenario in range(1, 6):
        rows = sorted((row for row in totals if int(row["scenario"]) == scenario), key=lambda row: int(row["year"]))
        years = [int(row["year"]) for row in rows]
        colour = SSP1 if scenario == 1 else SSP3 if scenario == 3 else "#C5CDD2"
        width = 2.3 if scenario in (1, 3) else 1.15
        label = f"SSP{scenario}" if scenario in (1, 3) else None
        axes[0].plot(years, [float(row["supply_mt"]) for row in rows], color=colour, lw=width, label=label, zorder=3 if scenario in (1, 3) else 1)
        axes[1].plot(years, [float(row["primary_mt"]) for row in rows], color=colour, lw=width, zorder=3 if scenario in (1, 3) else 1)
        if scenario in (1, 3) and bands:
            retail = np.array([bands[(scenario, year)][:, 0] for year in years])
            primary = np.array([bands[(scenario, year)][:, 1] for year in years])
            axes[0].fill_between(years, retail[:, 0], retail[:, 1], color=colour, alpha=0.18)
            axes[1].fill_between(years, primary[:, 0], primary[:, 1], color=colour, alpha=0.18)
    axes[0].set_ylabel("Available protein, Mt")
    axes[1].set_ylabel("Primary protein, Mt")
    axes[0].legend(frameon=False, loc="upper left")
    _save(fig, "fan.pdf")


def shapley() -> None:
    point = {row["kind"]: row for row in _rows(RESULTS / "shapley.csv")}["supply"]
    labels = ["Population", "Country\nshares", "Grams\nper person", "Losses"]
    keys = ("shap_supply_pop", "shap_supply_shares", "shap_supply_supply", "shap_supply_lambda")
    values = np.array([float(point[name]) for name in ("population", "shares", "grams", "lambda")])
    draws = _rows(NEW / "si" / "data" / "model_bootstrap_draws.csv")
    samples = np.array([[float(row[key]) for key in keys] for row in draws])
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=0)
    lower = np.maximum(values - lo, 0)
    upper = np.maximum(hi - values, 0)
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    colours = [SSP1 if value >= 0 else SSP3 for value in values]
    ax.bar(labels, values, color=colours, width=0.72, zorder=2)
    ax.errorbar(labels, values, yerr=np.vstack([lower, upper]), fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("SSP3 minus SSP1, Mt")
    _save(fig, "shapley.pdf")


def composition() -> None:
    fao_fit = _kv(RESULTS / "composition_fit.csv")
    gdd_fit = _kv(RESULTS / "density_fit.csv")
    fao = _rows(RESULTS / "composition_observed.csv")
    wages = annual_income()
    gdd_x, gdd_y = [], []
    for row in _rows(RESULTS / "pi_observed.csv"):
        wage = wages.get((row["iso3"], int(row["year"])))
        if wage:
            gdd_x.append(np.log(wage))
            gdd_y.append(float(row["pi"]))
    fao_x = np.array([float(row["log_income"]) for row in fao])
    grid = np.exp(np.linspace(float(fao_x.min()), float(np.quantile(fao_x, 0.995)), 200))
    fao_curve = star(grid, float(fao_fit["floor"]), float(fao_fit["ceiling"]), float(fao_fit["y_h"]), float(fao_fit["gamma"]))
    gdd_curve = star(grid, float(gdd_fit["pi0"]), float(gdd_fit["pi_inf"]), float(gdd_fit["y_h"]), float(gdd_fit["gamma"]))
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.scatter(fao_x, [float(row["protein_energy_share"]) for row in fao], s=8, color=SSP1, alpha=0.25, linewidths=0, label="Food Balance")
    ax.scatter(gdd_x, gdd_y, s=14, color=SSP3, alpha=0.35, linewidths=0, label="Dietary surveys")
    ax.plot(np.log(grid), fao_curve, color=SSP1, lw=2.4)
    ax.plot(np.log(grid), gdd_curve, color=SSP3, lw=2.4)
    ax.set_xlabel("Log income")
    ax.set_ylabel("Protein share of energy")
    ax.set_ylim(0.05, 0.25)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "composition.pdf")


def animal() -> None:
    fit = _kv(RESULTS / "animal_fit.csv")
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
    log_y_a = np.array(log_y)
    alpha, beta, delta = float(fit["alpha"]), float(fit["beta"]), float(fit["delta"])
    centre = float(log_y_a.mean())
    grid = np.linspace(float(np.quantile(log_y_a, 0.01)), float(np.quantile(log_y_a, 0.99)), 200)
    # Country sitting at a constant income: the between slope is beta + delta.
    curve = expit(alpha - delta * centre + (beta + delta) * grid)
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.scatter(log_y_a, share, s=8, color=CLOUD, alpha=0.3, linewidths=0)
    ax.plot(grid, curve, color=SSP3, lw=2.4)
    ax.set_xlabel("Log income")
    ax.set_ylabel("Animal share of available protein")
    ax.set_ylim(0, 1)
    _save(fig, "animal.pdf")


def backtest() -> None:
    buckets: dict[str, list[float]] = {}
    for row in _rows(RESULTS / "supply_backtest.csv"):
        buckets.setdefault(row["half_life"], []).append(float(row["rmse"]))
    order = [key for key in ("0", "5", "10", "25", "50", "100", "inf") if key in buckets]
    means = [float(np.mean(buckets[key])) for key in order]
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.plot(range(len(order)), means, marker="o", ms=9, color=SSP1, lw=2.2)
    used = order.index("25")
    ax.scatter([used], [means[used]], s=90, color=SSP3, zorder=3, label="Headline")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(range(len(order)), ["0", "5", "10", "25", "50", "100", "freeze"])
    ax.set_xlabel("Half-life, years")
    ax.set_ylabel("Out-of-sample error, g/day")
    _save(fig, "backtest.pdf")


def totals() -> None:
    point = {int(row["scenario"]): row for row in _rows(RESULTS / "world_totals.csv") if int(row["year"]) == 2100}
    draws = _rows(NEW / "si" / "data" / "model_bootstrap_draws.csv")
    specs = [
        ("Retail", "supply_mt", "ssp{}_retail"),
        ("Primary", "primary_mt", "ssp{}_primary"),
        ("Animal", "animal_mt", "ssp{}_animal"),
        ("Plant", "plant_mt", "ssp{}_plant"),
        ("SDG, larger\nsaving", "sdg_low_mt", "ssp{}_sdg_low"),
        ("SDG, smaller\nsaving", "sdg_high_mt", "ssp{}_sdg_high"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    x = np.arange(len(specs))
    width = 0.36
    for shift, scenario, colour in ((-width / 2, 1, SSP1), (width / 2, 3, SSP3)):
        heights, lower, upper = [], [], []
        for _label, column, key in specs:
            value = float(point[scenario][column])
            sample = np.array([float(row[key.format(scenario)]) for row in draws])
            lo, hi = np.quantile(sample, [0.05, 0.95])
            heights.append(value)
            lower.append(max(value - lo, 0))
            upper.append(max(hi - value, 0))
        ax.bar(x + shift, heights, width=width, color=colour, label=f"SSP{scenario}", zorder=2)
        ax.errorbar(x + shift, heights, yerr=np.vstack([lower, upper]), fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
    ax.set_xticks(x, [spec[0] for spec in specs])
    ax.set_ylabel("2100 protein, Mt")
    ax.set_ylim(0, 530)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "totals2100.pdf")


def main() -> None:
    omega()
    supply_curve()
    fan()
    shapley()
    composition()
    animal()
    backtest()
    totals()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

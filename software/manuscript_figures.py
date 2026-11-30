"""Figures for new/main_new.tex.

Run from the project root:

    python software/manuscript_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "new"

REGIONS = ["Asia", "FSU", "HIC", "LAC", "MENA", "SAARC", "SSA"]
SSP_COLOR = {
    1: "#2E7D32",
    2: "#F9A825",
    3: "#C62828",
    4: "#1565C0",
    5: "#6A1B9A",
}
KNOT = 13_000


def load(scenario):
    return pd.read_csv(RESULTS / f"ssp{scenario}.csv")


def weighted(values, weights):
    return np.average(values, weights=weights)


def history():
    d = load(2)
    weights = d.loc[d.year == 2020, ["iso3", "population"]]
    y1990 = d.loc[d.year == 1990, ["iso3", "region", "protein_g_per_day"]].dropna()
    y2018 = d.loc[d.year == 2018, ["iso3", "region", "protein_g_per_day", "gdp_pc_ppp_2017"]].dropna()
    both = y1990.merge(y2018, on=["iso3", "region"]).merge(weights, on="iso3")
    full = y2018.merge(weights, on="iso3")
    bars = []
    for region in REGIONS:
        g = both[both.region == region]
        bars.append(
            (
                weighted(g.protein_g_per_day_x, g.population),
                weighted(g.protein_g_per_day_y, g.population),
            )
        )
    return full, bars


def paths():
    rows = []
    for scenario in range(1, 6):
        d = load(scenario)
        d = d[d.population.notna() & (d.year >= 2020)]
        for year, g in d.groupby("year"):
            rows.append(
                {
                    "scenario": scenario,
                    "year": int(year),
                    "intake": weighted(g.protein_hat_g_per_day, g.population),
                    "mt": g.demand_million_tonnes.sum(),
                }
            )
    return pd.DataFrame(rows)


def draw_history(full, bars):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    ax = axes[0]
    x = np.arange(len(REGIONS))
    w = 0.38
    ax.bar(x - w / 2, [b[0] for b in bars], w, color="#bdbdbd", label="1990")
    ax.bar(x + w / 2, [b[1] for b in bars], w, color="#4d4d4d", label="2018")
    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS, fontsize=8)
    ax.set_ylabel("Protein intake (g/person/day)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("(a)", loc="left", fontsize=9)

    ax = axes[1]
    for region in REGIONS:
        g = full[full.region == region]
        ax.scatter(
            g.gdp_pc_ppp_2017,
            g.protein_g_per_day,
            s=16,
            alpha=0.85,
            label=region,
        )
    ax.axvline(KNOT, color="0.2", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita, 2017 int. $ PPP")
    ax.set_ylabel("Protein intake (g/person/day)")
    ax.set_title("(b)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    fig.savefig(OUT / "fig_history.pdf")
    plt.close(fig)


def draw_paths(series):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    specs = [
        (axes[0], "intake", "Intake (g/person/day)", "(a)", (0, 72)),
        (axes[1], "mt", "Total demand (million tonnes/year)", "(b)", None),
    ]
    for ax, col, ylabel, title, ylim in specs:
        for scenario in range(1, 6):
            g = series[series.scenario == scenario].sort_values("year")
            ax.plot(
                g.year,
                g[col],
                color=SSP_COLOR[scenario],
                lw=1.6,
                label=f"SSP{scenario}",
            )
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].legend(frameon=False, fontsize=7, ncol=1)
    fig.savefig(OUT / "fig_paths.pdf")
    plt.close(fig)


def main():
    full, bars = history()
    draw_history(full, bars)
    draw_paths(paths())


if __name__ == "__main__":
    main()

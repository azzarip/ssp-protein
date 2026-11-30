"""Country bootstrap of the supply projection.

Each draw resamples estimation countries with replacement and refits, on that
same draw, the supply curve, the out-of-sample half-life, the loss logit and
the animal-share logit. Splice ratios are within-country means of the four
overlap years, so a country's ratio does not change when the country is drawn
again. The draw stacks that country's spliced rows once per time it is drawn.

The projection uses the fixed country set and the observed anchors. Intervals
are parameter uncertainty conditional on the model.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from density_model import SUPPLY_ORIGINS, projection_inputs, supply_arrays
from model_data import DATA, NEW, RESULTS, annual_income, fnum, read_supply
from model_fit import fit_fixed_ceiling, fit_fractional_logit, grid_best, predict_path, project_loss, select_kappa
from protein_identity import _shapley_supply, load_waste

SEED = 20261116
DRAWS_PATH = NEW / "si" / "data" / "model_bootstrap_draws.csv"
PATHS_PATH = NEW / "si" / "data" / "model_bootstrap_paths.csv"
HOUR_LIMIT = 3 * 3600
COLUMNS = (
    "draw", "half_life", "half_life_used",
    "ssp1_retail", "ssp1_primary", "ssp1_animal", "ssp1_plant", "ssp1_sdg_low", "ssp1_sdg_high",
    "ssp3_retail", "ssp3_primary", "ssp3_animal", "ssp3_plant", "ssp3_sdg_low", "ssp3_sdg_high",
    "gap_retail", "gap_primary",
    "shap_supply_pop", "shap_supply_shares", "shap_supply_supply", "shap_supply_lambda",
    "shap_primary_pop", "shap_primary_shares", "shap_primary_supply", "shap_primary_lambda",
)


def _blocks(codes: np.ndarray, columns: list[np.ndarray]) -> dict:
    index: dict[str, list[int]] = {}
    for i, code in enumerate(codes):
        index.setdefault(str(code), []).append(i)
    out = {}
    for code, rows in index.items():
        chosen = np.array(rows)
        out[code] = tuple(column[chosen] for column in columns)
    return out


def _stack(drawn: np.ndarray, blocks: dict) -> tuple[np.ndarray, ...]:
    parts = []
    for copy, code in enumerate(drawn):
        block = blocks.get(str(code))
        if block is None or block[0].size == 0:
            continue
        ident = np.full(block[0].size, f"{code}#{copy}")
        parts.append((ident, *block))
    if not parts:
        raise ValueError("bootstrap draw has no rows")
    return tuple(np.concatenate([part[i] for part in parts]) for i in range(len(parts[0])))


def _loss_blocks(column: str) -> dict:
    supply = read_supply()
    wages = annual_income()
    iso, income, share = [], [], []
    for (code, year), row in supply.items():
        value = fnum(row, column)
        wage = wages.get((code, year))
        if value is None or wage is None or not 2010 <= year <= 2022 or not 0 <= value < 1:
            continue
        iso.append(code)
        income.append(wage)
        share.append(value)
    return _blocks(np.array(iso), [np.array(income, float), np.array(share, float)])


def _animal_blocks() -> dict:
    supply = read_supply()
    wages = annual_income()
    iso, income, share = [], [], []
    for (code, year), row in supply.items():
        protein = fnum(row, "protein_supply_g")
        animal = fnum(row, "animal_supply_g")
        wage = wages.get((code, year))
        if not protein or animal is None or not wage or not 1990 <= year <= 2022 or protein <= 0:
            continue
        ratio = animal / protein
        if 0 < ratio < 1:
            iso.append(code)
            income.append(wage)
            share.append(ratio)
    return _blocks(np.array(iso), [np.array(income, float), np.array(share, float)])


def _logit_beta(blocks, drawn) -> float:
    ident, income, share = _stack(drawn, blocks)
    theta, *_rest = fit_fractional_logit(np.log(income), share, ident)
    return float(theta[1])


def _tonnes(grams: np.ndarray, people: np.ndarray) -> np.ndarray:
    return grams * people * 365.0 / 1e12


def _project(curve, half, beta, beta_a, countries, anchors, panel, waste):
    """World totals by year, 2100 components, and the Shapley split."""
    paths = {scenario: {} for scenario in range(1, 6)}
    held = {}
    for scenario in range(1, 6):
        people, grams, ells, animals, weights = [], [], [], [], []
        for iso in countries:
            anchor = anchors[iso]
            year0 = anchor["year"]
            years = [year0]
            incomes = [anchor["income"]]
            for year in range(2020, 2101, 5):
                if year <= year0:
                    continue
                found = panel.get((iso, scenario, year))
                if found:
                    years.append(year)
                    incomes.append(found[0])
            path = predict_path(years, incomes, anchor["grams"], anchor["income"], curve, half)
            a0 = float(anchor["animal"]) / anchor["grams"]
            ell0 = float(anchor["loss"])
            for year, income, grams_i in zip(years, incomes, path):
                if year < 2020 or not panel[(iso, scenario, year)][1]:
                    continue
                pop = float(panel[(iso, scenario, year)][1])
                ell = float(project_loss(ell0, income, anchor["income"], beta))
                share = float(project_loss(a0, income, anchor["income"], beta_a))
                retail = float(grams_i) * pop * 365.0 / 1e12
                primary = retail / (1.0 - ell) if ell < 1 else retail
                slot = paths[scenario].setdefault(year, [0.0, 0.0])
                slot[0] += retail
                slot[1] += primary
                if year == 2100:
                    people.append(pop)
                    grams.append(float(grams_i))
                    ells.append(ell)
                    animals.append(share)
                    weights.append(waste[iso])
        if len(people) != len(countries):
            raise ValueError(f"SSP{scenario} projected {len(people)} of {len(countries)} countries")
        held[scenario] = tuple(np.array(column, float) for column in (people, grams, ells, animals, weights))
    row = {}
    for scenario, label in ((1, "ssp1"), (3, "ssp3")):
        pop, gram, ell, share, w = held[scenario]
        retail = _tonnes(gram, pop)
        primary = retail / (1.0 - ell)
        row[f"{label}_retail"] = float(retail.sum())
        row[f"{label}_primary"] = float(primary.sum())
        row[f"{label}_animal"] = float((retail * share).sum())
        row[f"{label}_plant"] = float((retail * (1.0 - share)).sum())
        row[f"{label}_sdg_low"] = float((retail * (1.0 - 0.5 * w) / (1.0 - 0.5 * ell)).sum())
        row[f"{label}_sdg_high"] = float((retail / (1.0 - 0.5 * ell)).sum())
    row["gap_retail"] = row["ssp3_retail"] - row["ssp1_retail"]
    row["gap_primary"] = row["ssp3_primary"] - row["ssp1_primary"]
    for kind in ("supply", "primary"):
        parts, _gap = _shapley_supply(
            held[1][0], held[1][1], held[1][2], held[3][0], held[3][1], held[3][2], kind,
        )
        for name, value in zip(("pop", "shares", "supply", "lambda"), parts):
            row[f"shap_{kind}_{name}"] = value
    return row, paths


def bootstrap(draws: int = 1000, seed: int = SEED) -> dict:
    """Refit ``draws`` times. Stop and report if the run would pass three hours."""
    iso, year, income, outcome = supply_arrays()
    supply_blocks = _blocks(iso, [year, income, outcome])
    loss_blocks = _loss_blocks("loss_share")
    animal_blocks = _animal_blocks()
    from fit_demand import load_history
    history = load_history(DATA / "panel.csv", DATA / "gdd.db")[1]
    gdd = {row["iso3"] for row in history if row["year"] == "2018" and row["protein_g_per_day"]}
    anchors, panel, countries = projection_inputs()
    countries = [
        code for code in countries
        if code in gdd and anchors[code]["animal"] and anchors[code]["loss"]
        and 0 < float(anchors[code]["animal"]) / anchors[code]["grams"] < 1
    ]
    waste = load_waste(countries)["w"]
    fit_rows = {row["quantity"]: row["estimate"] for row in csv.DictReader((RESULTS / "supply_fit.csv").open(encoding="utf-8"))}
    delta = fit_rows.get("cre_delta", "0")
    start = (
        float(fit_rows["cre_s0"]), float(fit_rows["cre_s_inf"]),
        float(fit_rows.get("cre_y_h") or fit_rows["y_h"]),
        float(fit_rows.get("cre_gamma") or fit_rows["gamma"]),
        0.0 if delta in ("", "nan") else float(delta),
    )
    ceiling = float(fit_rows["high_income_s_2018"])
    frame = np.array(sorted(supply_blocks))
    rng = np.random.default_rng(seed)
    records = []
    path_rows = []
    counts: dict[str, int] = {}
    failures = 0
    started = time.perf_counter()
    attempts = 0
    while len(records) < draws and attempts < draws + 40:
        attempts += 1
        drawn = rng.choice(frame, size=frame.size, replace=True)
        try:
            ident, years, wages, values = _stack(drawn, supply_blocks)
            _curve, choice = select_kappa(
                years, wages, values, ident, None, [start], SUPPLY_ORIGINS, compute_se=True,
            )
            curve = _curve
            if np.isfinite(_curve.p_delta) and _curve.p_delta < 0.05:
                curve = fit_fixed_ceiling(wages, values, ident, ceiling)
            if not np.isfinite(curve.level_inf) or not 40 < curve.level_inf < 400:
                failures += 1
                continue
            beta = _logit_beta(loss_blocks, drawn)
            beta_a = _logit_beta(animal_blocks, drawn)
            totals, paths = _project(curve, choice.half_life, beta, beta_a, countries, anchors, panel, waste)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            failures += 1
            continue
        label = "inf" if choice.half_life == float("inf") else f"{choice.half_life:g}"
        raw, _rmse = grid_best(choice.table)
        raw_label = "inf" if raw == float("inf") else f"{raw:g}"
        counts[raw_label] = counts.get(raw_label, 0) + 1
        totals["draw"] = len(records)
        totals["half_life"] = raw_label
        totals["half_life_used"] = label
        records.append(totals)
        for scenario, years_found in paths.items():
            for year, (retail, primary) in years_found.items():
                path_rows.append((len(records) - 1, scenario, year, retail, primary))
        if len(records) == 2:
            per = (time.perf_counter() - started) / 2
            print(f"bootstrap {per:.1f} s/draw; {draws} draws would take {per * draws / 3600:.2f} h", flush=True)
            if per * draws > HOUR_LIMIT:
                return {"stopped": True, "seconds_per_draw": per, "draws": draws, "failures": failures}
        if len(records) % 25 == 0:
            print(f"bootstrap {len(records)}/{draws}", flush=True)
    if len(records) < draws:
        raise RuntimeError(f"bootstrap finished {len(records)} of {draws} draws, failures={failures}")
    DRAWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DRAWS_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row[key] if key in ("draw", "half_life", "half_life_used") else f"{row[key]:.6g}" for key in COLUMNS})
    with PATHS_PATH.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("draw", "scenario", "year", "retail_mt", "primary_mt"))
        for draw, scenario, year, retail, primary in path_rows:
            writer.writerow((draw, scenario, year, f"{retail:.6g}", f"{primary:.6g}"))
    elapsed = time.perf_counter() - started
    print(f"bootstrap draws={len(records)} failures={failures} half-lives={counts} minutes={elapsed / 60:.1f}", flush=True)
    return {"stopped": False, "counts": counts, "failures": failures, "seconds": elapsed, "n": len(records)}


def main() -> None:
    bootstrap()


if __name__ == "__main__":
    main()

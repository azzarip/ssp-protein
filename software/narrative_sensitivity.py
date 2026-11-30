"""Pathway-specific diet and age-structure checks for the revision.

The headline curve is shared. This script does not refit that curve.
It recomputes 2100 totals when SSP1 and SSP5 use different ceilings,
when the animal share is evaluated at a shifted income, and when grams
scale with the change in age-structure reference energy.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from density_model import _path_years, projection_inputs, supply_arrays
from energy import profile
from model_data import DATA, RESULTS
from model_fit import SaturatingFit, fit_fixed_level, project_loss, predict_path
from protein_identity import _shapley_supply

ROOT = Path(__file__).resolve().parents[1]
BETA_LOSS = 0.03141722513420068
BETA_ANIMAL = 0.3373773828050737
HI_CEILING = 113.95555316944797


def _fit_row() -> dict[str, str]:
    with (RESULTS / "supply_fit.csv").open(encoding="utf-8", newline="") as handle:
        return {row["quantity"]: row["estimate"] for row in csv.DictReader(handle)}


def headline_curve() -> SaturatingFit:
    fit = _fit_row()
    return SaturatingFit(
        float(fit["s0"]), float(fit["s_inf"]), float(fit["y_h"]), float(fit["gamma"]),
        float(fit["delta"]),
        (float(fit["std_error"]) if False else 0.0, 0.0, 0.0, 0.0, 0.0),
        float(fit["sse"]), int(float(fit["n"])), int(float(fit["countries"])),
        True, "headline", float(fit["p_delta"]),
    )


def _vectors(curve_for, half, countries, anchors, panel, animal_income_factor=None):
    """2100 population, grams, loss share, animal share, by scenario.

    ``curve_for(scenario)`` returns the curve used for that pathway.
    ``animal_income_factor(scenario)`` multiplies 2100 income inside the
    animal-share equation only. Plant grams are then held at the baseline
    plant grams, so a lower animal share lowers total grams.
    """
    base = {}
    kept = {}
    for scenario in range(1, 6):
        curve = curve_for(scenario)
        people, grams, ells, animals, isos = [], [], [], [], []
        for iso in countries:
            anchor = anchors[iso]
            years, incomes = _path_years(iso, scenario, anchor, panel)
            if years[-1] != 2100:
                continue
            path = predict_path(years, incomes, anchor["grams"], anchor["income"], curve, half)
            pop = panel[(iso, scenario, 2100)][1]
            if not pop:
                continue
            gram = float(path[-1])
            y1 = float(incomes[-1])
            ell = float(project_loss(float(anchor["loss"]), np.array([y1]), anchor["income"], BETA_LOSS)[0])
            a0 = float(anchor["animal"]) / anchor["grams"]
            share = float(project_loss(a0, np.array([y1]), anchor["income"], BETA_ANIMAL)[0])
            people.append(float(pop))
            grams.append(gram)
            ells.append(ell)
            animals.append(share)
            isos.append(iso)
        base[scenario] = [np.array(v, float) for v in (people, grams, ells, animals)]
        kept[scenario] = isos
    if animal_income_factor is None:
        return base
    out = {}
    plain = _vectors(curve_for, half, countries, anchors, panel, None)
    for scenario in range(1, 6):
        factor = animal_income_factor(scenario)
        people, grams, ells, animals = plain[scenario]
        if factor == 1.0:
            out[scenario] = plain[scenario]
            continue
        new_animals = []
        new_grams = []
        for iso, gram, share in zip(kept[scenario], grams, animals):
            anchor = anchors[iso]
            _years, incomes = _path_years(iso, scenario, anchor, panel)
            y1 = float(incomes[-1]) * factor
            a0 = float(anchor["animal"]) / anchor["grams"]
            shifted = float(project_loss(a0, np.array([y1]), anchor["income"], BETA_ANIMAL)[0])
            plant = gram * (1.0 - share)
            total = plant / (1.0 - shifted) if shifted < 1 else gram
            new_grams.append(total)
            new_animals.append(shifted)
        out[scenario] = [people, np.array(new_grams), ells, np.array(new_animals)]
    return out


def _report(name, held):
    print(f"\n== {name}")
    totals = {}
    for scenario in range(1, 6):
        pop, gram, ell, share = held[scenario]
        retail = gram * pop * 365.0 / 1e12
        animal = retail * share
        totals[scenario] = (float(retail.sum()), float(animal.sum()))
        print(
            f"  SSP{scenario} retail {retail.sum():.2f}  animal {animal.sum():.2f}  "
            f"plant {(retail - animal).sum():.2f}  n {pop.size}  "
            f"g/person {np.average(gram, weights=pop):.2f}  "
            f"animal share {np.average(share, weights=pop):.3f}"
        )
    parts, gap = _shapley_supply(
        held[1][0], held[1][1], held[1][2], held[3][0], held[3][1], held[3][2], "supply",
    )
    print(
        f"  gap {gap:.2f}  pop {parts[0]:.2f}  shares {parts[1]:.2f}  "
        f"grams {parts[2]:.2f}  loss {parts[3]:.2f}  sum {sum(parts):.2f}"
    )
    return totals, parts, gap


def _age(countries):
    e_ref_raw = profile()
    e_ref = {}
    for (group, sex), value in e_ref_raw.items():
        e_ref[(group.replace("--", "-"), sex)] = value
    from model_data import load_shares
    shares, people, _gap = load_shares(
        DATA / "wcde_v3_age_sex.csv", set(countries), years={2020, 2100},
    )
    sample = next(iter(shares.values()))
    print("\nage keys", sorted(sample))

    def bounds(group: str) -> tuple[float, float]:
        group = group.replace("--", "-")
        if group.endswith("+"):
            lo = float(group[:-1])
            return lo, lo + 5
        lo, hi = group.split("-")
        return float(lo), float(hi) + 1

    def energy(share) -> float:
        total = 0.0
        for (group, sex), weight in share.items():
            key = (group.replace("--", "-"), sex)
            if key not in e_ref:
                raise KeyError(key)
            total += weight * e_ref[key]
        return total

    def stats(scenario, year):
        young = old = energy_sum = pop_sum = 0.0
        ages = []
        weights = []
        missing = 0
        for iso in countries:
            share = shares.get((iso, scenario, year))
            pop = people.get((iso, scenario, year))
            if not share or not pop:
                missing += 1
                continue
            pop_sum += pop
            energy_sum += energy(share) * pop
            for group, weight in share.items():
                # weight is summed over sex by regrouping below
                pass
            by_group: dict[str, float] = {}
            for (group, _sex), weight in share.items():
                by_group[group] = by_group.get(group, 0.0) + weight
            for group, weight in by_group.items():
                lo, hi = bounds(group)
                if lo < 15:
                    young += weight * pop
                if lo >= 65:
                    old += weight * pop
                ages.append((lo + hi) / 2)
                weights.append(weight * pop)
        order = np.argsort(ages)
        ages_a = np.array(ages)[order]
        weights_a = np.array(weights)[order]
        cum = np.cumsum(weights_a)
        median = float(ages_a[np.searchsorted(cum, cum[-1] / 2)])
        return {
            "n": len(countries) - missing,
            "missing": missing,
            "pop": pop_sum,
            "young": young / pop_sum,
            "old": old / pop_sum,
            "kcal": energy_sum / pop_sum,
            "median_age": median,
        }

    print("== age structure, 163-country sample")
    out = {}
    for scenario, year in ((1, 2020), (1, 2100), (3, 2020), (3, 2100), (5, 2100)):
        row = stats(scenario, year)
        out[(scenario, year)] = row
        print(
            f"  SSP{scenario} {year}: median age {row['median_age']:.1f}  "
            f"under 15 {100 * row['young']:.1f}%  65+ {100 * row['old']:.1f}%  "
            f"ref kcal {row['kcal']:.0f}  countries {row['n']} missing {row['missing']}"
        )
    return out, shares, people


def _scale_age(held, countries, shares, people, age_rows):
    """Multiply 2100 grams by E_2100 / E_2020. Reference energy only."""
    e_ref_raw = profile()
    e_ref = {(group.replace("--", "-"), sex): value for (group, sex), value in e_ref_raw.items()}

    def energy(share) -> float:
        return sum(weight * e_ref[(group.replace("--", "-"), sex)] for (group, sex), weight in share.items())

    scaled = {}
    for scenario in (1, 3):
        pop, gram, ell, share_a = held[scenario]
        grams = []
        used = 0
        for iso, g in zip(countries, gram):
            now = shares.get((iso, scenario, 2100))
            then = shares.get((iso, scenario, 2020))
            if not now or not then:
                grams.append(g)
                continue
            grams.append(g * energy(now) / energy(then))
            used += 1
        scaled[scenario] = [pop, np.array(grams), ell, share_a]
        print(f"  age-scaled SSP{scenario} used {used}")
    return scaled


def _japan():
    def years(path: Path):
        found = []
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["Area Code"] == "110" and row["Item Code"] == "2901" and row["Element Code"] == "674":
                    found.append(int(row["Year"]))
        return found

    historic = DATA / "FAO" / "FoodBalanceSheetsHistoric_E_All_Data_(Normalized).csv"
    current = DATA / "FAO" / "FoodBalanceSheets_E_All_Data_(Normalized).csv"
    old = years(historic)
    new = years(current)
    print(
        f"\nJapan protein supply historic n={len(old)} "
        f"years {min(old) if old else None}-{max(old) if old else None}; "
        f"Food Balances 2010- n={len(new)} "
        f"years {min(new) if new else None}-{max(new) if new else None}"
    )


def _bootstrap():
    path = ROOT / "new" / "si" / "data" / "model_bootstrap_draws.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    x = np.array([float(row["ssp1_retail"]) for row in rows])
    y = np.array([float(row["ssp3_retail"]) for row in rows])
    point = 300.4
    print(
        f"\nbootstrap n={x.size} SSP1 mean {x.mean():.2f} median {np.median(x):.2f} "
        f"p05 {np.quantile(x, 0.05):.2f} p95 {np.quantile(x, 0.95):.2f} "
        f"min {x.min():.2f} max {x.max():.2f} skew {((x - x.mean()) ** 3).mean() / x.std() ** 3:.2f} "
        f"share below point {(x < point).mean():.2f}"
    )
    print(
        f"  SSP3 mean {y.mean():.2f} median {np.median(y):.2f} "
        f"skew {((y - y.mean()) ** 3).mean() / y.std() ** 3:.2f}"
    )


def _dates():
    paths = [
        DATA / "FAO" / "FoodBalanceSheets_E_All_Data_(Normalized).csv",
        DATA / "FAO" / "FoodBalanceSheetsHistoric_E_All_Data_(Normalized).csv",
        DATA / "gdp_oecd_envgrowth2025.csv",
        DATA / "wcde_v3_age_sex.csv",
    ]
    print("\nfile dates")
    for path in paths:
        print(f"  {path.name} {datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d}")


def _put_narrative(rows: list[tuple[str, float]]) -> None:
    lines = ["% Written by software/narrative_sensitivity.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{name}}}{{{value:.1f}}}" for name, value in rows]
    path = ROOT / "new" / "si" / "model_narrative.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def export_numbers():
    """Refit the pathway-diet and age checks and write their 2100 totals as macros."""
    curve = headline_curve()
    anchors, panel, countries = projection_inputs()
    countries = [
        iso for iso in countries
        if anchors[iso]["animal"] and anchors[iso]["loss"]
        and 0 < float(anchors[iso]["animal"]) / anchors[iso]["grams"] < 1
    ]
    print(f"countries {len(countries)}")
    same = lambda scenario: curve
    held = _vectors(same, 25, countries, anchors, panel)
    _report("headline", held)

    iso, _year, income, outcome = supply_arrays()
    low = fit_fixed_level(income, outcome, iso, HI_CEILING, compute_se=False)
    high = fit_fixed_level(income, outcome, iso, 200.0, compute_se=False)
    print(f"refit ceiling 114: S0 {low.level0:.2f} Yh {low.y_h:.0f} gamma {low.gamma:.3f}")
    print(f"refit ceiling 200: S0 {high.level0:.2f} Yh {high.y_h:.0f} gamma {high.gamma:.3f}")

    def ceilings(scenario):
        if scenario == 1:
            return low
        if scenario == 5:
            return high
        return curve

    mixed, _mixed_parts, _mixed_gap = _report(
        "SSP1 ceiling 114, SSP5 ceiling 200, others headline",
        _vectors(ceilings, 25, countries, anchors, panel),
    )

    def only_low(scenario):
        return low if scenario == 1 else curve

    low_totals, low_parts, low_gap = _report(
        "SSP1 ceiling 114 only", _vectors(only_low, 25, countries, anchors, panel),
    )

    def shift(scenario):
        if scenario == 1:
            return 0.5
        if scenario == 5:
            return 2.0
        return 1.0

    shifted, shift_parts, shift_gap = _report(
        "SSP1 animal income x0.5, SSP5 x2, plant grams fixed",
        _vectors(same, 25, countries, anchors, panel, shift),
    )

    age_rows, shares, people = _age(countries)
    print("== age-scaled grams")
    scaled = _scale_age(held, countries, shares, people, age_rows)
    both = {1: scaled[1], 3: scaled[3]}
    for scenario in (2, 4, 5):
        both[scenario] = held[scenario]
    _age_totals, _age_parts, age_gap = _report("age-scaled SSP1 and SSP3", both)
    _put_narrative([
        ("ModelNarrLowSspOne", low_totals[1][0]),
        ("ModelNarrLowGap", low_gap),
        ("ModelNarrLowPop", low_parts[0]),
        ("ModelNarrLowShares", low_parts[1]),
        ("ModelNarrLowGrams", low_parts[2]),
        ("ModelNarrHighSspFive", mixed[5][0]),
        ("ModelNarrShiftAnimalSspOne", shifted[1][1]),
        ("ModelNarrShiftAnimalSspFive", shifted[5][1]),
        ("ModelNarrShiftGap", shift_gap),
        ("ModelNarrShiftPop", shift_parts[0]),
        ("ModelNarrShiftShares", shift_parts[1]),
        ("ModelNarrShiftGrams", shift_parts[2]),
        ("ModelAgeGap", age_gap),
    ])


def main():
    export_numbers()
    _bootstrap()
    _dates()
    _japan()


if __name__ == "__main__":
    main()

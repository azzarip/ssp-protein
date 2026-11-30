"""Intake, retail supply and primary protein, with the Shapley split.

Tonnes are million tonnes: grams/day * persons * 365 / 1e12.
The 2018 retail total uses the Food Balance population. It matches the
three-year Food Balance supply by the definition of omega.
Projection years use the panel population.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from math import factorial
from pathlib import Path

import numpy as np

from model_data import DATA, RESULTS, fnum, load_shares, read_supply, study_isos
from model_fit import SaturatingFit

NEW = Path(__file__).resolve().parents[1] / "new"
FACTORS = ("population", "shares", "agesex", "density", "omega", "lambda")


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _e_ref():
    sex = {"male": 0, "female": 1}
    return {(row["group"], sex[row["sex"]]): float(row["e_ref_kcal"]) for row in _rows(RESULTS / "energy_profile.csv")}


def _rho():
    sex = {"male": 0, "female": 1}
    out = defaultdict(dict)
    for row in _rows(RESULTS / "rho_2018.csv"):
        out[row["iso3"]][(row["group"], sex[row["sex"]])] = float(row["rho"])
    return out


def _k2018():
    return {
        row["iso3"]: float(row["k"])
        for row in _rows(RESULTS / "energy_country.csv")
        if row["scenario"] == "0" and row["year"] == "2018"
    }


def _kernel(share, e_ref, rho):
    total = 0.0
    for key, weight in share.items():
        if weight <= 0:
            continue
        if key not in e_ref or key not in rho:
            return None
        total += weight * e_ref[key] * rho[key]
    return total


def _paths():
    density, mult = {}, {}
    for scenario in range(1, 6):
        for row in _rows(RESULTS / f"density_projection_ssp{scenario}.csv"):
            density[(row["iso3"], scenario, int(row["year"]))] = row
        path = RESULTS / f"multipliers_ssp{scenario}.csv"
        if path.is_file():
            for row in _rows(path):
                mult[(row["iso3"], scenario, int(row["year"]))] = row
    return density, mult


def _curve():
    found = {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "density_fit.csv")}
    return SaturatingFit(
        float(found["pi0"]), float(found["pi_inf"]), float(found["y_h"]), float(found["gamma"]),
        float("nan") if found["delta"] in ("", "nan") else float(found["delta"]),
        (float("nan"),) * 5, float(found["sse"]), int(float(found["n"])), int(float(found["countries"])),
        True, "fe" if found.get("g3_fixed_effects") == "1" else "cre",
        float(found["p_delta"]) if found["p_delta"] not in ("", "nan") else float("nan"),
    )


def million_tonnes(grams, population) -> float:
    return float(grams) * float(population) * 365.0 / 1e12


def _countries(density, mult, k, rho):
    kept = []
    for iso in study_isos():
        if iso not in k or iso not in rho:
            continue
        ok = True
        for scenario in range(1, 6):
            row = mult.get((iso, scenario, 2100))
            dens = density.get((iso, scenario, 2100))
            if not row or not dens or not dens.get("population") or not row.get("lambda"):
                ok = False
        if ok:
            kept.append(iso)
    return kept


def world(countries, density, mult, k, rho, e_ref, shares):
    pi2018 = {iso: float(density[(iso, 1, 2018)]["pi"]) for iso in countries}
    out = {}
    for scenario in range(1, 6):
        out[scenario] = {}
        for year in (2018, *range(2020, 2101, 5)):
            intake = supply = primary = low = high = people = 0.0
            n = 0
            for iso in countries:
                row_d = density.get((iso, scenario, year))
                row_m = mult.get((iso, scenario, year))
                share_key = (iso, scenario if year >= 2020 else 2, 2020 if year == 2018 else year)
                share = shares.get(share_key)
                if not row_d or not row_m or not share or not row_d["population"]:
                    continue
                kern = _kernel(share, e_ref, rho[iso])
                if kern is None or pi2018[iso] <= 0:
                    continue
                grams = k[iso] * (float(row_d["pi"]) / pi2018[iso]) * kern
                omega = float(row_m["omega"])
                ell = float(row_m["loss_share"])
                lam = 1.0 / (1.0 - ell)
                mt = million_tonnes(grams, row_d["population"])
                intake += mt
                supply += mt * omega
                primary += mt * omega * lam
                if year >= 2030:
                    saved_omega = 1.0 + 0.5 * (omega - 1.0)
                    half_ell = 0.5 * ell
                    low += mt * saved_omega / (1.0 - half_ell)
                    high += mt * omega / (1.0 - half_ell)
                else:
                    low += mt * omega * lam
                    high += mt * omega * lam
                people += float(row_d["population"])
                n += 1
            out[scenario][year] = {
                "intake": intake, "supply": supply, "primary": primary,
                "sdg_low": low, "sdg_high": high, "population": people, "n": n,
            }
    sizes = {out[scenario][2100]["n"] for scenario in range(1, 6)}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"2100 country counts differ by SSP: {sizes}")
    return out


def _state(countries, density, mult, k, rho, e_ref, shares, scenario, year=2100):
    rows = []
    for iso in countries:
        kern = _kernel(shares[(iso, scenario, year)], e_ref, rho[iso])
        row_d, row_m = density[(iso, scenario, year)], mult[(iso, scenario, year)]
        rows.append((
            float(row_d["population"]), kern, float(row_d["pi"]), float(row_m["omega"]),
            float(row_m["loss_share"]), k[iso], float(density[(iso, 1, 2018)]["pi"]),
        ))
    return [np.array(column, float) for column in zip(*rows)]


def shapley(n1, a1, pi1, om1, ell1, n3, a3, pi3, om3, ell3, k, pi0, kind):
    pop1, pop3 = float(n1.sum()), float(n3.sum())
    s1, s3 = n1 / pop1, n3 / pop3
    values = {}
    for mask in range(64):
        people = (pop3 if mask & 1 else pop1) * (s3 if mask & 2 else s1)
        kern = a3 if mask & 4 else a1
        pi = pi3 if mask & 8 else pi1
        omega = om3 if mask & 16 else om1
        ell = ell3 if mask & 32 else ell1
        grams = k * (pi / pi0) * kern * people
        if kind != "intake":
            grams *= omega
            if kind == "primary":
                grams /= (1.0 - ell)
        values[mask] = float(np.sum(grams) * 365.0 / 1e12)
    parts = []
    for bit in range(6):
        acc = 0.0
        flag = 1 << bit
        for mask in range(64):
            if mask & flag:
                continue
            size = int(mask.bit_count())
            weight = factorial(size) * factorial(5 - size) / factorial(6)
            acc += weight * (values[mask | flag] - values[mask])
        parts.append(acc)
    return parts, values[63] - values[0]


def _check_shapley():
    n1 = np.array([1.0e8, 2.0e8])
    a = np.array([50.0, 60.0])
    pi = np.array([0.12, 0.14])
    om = np.array([1.2, 1.1])
    ell = np.array([0.05, 0.08])
    parts, gap = shapley(n1, a, pi, om, ell, n1 * 2, a, pi, om, ell, np.ones(2), pi, "intake")
    if abs(sum(parts) - gap) > 1e-6 or abs(parts[0] - gap) > 1e-6:
        raise AssertionError(f"Shapley population identity failed: {parts} {gap}")


def _smooth(supply, iso):
    found = []
    for year in (2017, 2018, 2019):
        value = fnum(supply.get((iso, year), {}), "protein_supply_g")
        if value:
            found.append(value)
    return float(np.mean(found)) if found else None


def _fbs_check(countries, k, rho, e_ref, shares, density, mult):
    supply = read_supply()
    model = smooth_total = single = 0.0
    for iso in countries:
        pop = fnum(supply.get((iso, 2018), {}), "population")
        protein = fnum(supply.get((iso, 2018), {}), "protein_supply_g")
        averaged = _smooth(supply, iso)
        share = shares.get((iso, 2, 2020))
        row_m = mult.get((iso, 1, 2018))
        if not pop or not share or not row_m or iso not in rho or not averaged:
            continue
        kern = _kernel(share, e_ref, rho[iso])
        if kern is None:
            continue
        grams = k[iso] * kern
        model += million_tonnes(grams * float(row_m["omega"]), pop)
        smooth_total += million_tonnes(averaged, pop)
        if protein:
            single += million_tonnes(protein, pop)
    if smooth_total <= 0:
        raise ValueError("2018 Food Balance total is zero")
    return abs(model - smooth_total) / smooth_total, abs(model - single) / single if single else float("nan")


def _intervals(path: Path | None = None) -> dict[str, dict[str, float]]:
    path = path or (NEW / "si" / "data" / "model_bootstrap_draws.csv")
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    skip = {"draw", "half_life", "half_life_used"}
    out = {}
    for key in rows[0]:
        if key in skip:
            continue
        values = np.array([float(row[key]) for row in rows if row[key] != ""], float)
        if values.size == 0 or not np.isfinite(values).all():
            continue
        out[key] = {
            "median": float(np.median(values)),
            "lo": float(np.quantile(values, 0.05)),
            "hi": float(np.quantile(values, 0.95)),
        }
    return out


def _supply_tables(put) -> None:
    """Back-test grid, ceiling profile and the sensitivity rows. Every cell is a macro."""
    backtest = RESULTS / "supply_backtest.csv"
    if backtest.is_file():
        grid: dict[tuple[str, str], str] = {}
        origins = []
        halves = []
        with backtest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                grid[(row["origin"], row["half_life"])] = row["rmse"]
                if row["origin"] not in origins:
                    origins.append(row["origin"])
                if row["half_life"] not in halves:
                    halves.append(row["half_life"])
        body = []
        for origin in origins:
            cells = []
            for half in halves:
                raw = grid.get((origin, half), "")
                name = "ModelBtY" + origin + "H" + ("Inf" if half == "inf" else half.replace(".", "p"))
                if raw:
                    put(name, f"{float(raw):.2f}")
                    cells.append(f"\\{_spell(name)}")
                else:
                    cells.append("")
            body.append(origin + " & " + " & ".join(cells) + r" \\")
        spec = "l" + "r" * len(halves)
        text = "\\begin{tabular}{" + spec + "}\n" + " & ".join(["Origin", *halves]) + " \\\\\n" + "\n".join(body) + "\n\\end{tabular}\n"
        (NEW / "si" / "tables" / "model_backtest.tex").write_text(text, encoding="utf-8")
    sensitivity = RESULTS / "supply_sensitivity.csv"
    if not sensitivity.is_file():
        return
    labels = {
        "headline": "Headline",
        "immediate": "Immediate adjustment",
        "freeze": "Freeze",
        "half_10": "Half-life 10 years",
        "half_50": "Half-life 50 years",
        "mu_25": "Offset decay, 25-year half-life",
        "mu_50": "Offset decay, 50-year half-life",
        "sinf_110": "S infinity 110 g",
        "sinf_200": "S infinity 200 g",
        "new_only": "2010--2022 only",
        "fixed_effects": "Mundlak fixed effects",
        "anchor_2018_only": "Without the anchor-year rule",
        "food_denominator": "Food plus losses denominator, pre-loss",
    }
    found: dict[tuple[str, str], str] = {}
    with sensitivity.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            found[(row["variant"], row["scenario"])] = row["retail_mt"]
    body = []
    for key, label in labels.items():
        if (key, "1") not in found:
            continue
        cells = []
        for scenario, tag in (("1", "One"), ("3", "Three")):
            raw = found.get((key, scenario))
            if raw is None:
                cells.append("")
                continue
            name = f"ModelSens{''.join(part.capitalize() for part in key.split('_'))}Ssp{tag}"
            put(name, f"{float(raw):.1f}")
            cells.append(f"\\{_spell(name)}")
        body.append(label + " & " + " & ".join(cells) + r" \\")
    (NEW / "si" / "tables" / "model_sensitivity.tex").write_text(
        "\\begin{tabular}{lrr}\nVariant & SSP1 & SSP3 \\\\\n" + "\n".join(body) + "\n\\end{tabular}\n",
        encoding="utf-8",
    )
    quintiles = RESULTS / "g1_quintiles.csv"
    if quintiles.is_file():
        body = []
        with quintiles.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                name = f"ModelOmegaQ{row['quintile']}"
                put(name, f"{float(row['median_omega']):.2f}")
                share = f"ModelOmegaShareQ{row['quintile']}"
                put(share, f"{100 * float(row['share_below_1']):.0f}")
                body.append(
                    f"{row['quintile']} & {row['n']} & \\{_spell(name)} & \\{_spell(share)}\\% \\\\"
                )
        (NEW / "si" / "tables" / "model_omega_quintiles.tex").write_text(
            "\\begin{tabular}{rrrr}\nQuintile & Countries & Median $\\omega$ & Share below 1 \\\\\n"
            + "\n".join(body) + "\n\\end{tabular}\n",
            encoding="utf-8",
        )


def _shown(value: float) -> float:
    """One-decimal value as it is printed, so gaps match the table by eye."""
    return float(f"{value:.1f}")


def _derived(put, series) -> None:
    """Quantities the prose used to hard-code. All of them are functions of the projection."""
    one, three = series[1][2100], series[3][2100]
    if "sdg_high" in one and "sdg_low" in one:
        put("ModelWasteGapSspOne", f"{_shown(one['sdg_high']) - _shown(one['sdg_low']):.1f}")
        put("ModelWasteGapSspThree", f"{_shown(three['sdg_high']) - _shown(three['sdg_low']):.1f}")
    if one.get("population") and three.get("population"):
        put("ModelGramsSspOne", f"{one['supply'] * 1e12 / (one['population'] * 365.0):.1f}")
        put("ModelGramsSspThree", f"{three['supply'] * 1e12 / (three['population'] * 365.0):.1f}")
    if "plant" in one and "animal" in one:
        plant = _shown(three["plant"]) - _shown(one["plant"])
        put("ModelPlantGap", f"{plant:.1f}")
        put("ModelAnimalGap", f"{_shown(three['animal']) - _shown(one['animal']):.1f}")
        # FAO yearbook 2024: cropland 1.57 billion ha in 2022.
        # FAOSTAT Analytical Brief 79: cereal production 3.1 billion tonnes in 2022.
        # FAO cereal definition: grain is 6--12 percent protein. 10 percent is the midpoint.
        # 0.4 t protein/ha is 4 t grain/ha at that midpoint, a round yield near the recent world average.
        cropland_mha = 1570.0
        cereal_mt = 3100.0
        grain = plant / 0.10
        put("ModelPlantGrain", f"{grain:.0f}")
        put("ModelPlantCerealPct", f"{100.0 * grain / cereal_mt:.0f}")
        put("ModelPlantPerHa", f"{plant * 1e3 / cropland_mha:.0f}")
        put("ModelPlantLand", f"{plant / 0.40:.0f}")
        put("ModelPlantCroplandPct", f"{100.0 * (plant / 0.40) / cropland_mha:.0f}")
    # Safe level 0.83 g/kg (WHO 2007) at the SI reference weights, BMI 22.
    male = 22.0 * 1.70 ** 2
    female = 22.0 * 1.58 ** 2
    put("ModelSafeGrams", f"{0.83 * (male + female) / 2.0:.1f}")
    covered = {}
    coverage = RESULTS / "coverage.csv"
    if coverage.is_file():
        with coverage.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["year"] == "2100" and row["share"]:
                    covered[int(row["scenario"])] = float(row["share"])
    if 1 in covered and 3 in covered and covered[1] and covered[3]:
        scaled = {}
        for scenario, tag, row in ((1, "One", one), (3, "Three", three)):
            total = row["supply"] / covered[scenario]
            scaled[scenario] = total
            put(f"ModelCoverageSsp{tag}", f"{total:.1f}")
            put(f"ModelCoverageAddSsp{tag}", f"{total - row['supply']:.1f}")
        put(
            "ModelCoverageAddGap",
            f"{(scaled[3] - three['supply']) - (scaled[1] - one['supply']):.1f}",
        )
    draws = NEW / "si" / "data" / "model_bootstrap_draws.csv"
    if draws.is_file():
        tail = []
        with draws.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("ssp1_retail"):
                    tail.append(float(row["ssp1_retail"]))
        if tail:
            put("ModelTailSspOne", f"{max(tail):.1f}")


def _spell(name: str) -> str:
    words = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
    return "".join(words[int(char)] if char.isdigit() else char for char in name)


def _write(series, parts, gaps, half, factors=FACTORS, intake_label="Intake"):
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / "si" / "tables").mkdir(parents=True, exist_ok=True)
    (NEW / "si" / "data").mkdir(parents=True, exist_ok=True)
    numbers = {}

    def put(name, value):
        numbers[_spell(name)] = value

    for scenario, label in ((1, "One"), (3, "Three")):
        row = series[scenario][2100]
        put(f"ModelIntakeSsp{label}", f"{row['intake']:.1f}")
        put(f"ModelSupplySsp{label}", f"{row['supply']:.1f}")
        put(f"ModelPrimarySsp{label}", f"{row['primary']:.1f}")
        put(f"ModelSdgLowSsp{label}", f"{row['sdg_low']:.1f}")
        put(f"ModelSdgHighSsp{label}", f"{row['sdg_high']:.1f}")
    tags = ("Pop", "Shares", "Supply", "Lambda") if len(factors) == 4 else ("Pop", "Shares", "Age", "Density", "Omega", "Lambda")
    for kind, values in parts.items():
        for tag, value in zip(tags, values):
            put(f"ModelShap{kind.capitalize()}{tag}", f"{value:.1f}")
        put(f"ModelGap{kind.capitalize()}", f"{gaps[kind]:.1f}")
    put("ModelHalfLife", "inf" if half == float("inf") else f"{half:g}")
    put("ModelIntervalLabel", "parameter uncertainty conditional on the model")

    def tabular(path, header, body):
        spec = "l" + "r" * (len(header) - 1)
        path.write_text(
            "\\begin{tabular}{" + spec + "}\n" + " & ".join(header) + " \\\\\n" + "\n".join(body) + "\n\\end{tabular}\n",
            encoding="utf-8",
        )

    intervals = _intervals()
    spec = [
        ("intake", "Intake", intake_label), ("supply", "Supply", "Retail supply"), ("primary", "Primary", "Pre-loss"),
    ]
    if "animal" in series[1][2100]:
        spec += [
            ("animal", "Animal", "Animal, retail"), ("plant", "Plant", "Plant, retail"),
            ("animal_primary", "AnimalPrimary", "Animal, pre-loss"), ("plant_primary", "PlantPrimary", "Plant, pre-loss"),
        ]
    spec += [
        ("sdg_low", "SdgLow", "SDG 12.3 pre-loss, larger saving"),
        ("sdg_high", "SdgHigh", "SDG 12.3 pre-loss, smaller saving"),
    ]
    ssp_name = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
    interval_key = {
        ("supply", 1): "ssp1_retail", ("supply", 3): "ssp3_retail",
        ("primary", 1): "ssp1_primary", ("primary", 3): "ssp3_primary",
        ("animal", 1): "ssp1_animal", ("animal", 3): "ssp3_animal",
        ("plant", 1): "ssp1_plant", ("plant", 3): "ssp3_plant",
        ("sdg_low", 1): "ssp1_sdg_low", ("sdg_low", 3): "ssp3_sdg_low",
        ("sdg_high", 1): "ssp1_sdg_high", ("sdg_high", 3): "ssp3_sdg_high",
    }

    def point_cell(key, tag, scenario):
        value = series[scenario][2100][key]
        name = f"Model{tag}Ssp{ssp_name[scenario]}"
        put(name, f"{value:.1f}")
        found = intervals.get(interval_key.get((key, scenario), ""))
        if not found:
            return f"\\{name}"
        put(name + "Lo", f"{found['lo']:.1f}")
        put(name + "Med", f"{found['median']:.1f}")
        put(name + "Hi", f"{found['hi']:.1f}")
        return f"\\{name} [\\{name}Lo, \\{name}Hi]"

    body = []
    for key, tag, label in spec:
        if key not in series[1][2100]:
            continue
        body.append(label + " & " + " & ".join(point_cell(key, tag, s) for s in range(1, 6)) + r" \\")
    tabular(NEW / "si" / "tables" / "model_demand2100.tex", ["", "SSP1", "SSP2", "SSP3", "SSP4", "SSP5"], body)
    body = []
    shap_tags = ("Pop", "Shares", "Supply", "Lambda") if len(factors) == 4 else ("Pop", "Shares", "Age", "Density", "Omega", "Lambda")
    for kind in parts:
        cells = []
        for tag, value in zip(shap_tags, parts[kind]):
            name = f"ModelShap{kind.capitalize()}{tag}"
            put(name, f"{value:.1f}")
            found = intervals.get(f"shap_{kind}_{tag.lower()}")
            if found:
                put(name + "Lo", f"{found['lo']:.1f}")
                put(name + "Hi", f"{found['hi']:.1f}")
                cells.append(f"\\{name} [\\{name}Lo, \\{name}Hi]")
            else:
                cells.append(f"\\{name}")
        gap_name = f"ModelGap{kind.capitalize()}"
        put(gap_name, f"{gaps[kind]:.1f}")
        found = intervals.get("gap_retail" if kind == "supply" else f"gap_{kind}")
        if found:
            put(gap_name + "Lo", f"{found['lo']:.1f}")
            put(gap_name + "Hi", f"{found['hi']:.1f}")
            cells.append(f"\\{gap_name} [\\{gap_name}Lo, \\{gap_name}Hi]")
        else:
            cells.append(f"\\{gap_name}")
        body.append(kind + " & " + " & ".join(cells) + r" \\")
    tabular(
        NEW / "si" / "tables" / "model_decomp.tex",
        ["", *factors, "gap"],
        body,
    )
    if "animal" in series[1][2100]:
        _supply_tables(put)
    _derived(put, series)
    text = ["% Written by software/protein_identity.py. Do not edit by hand."]
    text += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    (NEW / "si" / "model_numbers.tex").write_text("\n".join(text) + "\n", encoding="utf-8")
    with (RESULTS / "world_totals.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "scenario", "year", "intake_mt", "supply_mt", "primary_mt",
            "animal_mt", "plant_mt", "animal_primary_mt", "plant_primary_mt",
            "sdg_low_mt", "sdg_high_mt", "population", "countries",
        ))
        for scenario, years in series.items():
            for year, row in years.items():
                writer.writerow((
                    scenario, year, f"{row['intake']:.6g}", f"{row['supply']:.6g}", f"{row['primary']:.6g}",
                    f"{row.get('animal', float('nan')):.6g}", f"{row.get('plant', float('nan')):.6g}",
                    f"{row.get('animal_primary', float('nan')):.6g}", f"{row.get('plant_primary', float('nan')):.6g}",
                    f"{row['sdg_low']:.6g}", f"{row['sdg_high']:.6g}", f"{row['population']:.8g}", row["n"],
                ))


def _shapley_supply(n1, s1, ell1, n3, s3, ell3, kind):
    """Population, country shares, retail grams per capita, and the loss multiplier."""
    pop1, pop3 = float(n1.sum()), float(n3.sum())
    share1, share3 = n1 / pop1, n3 / pop3
    values = {}
    for mask in range(16):
        people = (pop3 if mask & 1 else pop1) * (share3 if mask & 2 else share1)
        grams = (s3 if mask & 4 else s1) * people
        if kind == "primary":
            ell = ell3 if mask & 8 else ell1
            grams = grams / (1.0 - ell)
        values[mask] = float(np.sum(grams) * 365.0 / 1e12)
    parts = []
    for bit in range(4):
        acc = 0.0
        flag = 1 << bit
        for mask in range(16):
            if mask & flag:
                continue
            size = int(mask.bit_count())
            weight = factorial(size) * factorial(3 - size) / factorial(4)
            acc += weight * (values[mask | flag] - values[mask])
        parts.append(acc)
    return parts, values[15] - values[0]


def load_waste(countries: list[str]) -> dict:
    """2022 UN SDG 12.3.1b waste share. Missing countries take their income-group median.

    Wasted food is assumed to have the average protein content of the food supply.
    Waste is produce-heavy, so the larger retail saving overstates the protein saving.
    """
    import sqlite3

    import openpyxl
    import pycountry

    from model_data import annual_income

    book = openpyxl.load_workbook(DATA / "DF_SDG_12_3_1b.xlsx", read_only=True, data_only=True)
    sheet = book["Goal12"]
    rows = sheet.iter_rows(values_only=True)
    header = [name for name in next(rows)]
    col = {name: i for i, name in enumerate(header) if name}
    collected: dict[tuple, list] = {}
    for row in rows:
        if row[col["SeriesCode"]] != "AG_FOOD_WST_PC" or row[col["Source"]] != "Food Waste Index Report 2024":
            continue
        if row[col["TimePeriod"]] != 2022 or row[col["Food Waste Sector"]] not in ("HHS", "RTL", "OOHC"):
            continue
        key = (int(row[col["GeoAreaCode"]]), row[col["Food Waste Sector"]])
        collected.setdefault(key, []).append((float(row[col["Value"]]), "" if row[col["FootNote"]] is None else str(row[col["FootNote"]])))
    book.close()
    by_iso: dict[str, dict] = {}
    for (m49, sector), values in collected.items():
        amounts = [item[0] for item in values]
        if max(amounts) - min(amounts) > 0.01 * max(1.0, max(amounts)):
            raise ValueError(f"conflicting waste for M49 {m49} {sector}")
        found = pycountry.countries.get(numeric=f"{m49:03d}")
        iso = "CHN" if m49 == 156 else (None if found is None else found.alpha_3)
        if iso is None:
            continue
        slot = by_iso.setdefault(iso, {})
        slot[sector] = (amounts[0], values[0][1])
    supply = read_supply()
    direct = {}
    outside = []
    for iso, sectors in by_iso.items():
        if not all(name in sectors for name in ("HHS", "RTL", "OOHC")):
            continue
        food = fnum(supply.get((iso, 2022), {}), "food_kg_cap")
        if not food or food <= 0:
            continue
        total = sum(sectors[name][0] for name in ("HHS", "RTL", "OOHC"))
        share = total / food
        notes = [sectors[name][1] for name in ("HHS", "RTL", "OOHC")]
        if not 0 < share < 0.5:
            outside.append((iso, share))
            continue
        direct[iso] = (share, notes)
    with sqlite3.connect(DATA / "gdd.db") as con:
        income_class = {iso: int(code) for iso, code in con.execute("SELECT iso3, income_class FROM countries")}
    wages = annual_income()
    paired_w = []
    paired_y = []
    for iso, (share, _notes) in direct.items():
        income = wages.get((iso, 2022)) or wages.get((iso, 2021))
        if income and income > 0:
            paired_w.append(share)
            paired_y.append(np.log(income))
    correlation = float(np.corrcoef(paired_y, paired_w)[0, 1]) if len(paired_w) > 5 else float("nan")
    by_class: dict[int, list[float]] = {}
    for iso, (share, _notes) in direct.items():
        by_class.setdefault(income_class.get(iso, 0), []).append(share)
    overall = float(np.median([share for share, _notes in direct.values()])) if direct else float("nan")
    used = {}
    fallbacks = []
    confidence: dict[str, int] = {}
    for iso in countries:
        if iso in direct:
            share, notes = direct[iso]
            used[iso] = share
            def _rank(note: str) -> int:
                text = note.lower()
                if "very low" in text:
                    return 0
                if "low" in text:
                    return 1
                if "medium" in text:
                    return 2
                if "high" in text:
                    return 3
                return 4
            label = min(notes, key=_rank)
            confidence[label] = confidence.get(label, 0) + 1
            continue
        pool = by_class.get(income_class.get(iso, 0)) or []
        share = float(np.median(pool)) if pool else overall
        if not 0 < share < 0.5:
            raise ValueError(f"waste fallback for {iso} is {share}")
        used[iso] = share
        fallbacks.append(iso)
    with (RESULTS / "waste_country.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "w", "source"))
        for iso, share in sorted(used.items()):
            writer.writerow((iso, f"{share:.6g}", "income_group_median" if iso in fallbacks else "unep_2024"))
    print(
        f"waste n={len(direct)} fallbacks={len(fallbacks)} outside={len(outside)} "
        f"corr(log income)={correlation:.3f} confidence={confidence}",
        file=sys.stderr,
    )
    return {"w": used, "fallbacks": fallbacks, "outside": outside, "correlation": correlation, "confidence": confidence, "n_direct": len(direct)}


def _food_denominator(countries, supply_path) -> dict[int, float]:
    """Primary tonnes when the loss share uses Food + Losses as its denominator."""
    from density_model import projection_inputs
    from model_fit import project_loss

    loss = {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "loss_fit.csv")}
    beta = float(loss["beta_food_plus_loss"])
    anchors, _panel, _codes = projection_inputs()
    totals = {}
    path = RESULTS / "supply_sensitivity.csv"
    kept = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            kept = [row for row in csv.DictReader(handle) if row["variant"] != "food_denominator"]
    for scenario in range(1, 6):
        total = 0.0
        used = 0
        for iso in countries:
            row = supply_path.get((iso, scenario, 2100))
            anchor = anchors.get(iso)
            if not row or not anchor or not anchor["loss_food"] or not row["population"]:
                continue
            ell = float(project_loss(float(anchor["loss_food"]), float(row["gdp_pc_ppp_2017"]), anchor["income"], beta))
            if not 0 <= ell < 1:
                continue
            total += million_tonnes(float(row["s_g"]), row["population"]) / (1.0 - ell)
            used += 1
        totals[scenario] = total
        kept.append({
            "variant": "food_denominator", "scenario": str(scenario),
            "retail_mt": f"{total:.6g}", "countries": str(used), "half_life": "",
        })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("variant", "scenario", "retail_mt", "countries", "half_life"))
        writer.writeheader()
        writer.writerows(kept)
    return totals


def assemble_supply():
    """G1 failed. Retail grams per capita are projected directly and multiplied by lambda."""
    from fit_demand import load_history

    _panel, history = load_history(DATA / "panel.csv", DATA / "gdd.db")
    gdd = {row["iso3"]: float(row["protein_g_per_day"]) for row in history if int(row["year"]) == 2018}
    supply_path, mult = {}, {}
    for scenario in range(1, 6):
        for row in _rows(RESULTS / f"supply_projection_ssp{scenario}.csv"):
            supply_path[(row["iso3"], scenario, int(row["year"]))] = row
        for row in _rows(RESULTS / f"multipliers_ssp{scenario}.csv"):
            mult[(row["iso3"], scenario, int(row["year"]))] = row
    countries = [
        iso for iso in gdd
        if all(
            (iso, scenario, 2100) in supply_path
            and (iso, scenario, 2100) in mult
            and supply_path[(iso, scenario, 2100)]["population"]
            and mult[(iso, scenario, 2100)]["loss_share"]
            and mult[(iso, scenario, 2100)].get("animal_share")
            for scenario in range(1, 6)
        )
    ]
    if not countries:
        raise ValueError("branch S has no country with supply, loss and animal share in every SSP")
    waste = load_waste(countries)
    series = {}
    for scenario in range(1, 6):
        series[scenario] = {}
        for year in (2018, *range(2020, 2101, 5)):
            intake = supply = primary = low = high = people = 0.0
            animal = plant = animal_primary = plant_primary = 0.0
            n = 0
            for iso in countries:
                row = supply_path.get((iso, scenario, year))
                loss = mult.get((iso, scenario, year))
                if not row or not loss or not row["population"] or not loss.get("animal_share"):
                    continue
                pop = float(row["population"])
                ell = float(loss["loss_share"])
                share = float(loss["animal_share"])
                mt_in = million_tonnes(gdd[iso], pop)
                mt = million_tonnes(float(row["s_g"]), pop)
                lam = 1.0 / (1.0 - ell)
                intake += mt_in
                supply += mt
                primary += mt * lam
                animal += mt * share
                plant += mt * (1.0 - share)
                animal_primary += mt * share * lam
                plant_primary += mt * (1.0 - share) * lam
                # From 2030 the larger saving also cuts the retail waste share in half.
                # Wasted food is treated as having the average protein content of food.
                if year >= 2030:
                    kept = 1.0 - 0.5 * waste["w"][iso]
                    low += mt * kept / (1.0 - 0.5 * ell)
                    high += mt / (1.0 - 0.5 * ell)
                else:
                    low += mt * lam
                    high += mt * lam
                people += pop
                n += 1
            series[scenario][year] = {
                "intake": intake, "supply": supply, "primary": primary,
                "animal": animal, "plant": plant,
                "animal_primary": animal_primary, "plant_primary": plant_primary,
                "sdg_low": low, "sdg_high": high, "population": people, "n": n,
            }
    sizes = {series[scenario][2100]["n"] for scenario in range(1, 6)}
    if len(sizes) != 1:
        raise ValueError(f"2100 country counts differ by SSP: {sizes}")

    def column(scenario, index):
        values = []
        for iso in countries:
            row = supply_path[(iso, scenario, 2100)]
            loss = mult[(iso, scenario, 2100)]
            values.append((float(row["population"]), float(row["s_g"]), float(loss["loss_share"]))[index])
        return np.array(values, float)

    parts, gaps = {}, {}
    for kind in ("supply", "primary"):
        share, gap = _shapley_supply(
            column(1, 0), column(1, 1), column(1, 2),
            column(3, 0), column(3, 1), column(3, 2), kind,
        )
        if abs(sum(share) - gap) > 0.1:
            raise ValueError(f"Shapley components miss the {kind} gap by {sum(share) - gap:.3f} Mt")
        parts[kind] = share
        gaps[kind] = gap
    # Standard-energy protein has no loss factor. The gap is population, shares and the frozen 2018 level.
    parts["intake"] = [float("nan")] * 4
    gaps["intake"] = series[3][2100]["intake"] - series[1][2100]["intake"]
    factors = ("population", "shares", "supply per capita", "lambda")
    with (RESULTS / "shapley.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("kind", "population", "shares", "grams", "lambda", "gap"))
        for kind in ("supply", "primary"):
            writer.writerow((kind, *[f"{value:.6g}" for value in parts[kind]], f"{gaps[kind]:.6g}"))
    fit_rows = {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "supply_fit.csv")} if (RESULTS / "supply_fit.csv").is_file() else {}
    half = float(fit_rows["half_life"]) if fit_rows.get("half_life") else 25.0
    _food_denominator(countries, supply_path)
    _write(series, {k: parts[k] for k in ("supply", "primary")}, {k: gaps[k] for k in ("supply", "primary")}, half, factors, "Standard-energy protein")
    from narrative_sensitivity import export_numbers
    export_numbers()
    supply_rows = read_supply()
    model = official = 0.0
    for iso in countries:
        pop = fnum(supply_rows.get((iso, 2018), {}), "population")
        protein = fnum(supply_rows.get((iso, 2018), {}), "protein_supply_g")
        row = supply_path.get((iso, 1, 2018))
        if not pop or not protein or not row:
            continue
        model += million_tonnes(float(row["s_g"]), pop)
        official += million_tonnes(protein, pop)
    gap = abs(model - official) / official if official else float("nan")
    if gap > 0.01:
        raise ValueError(f"anchored 2018 supply misses the Food Balance by {gap:.2%}")
    return {
        "branch": "supply",
        "countries": series[1][2100]["n"],
        "half": half,
        "smooth_gap": gap,
        "single_gap": gap,
        "ssp1": series[1][2100],
        "ssp3": series[3][2100],
        "ssp2": series[2][2100],
        "parts": parts,
        "gaps": gaps,
        "series": series,
        "waste": waste,
    }


def assemble():
    branch = (RESULTS / "branch.txt").read_text(encoding="utf-8").strip() if (RESULTS / "branch.txt").is_file() else "intake"
    if branch == "supply":
        return assemble_supply()
    _check_shapley()
    e_ref, rho, k = _e_ref(), _rho(), _k2018()
    shares, _people, _gap = load_shares(DATA / "wcde_v3_age_sex.csv", set(study_isos()))
    density, mult = _paths()
    countries = _countries(density, mult, k, rho)
    if not countries:
        raise ValueError("no country has density, multipliers and energy in every SSP")
    series = world(countries, density, mult, k, rho, e_ref, shares)
    smooth_gap, single_gap = _fbs_check(countries, k, rho, e_ref, shares, density, mult)
    if smooth_gap > 0.01:
        raise ValueError(f"2018 retail supply misses the smoothed Food Balance total by {smooth_gap:.2%}")
    parts, gaps = {}, {}
    state = {scenario: _state(countries, density, mult, k, rho, e_ref, shares, scenario) for scenario in (1, 3)}
    for kind in ("intake", "supply", "primary"):
        n1, a1, pi1, om1, ell1, k1, p1 = state[1]
        n3, a3, pi3, om3, ell3, _k3, _p3 = state[3]
        share, gap = shapley(n1, a1, pi1, om1, ell1, n3, a3, pi3, om3, ell3, k1, p1, kind)
        if abs(sum(share) - gap) > 0.1:
            raise ValueError(f"Shapley components miss the {kind} gap by {sum(share) - gap:.3f} Mt")
        parts[kind] = share
        gaps[kind] = gap
    half = float(_rows(RESULTS / "density_fit.csv")[0] and {row["quantity"]: row["estimate"] for row in _rows(RESULTS / "density_fit.csv")}["half_life"])
    _write(series, parts, gaps, half)
    return {
        "countries": series[1][2100]["n"],
        "half": half,
        "smooth_gap": smooth_gap,
        "single_gap": single_gap,
        "ssp1": series[1][2100],
        "ssp3": series[3][2100],
        "ssp2": series[2][2100],
        "parts": parts,
        "gaps": gaps,
        "series": series,
    }


if __name__ == "__main__":
    result = assemble()
    one, three = result["ssp1"], result["ssp3"]
    print(
        f"n={result['countries']} SSP1 intake {one['intake']:.1f} supply {one['supply']:.1f} primary {one['primary']:.1f}; "
        f"SSP3 intake {three['intake']:.1f} supply {three['supply']:.1f} primary {three['primary']:.1f}"
    )

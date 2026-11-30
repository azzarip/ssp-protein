"""Reference energy intake by age and sex, and the country scale k.

Adults use the Schofield equations at PAL 1.75 and a reference weight of
22 kg/m^2 at 1.70 m (men) or 1.58 m (women). Ages 0-17 use FAO/WHO/UNU 2004
Tables 3.2, 4.2 and 4.3. The profile is then averaged, one year of age at a
time, onto Wittgenstein five-year groups. k_c(t) = ADER_c(t) / sum w e^ref.
Projection holds k at its 2018 value.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from model_data import DATA, GROUPS, RESULTS, fnum, load_shares, read_supply, share_year, study_isos

PAL = 1.75
HEIGHT = {0: 1.70, 1: 1.58}
# Schofield 1985, kcal/day, age bands [lo, hi). Weight is in kg.
SCHOFIELD = {
    0: ((18, 30, 15.057, 692.2), (30, 60, 11.472, 873.1), (60, 200, 11.711, 587.7)),
    1: ((18, 30, 14.818, 486.6), (30, 60, 8.126, 845.6), (60, 200, 9.082, 658.5)),
}


def _children(path: Path) -> tuple[dict, dict]:
    monthly: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    yearly: dict[tuple[int, int], tuple[float, float]] = {}
    sex = {"male": 0, "female": 1}
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 58:
        raise ValueError(f"expected 58 child-reference rows, got {len(rows)}")
    for row in rows:
        code = sex[row["sex"]]
        kcal, weight = float(row["kcal_per_kg"]), float(row["ref_weight_kg"])
        start = int(row["age_from"])
        if "months" in row["source_table"]:
            monthly[code].append((start, kcal, weight))
        elif "years" in row["source_table"]:
            yearly[(code, start)] = (kcal, weight)
        else:
            raise ValueError(f"source has no unit: {row['source_table']}")
    for code in (0, 1):
        monthly[code] = [(kcal, weight) for _start, kcal, weight in sorted(monthly[code])]
        if len(monthly[code]) != 12:
            raise ValueError(f"sex {code} has {len(monthly[code])} infant months")
    # Locks the transcription of the two tables used as anchors.
    if abs(monthly[0][0][0] - 113) > 1e-9 or abs(yearly[(0, 1)][0] - 82.4) > 1e-9:
        raise ValueError("child reference anchors do not match Tables 3.2 and 4.2")
    if abs(yearly[(1, 17)][0] - 44.1) > 1e-9:
        raise ValueError("Table 4.3 age 17 anchor does not match")
    return monthly, yearly


def _bmr(sex: int, age: int) -> float:
    weight = 22.0 * HEIGHT[sex] ** 2
    for lo, hi, slope, intercept in SCHOFIELD[sex]:
        if lo <= age < hi:
            return slope * weight + intercept
    raise ValueError(f"no Schofield band for sex {sex} age {age}")


def _year_kcal(sex: int, age: int, pal: float, monthly, yearly) -> float:
    if age == 0:
        return float(np.mean([kcal * weight for kcal, weight in monthly[sex]]))
    if age < 18:
        kcal, weight = yearly[(sex, age)]
        return kcal * weight
    return pal * _bmr(sex, age)


def profile(pal: float = PAL, path: Path | None = None) -> dict[tuple[str, int], float]:
    """(Wittgenstein group, female) -> reference kcal/day."""
    monthly, yearly = _children(path or DATA / "energy_reference_children.csv")
    out = {}
    for group in GROUPS:
        if group == "100+":
            ages = (100,)
        else:
            lo = int(group.split("--")[0])
            ages = range(lo, lo + 5)
        for sex in (0, 1):
            out[(group, sex)] = float(np.mean([_year_kcal(sex, age, pal, monthly, yearly) for age in ages]))
    _check_profile(out)
    return out


def _check_profile(values: dict[tuple[str, int], float]) -> None:
    prime = [values[(group, 0)] for group in ("20--24", "30--34", "40--44", "50--54")]
    female = [values[(group, 1)] for group in GROUPS if group != "100+" and int(group.split("--")[0]) >= 20]
    if not all(2500 <= value <= 3200 for value in prime):
        raise ValueError(f"prime-age male reference energy outside 2500-3200: {prime}")
    if not all(1900 <= value <= 2500 for value in female):
        raise ValueError(f"adult female reference energy outside 1900-2500: {female}")
    # shortcut: male 60+ at H=1.70, BMI 22, PAL 1.75 is about 2330 kcal, below the 2500 band.
    if not values[("60--64", 0)] < min(prime):
        raise ValueError("60+ male energy should fall below the prime-age groups")


def _dot(share: dict, e_ref: dict) -> float:
    missing = [key for key, weight in share.items() if weight > 0 and key not in e_ref]
    if missing:
        raise KeyError(f"energy profile has no {missing[:4]}")
    return sum(weight * e_ref[key] for key, weight in share.items())


def country_energy(pal: float = PAL) -> dict:
    """Write the profile and k_c(t). Returns the validation numbers."""
    e_ref = profile(pal)
    isos = study_isos()
    shares, people, gap = load_shares(DATA / "wcde_v3_age_sex.csv", set(isos))
    supply = read_supply()
    rows = []
    identity_error = []
    frozen_gap = []
    weights = []

    def k_of(iso: str, year: int) -> tuple[float, float, int] | None:
        ader = fnum(supply.get((iso, year), {}), "ader_kcal")
        share = shares.get((iso, 2, share_year(year)))
        if ader is None or not share or ader <= 0:
            return None
        denom = _dot(share, e_ref)
        if denom <= 0:
            return None
        return ader / denom, denom, share_year(year)

    for iso in isos:
        historical = {year: k_of(iso, year) for year in (2010, 2015, 2018, 2020)}
        anchor = historical.get(2018)
        for year, found in historical.items():
            if found is None:
                continue
            k, denom, used = found
            ader = fnum(supply[(iso, year)], "ader_kcal")
            rows.append((iso, 0, year, k, k * denom, ader, used))
            if year == 2020:
                identity_error.append(abs(k * denom - ader) / ader)
        if anchor is None:
            continue
        k2018 = anchor[0]
        ader2020 = fnum(supply.get((iso, 2020), {}), "ader_kcal")
        share2020 = shares.get((iso, 2, 2020))
        pop = people.get((iso, 2, 2020), 0.0)
        if ader2020 and share2020 and pop:
            projected = k2018 * _dot(share2020, e_ref)
            frozen_gap.append(abs(projected - ader2020) / ader2020)
            weights.append(pop)
        for scenario in range(1, 6):
            for year in range(2020, 2101, 5):
                share = shares.get((iso, scenario, year))
                if not share:
                    continue
                rows.append((iso, scenario, year, k2018, k2018 * _dot(share, e_ref), "", share_year(year) if year == 2018 else year))

    if identity_error and max(identity_error) > 0.01:
        raise ValueError(f"k(2020) * e_ref misses ADER(2020) by {max(identity_error):.3%}")

    # V1. Age structure in 2022 is 0.6 of 2020 and 0.4 of 2025. ADER change is 2010 to 2022.
    pred, actual = [], []
    for iso in isos:
        a2010 = fnum(supply.get((iso, 2010), {}), "ader_kcal")
        a2022 = fnum(supply.get((iso, 2022), {}), "ader_kcal")
        w2010, w2020, w2025 = (shares.get((iso, 2, year)) for year in (2010, 2020, 2025))
        if not a2010 or not a2022 or not w2010 or not w2020 or not w2025:
            continue
        d2010 = _dot(w2010, e_ref)
        d2022 = 0.6 * _dot(w2020, e_ref) + 0.4 * _dot(w2025, e_ref)
        if d2010 <= 0:
            continue
        pred.append(a2010 * (d2022 / d2010 - 1))
        actual.append(a2022 - a2010)
    correlation = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 5 else float("nan")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "energy_profile.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("group", "sex", "e_ref_kcal", "pal"))
        for group in GROUPS:
            for sex, label in ((0, "male"), (1, "female")):
                writer.writerow((group, label, f"{e_ref[(group, sex)]:.6g}", pal))
    with (RESULTS / "energy_country.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "scenario", "year", "k", "mean_e_kcal", "ader_kcal", "share_year"))
        for iso, scenario, year, k, mean_e, ader, used in rows:
            ader_text = "" if ader == "" else f"{float(ader):.6g}"
            writer.writerow((iso, scenario, year, f"{k:.8g}", f"{mean_e:.6g}", ader_text, used))

    frozen = float(np.average(frozen_gap, weights=weights)) if weights else float("nan")
    summary = {
        "male_30": e_ref[("30--34", 0)],
        "female_30": e_ref[("30--34", 1)],
        "male_60": e_ref[("60--64", 0)],
        "ssp_share_gap": gap,
        "identity_max": max(identity_error) if identity_error else float("nan"),
        "frozen_k_mape": frozen,
        "v1_correlation": correlation,
        "v1_n": len(pred),
        "e_ref": e_ref,
        "shares": shares,
    }
    print(
        f"energy male30={summary['male_30']:.0f} female30={summary['female_30']:.0f} "
        f"male60={summary['male_60']:.0f} V1 r={correlation:.3f} n={len(pred)} "
        f"frozen-k MAPE={frozen:.3%} ssp-gap={gap:.4f}",
        file=sys.stderr,
    )
    return summary


def main() -> None:
    if not (RESULTS / "supply_panel.csv").is_file():
        profile()
        print("profile only; supply_panel.csv is missing", file=sys.stderr)
        return
    country_energy()


if __name__ == "__main__":
    main()

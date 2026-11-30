"""Food Balance supply, the official ADER, and the historic splice.

Area codes of 5000 and above are aggregates and are dropped. Item 2901 is the
national calorie and protein total. Items 2941 and 2903 are animal and vegetal
protein. Losses use items 2511-2899 so the aggregates are not double counted.
China is area 41. Area 351 and Taiwan (214) are excluded. Former states are
dropped and are not mapped onto their successors.

ADER is FAOSTAT item 21057 where that country-year exists. The dietary-energy
supply divided by FAO_FS_21010 / 100 is kept only for the remaining rows.
The old Food Balance methodology is used for 1990-2009, scaled by the 2010-2013
overlap ratio of the new series to the old one. Each series has its own ratio.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pycountry

from gdp_per_capita import NAME_TO_STUDY, population_totals, study_iso, wcde_rows
from model_data import DATA, RESULTS, study_isos

FBS = DATA / "FAO" / "FoodBalanceSheets_E_All_Data_(Normalized).csv"
HISTORIC = DATA / "FAO" / "FoodBalanceSheetsHistoric_E_All_Data_(Normalized).csv"
FS = DATA / "FAO" / "Food_Security_Data_E_All_Data_(Normalized).csv"
ADEQUACY = DATA / "FAO_FS_WIDEF.csv"
WCDE = DATA / "wcde_v3_age_sex.csv"
EXCLUDED = {351, 214}
# USSR, Yugoslavia, Czechoslovakia, Serbia and Montenegro, Ethiopia PDR,
# former Sudan, Belgium-Luxembourg. Area codes from the historic area file.
FORMER = {15, 51, 62, 186, 206, 228, 248}
FORMER_NAMES = {
    "Belgium-Luxembourg", "Czechoslovakia", "Ethiopia PDR", "Serbia and Montenegro",
    "Sudan (former)", "USSR", "Yugoslav SFR",
}
LOSS_ELEMENTS = {"5142": 0, "5123": 1, "5301": 2, "671": 3}
OVERLAP = (2010, 2011, 2012, 2013)
COLUMNS = (
    "iso3", "year", "protein_supply_g", "animal_supply_g", "vegetal_supply_g",
    "des_kcal", "loss_protein_t", "domsupply_protein_t", "loss_share", "loss_share_food",
    "food_kg_cap", "ader_kcal", "ader_source", "population", "protein_t", "method",
)
# These five have no 2018 Food Balance row and should return on a neighbour year.
EXPECT_ANCHOR = ("BHR", "BTN", "QAT", "TON", "FSM")


def _iso_m49(m49: str) -> str | None:
    digits = "".join(ch for ch in m49 if ch.isdigit())
    if not digits:
        return None
    found = pycountry.countries.get(numeric=digits.zfill(3))
    return None if found is None else found.alpha_3


def _adequacy(path: Path) -> dict[tuple[str, int], float]:
    out = {}
    conflicts = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        years = [name for name in reader.fieldnames if name.isdigit()]
        for row in reader:
            if row["INDICATOR"] != "FAO_FS_21010" or row["SEX"] != "_Z" or row["AGE"] != "_T":
                continue
            if row["URBANISATION"] != "_T":
                continue
            iso = row["REF_AREA"]
            if len(iso) != 3 or not iso.isalpha():
                continue
            for year in years:
                raw = row[year].strip()
                if not raw:
                    continue
                value = float(raw)
                key = (iso, int(year))
                if key in out and abs(out[key] - value) > 0.51:
                    conflicts += 1
                    continue
                out[key] = value
    if conflicts:
        print(f"adequacy conflicts skipped: {conflicts}", file=sys.stderr)
    return out


def _official_ader(study: set[str], classify) -> dict[tuple[str, int], float]:
    out = {}
    with FS.open(encoding="latin-1", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["Item Code"] != "21057" or row["Element Code"] != "6128":
                continue
            year_text = row["Year"].strip()
            if not year_text.isdigit():
                continue
            try:
                area_code = int(row["Area Code"])
                value = float(row["Value"])
            except (TypeError, ValueError):
                continue
            kind, iso = classify(area_code, row["Area Code (M49)"], row["Area"])
            if kind != "study" or iso not in study or value <= 0:
                continue
            out[(iso, int(year_text))] = value
    return out


def _classify_factory(study: set[str]):
    by_name = study_iso(DATA / "gdd.db")
    cache: dict[int, tuple[str, str | None]] = {}
    owner: dict[str, int] = {}

    def classify(area_code: int, m49: str, name: str) -> tuple[str, str | None]:
        if area_code in cache:
            return cache[area_code]
        if area_code >= 5000:
            kind, iso = "aggregate", None
        elif area_code in EXCLUDED or area_code in FORMER or name in FORMER_NAMES:
            kind, iso = "former" if area_code in FORMER or name in FORMER_NAMES else "excluded", None
        else:
            iso = "CHN" if area_code == 41 else (_iso_m49(m49) or by_name.get(NAME_TO_STUDY.get(name, name)))
            if iso is None:
                kind = "unmatched"
            elif iso not in study or iso == "JPN":
                # Japan is not published in Food Balances (2010-). Do not impute it.
                kind = "outside"
            elif iso in owner and owner[iso] != area_code:
                kind, iso = "duplicate", None
            else:
                kind = "study"
                owner[iso] = area_code
        cache[area_code] = (kind, iso)
        return cache[area_code]

    return classify


def _read_new(classify) -> tuple[dict, dict, list[str], int]:
    national: dict[tuple, dict[str, float]] = {}
    items: dict[tuple, list] = {}
    unmatched: list[str] = []
    listed: set[int] = set()
    seen_rows = 0
    with FBS.open(encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        for row in reader:
            seen_rows += 1
            if seen_rows % 1000000 == 0:
                print(f"  food balances {seen_rows}", file=sys.stderr)
            try:
                area_code = int(row[col["Area Code"]])
                item = int(row[col["Item Code"]])
                element = row[col["Element Code"]]
                year = int(row[col["Year"]])
                value = float(row[col["Value"]])
            except (ValueError, KeyError):
                continue
            kind, iso = classify(area_code, row[col["Area Code (M49)"]], row[col["Area"]])
            if kind != "study":
                if kind != "aggregate" and area_code not in listed:
                    listed.add(area_code)
                    unmatched.append(f"{kind}\t{area_code}\t{row[col['Area Code (M49)']]}\t{row[col['Area']]}")
                continue
            slot = national.setdefault((iso, year), {})
            if item == 2901 and element in ("674", "664", "671"):
                if element in slot and abs(slot[element] - value) > 1e-4 * max(1.0, abs(value)):
                    raise ValueError(f"conflicting {element} for {iso} {year}")
                slot[element] = value
            elif item == 2941 and element == "674":
                slot["674a"] = value
            elif item == 2903 and element == "674":
                slot["674v"] = value
            elif element == "511" and item == 2501:
                slot["511"] = value
            elif 2511 <= item <= 2899 and element in LOSS_ELEMENTS:
                cell = items.setdefault((iso, year, item), [None, None, None, None])
                cell[LOSS_ELEMENTS[element]] = value
    return national, items, unmatched, seen_rows


def _read_historic(classify) -> dict[tuple[str, int], dict[str, float]]:
    """Old-methodology protein, animal, vegetal and dietary energy, 1990-2013."""
    out: dict[tuple[str, int], dict[str, float]] = {}
    seen = 0
    keep_items = {2501, 2901, 2903, 2941}
    with HISTORIC.open(encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        for row in reader:
            seen += 1
            if seen % 2000000 == 0:
                print(f"  historic balances {seen}", file=sys.stderr)
            year_text = row[col["Year"]]
            if year_text < "1990" or year_text > "2013":
                continue
            try:
                item = int(row[col["Item Code"]])
            except ValueError:
                continue
            if item not in keep_items:
                continue
            element = row[col["Element Code"]]
            if element not in ("674", "664", "511"):
                continue
            try:
                area_code = int(row[col["Area Code"]])
                value = float(row[col["Value"]])
                year = int(year_text)
            except ValueError:
                continue
            kind, iso = classify(area_code, row[col["Area Code (M49)"]], row[col["Area"]])
            if kind != "study":
                continue
            slot = out.setdefault((iso, year), {})
            if item == 2901 and element == "674":
                slot["674"] = value
            elif item == 2901 and element == "664":
                slot["664"] = value
            elif item == 2941 and element == "674":
                slot["674a"] = value
            elif item == 2903 and element == "674":
                slot["674v"] = value
            elif item == 2501 and element == "511":
                slot["511"] = value
    print(f"  historic balances {seen} rows, kept {len(out)} country-years", file=sys.stderr)
    return out


def _ratio(new: dict[int, float], old: dict[int, float]) -> tuple[float, int] | None:
    found = []
    for year in OVERLAP:
        left, right = new.get(year), old.get(year)
        if left and right and left > 0 and right > 0:
            found.append(left / right)
    if not found:
        return None
    return float(np.mean(found)), len(found)


def _ader_fields(iso: str, year: int, des, adequacy, official) -> tuple[str, str]:
    off = official.get((iso, year))
    adeq = adequacy.get((iso, year))
    fallback = des / (adeq / 100.0) if des and adeq and adeq > 0 else None
    if off:
        return f"{off:.8g}", "fao_21057"
    if fallback:
        return f"{fallback:.8g}", "des_over_FAO_FS_21010"
    return "", ""


def _world_population(path: Path) -> dict[tuple[int, int], float]:
    """Persons, summed over Wittgenstein countries. The World row is excluded."""
    out: dict[tuple[int, int], float] = {}
    for scenario, area, year, age, sex, value in wcde_rows(path):
        if age != "All" or sex != "Both" or area == "World":
            continue
        key = (int(scenario.removeprefix("SSP")), int(year))
        out[key] = out.get(key, 0.0) + float(value) * 1000.0
    return out


def coverage(countries: list[str]) -> list[dict[str, str]]:
    """Sample share of the Wittgenstein country total, by SSP, in 2020 and 2100."""
    totals = population_totals(WCDE, study_iso(DATA / "gdd.db"))
    world = _world_population(WCDE)
    rows = []
    for scenario in range(1, 6):
        for year in (2020, 2100):
            sample = 0.0
            missing = []
            for iso in countries:
                people = totals.get((iso, scenario, year))
                if people is None:
                    missing.append(iso)
                else:
                    sample += people
            base = world.get((scenario, year), 0.0)
            if base <= 0:
                raise ValueError(f"Wittgenstein world population is empty for SSP{scenario} {year}")
            rows.append({
                "scenario": str(scenario),
                "year": str(year),
                "countries": str(len(countries) - len(missing)),
                "missing": " ".join(missing),
                "sample_population": f"{sample:.8g}",
                "world_population": f"{base:.8g}",
                "share": f"{sample / base:.6g}",
            })
    return rows


def _nearest_anchor(years: set[int]) -> int | None:
    """Closest year to 2018 inside 2017-2020. A tie uses the earlier year."""
    window = [year for year in years if 2017 <= year <= 2020]
    if not window:
        return None
    return min(window, key=lambda year: (abs(year - 2018), year))


def _aggregate(national, items, historic, adequacy, official, study, unmatched, seen_rows) -> dict:
    by_cy: dict[tuple, list] = {}
    for (iso, year, _item), values in items.items():
        by_cy.setdefault((iso, year), []).append(values)

    by_iso_new: dict[str, dict[str, dict[int, float]]] = {}
    for (iso, year), nat in national.items():
        bucket = by_iso_new.setdefault(iso, {})
        for key in ("674", "674a", "674v", "664"):
            if key in nat and nat[key] > 0:
                bucket.setdefault(key, {})[year] = nat[key]
    by_iso_old: dict[str, dict[str, dict[int, float]]] = {}
    for (iso, year), nat in historic.items():
        bucket = by_iso_old.setdefault(iso, {})
        for key in ("674", "674a", "674v", "664"):
            if key in nat and nat[key] > 0:
                bucket.setdefault(key, {})[year] = nat[key]

    ratios = []
    outside = []
    animal_gaps = []
    for (iso, year), nat in national.items():
        if all(key in nat for key in ("674", "674a", "674v")) and nat["674"] > 0:
            animal_gaps.append(abs(nat["674a"] + nat["674v"] - nat["674"]) / nat["674"])
    animal_ok = float(np.mean(np.array(animal_gaps) <= 0.01)) if animal_gaps else float("nan")

    dropped_loss = total_loss = 0.0
    rows = []
    bad_ell = []
    tonne_ratios = []
    gap_values = []
    fallback_rows = official_rows = 0
    for (iso, year), nat in sorted(national.items()):
        if "674" not in nat:
            continue
        num = den = den_food = food_1000 = 0.0
        for food, loss, dom, prot in by_cy.get((iso, year), []):
            if food is not None and food >= 0:
                food_1000 += food
            loss_value = 0.0 if loss is None or loss < 0 else loss
            total_loss += loss_value
            if food is None or food <= 0 or prot is None or prot < 0 or dom is None or dom < 0:
                dropped_loss += loss_value
                continue
            quantity = prot / food
            num += loss_value * quantity
            den += dom * quantity
            den_food += (food + loss_value) * quantity
        loss_share = None if den <= 0 else num / den
        loss_food = None if den_food <= 0 else num / den_food
        if loss_share is not None and not 0 <= loss_share <= 0.5:
            bad_ell.append((iso, year, loss_share))
        pop = nat["511"] * 1000 if "511" in nat else None
        protein_t = nat.get("671")
        if protein_t and pop and nat["674"] > 0:
            implied = nat["674"] * pop * 365 / 1e6
            if implied > 0:
                tonne_ratios.append(protein_t / implied)
        des = nat.get("664")
        ader, source = _ader_fields(iso, year, des, adequacy, official)
        if source == "fao_21057":
            official_rows += 1
            adeq = adequacy.get((iso, year))
            if des and adeq and adeq > 0:
                fallback = des / (adeq / 100.0)
                gap_values.append(abs(float(ader) - fallback) / float(ader))
        elif source == "des_over_FAO_FS_21010":
            fallback_rows += 1
        food_kg = food_1000 * 1e6 / pop if pop and food_1000 > 0 else None
        rows.append({
            "iso3": iso, "year": str(year),
            "protein_supply_g": f"{nat['674']:.8g}",
            "animal_supply_g": "" if "674a" not in nat else f"{nat['674a']:.8g}",
            "vegetal_supply_g": "" if "674v" not in nat else f"{nat['674v']:.8g}",
            "des_kcal": "" if des is None else f"{des:.8g}",
            "loss_protein_t": "" if loss_share is None else f"{num:.8g}",
            "domsupply_protein_t": "" if loss_share is None else f"{den:.8g}",
            "loss_share": "" if loss_share is None else f"{loss_share:.8g}",
            "loss_share_food": "" if loss_food is None else f"{loss_food:.8g}",
            "food_kg_cap": "" if food_kg is None else f"{food_kg:.8g}",
            "ader_kcal": ader,
            "ader_source": source,
            "population": "" if pop is None else f"{pop:.8g}",
            "protein_t": "" if protein_t is None else f"{protein_t:.8g}",
            "method": "new",
        })

    ratio_rows = []
    historic_rows = 0
    for iso in sorted(set(by_iso_new) | set(by_iso_old)):
        new_s = by_iso_new.get(iso, {})
        old_s = by_iso_old.get(iso, {})
        protein = _ratio(new_s.get("674", {}), old_s.get("674", {}))
        animal = _ratio(new_s.get("674a", {}), old_s.get("674a", {}))
        vegetal = _ratio(new_s.get("674v", {}), old_s.get("674v", {}))
        des_r = _ratio(new_s.get("664", {}), old_s.get("664", {}))
        ratio_rows.append((iso, protein, animal, vegetal, des_r))
        if protein is None:
            continue
        scale, _n = protein
        ratios.append(scale)
        if not 0.85 <= scale <= 1.15:
            outside.append((iso, scale))
        animal_scale = None if animal is None else animal[0]
        vegetal_scale = None if vegetal is None else vegetal[0]
        des_scale = None if des_r is None else des_r[0]
        for year, value in sorted(old_s.get("674", {}).items()):
            if not 1990 <= year <= 2009:
                continue
            nat = historic.get((iso, year), {})
            pop = nat["511"] * 1000 if "511" in nat else None
            des = nat.get("664")
            spliced_des = None if des is None or des_scale is None else des * des_scale
            ader, source = _ader_fields(iso, year, spliced_des, adequacy, official)
            animal_g = nat.get("674a")
            vegetal_g = nat.get("674v")
            rows.append({
                "iso3": iso, "year": str(year),
                "protein_supply_g": f"{value * scale:.8g}",
                "animal_supply_g": "" if animal_g is None or animal_scale is None else f"{animal_g * animal_scale:.8g}",
                "vegetal_supply_g": "" if vegetal_g is None or vegetal_scale is None else f"{vegetal_g * vegetal_scale:.8g}",
                "des_kcal": "" if spliced_des is None else f"{spliced_des:.8g}",
                "loss_protein_t": "", "domsupply_protein_t": "", "loss_share": "", "loss_share_food": "",
                "food_kg_cap": "",
                "ader_kcal": ader, "ader_source": source,
                "population": "" if pop is None else f"{pop:.8g}",
                "protein_t": "",
                "method": "old_spliced",
            })
            historic_rows += 1

    years_for = {}
    protein_for = {}
    for row in rows:
        if row["method"] != "new" or not row["protein_supply_g"]:
            continue
        years_for.setdefault(row["iso3"], set()).add(int(row["year"]))
        protein_for[(row["iso3"], int(row["year"]))] = row
    anchors = []
    for iso, years in sorted(years_for.items()):
        year = _nearest_anchor(years)
        if year is None:
            continue
        row = protein_for[(iso, year)]
        anchors.append({
            "iso3": iso, "anchor_year": str(year),
            "protein_supply_g": row["protein_supply_g"],
            "animal_supply_g": row["animal_supply_g"],
            "vegetal_supply_g": row["vegetal_supply_g"],
            "des_kcal": row["des_kcal"],
            "population": row["population"],
            "loss_share": row["loss_share"],
            "loss_share_food": row["loss_share_food"],
        })
    anchor_isos = [row["iso3"] for row in anchors]
    shifted = [row for row in anchors if row["anchor_year"] != "2018"]
    missing_expected = [iso for iso in EXPECT_ANCHOR if iso not in anchor_isos]
    if "JPN" in anchor_isos:
        raise ValueError("Japan was imputed from Food Balances")
    if missing_expected:
        raise ValueError(f"anchor-year rule did not recover {', '.join(missing_expected)}")

    covered = {row["iso3"] for row in rows if row["year"] == "2018" and row["method"] == "new"}
    missing = sorted(study - covered - {"JPN"})
    weight = protein = 0.0
    for row in rows:
        if row["year"] == "2018" and row["method"] == "new" and row["population"] and row["protein_supply_g"]:
            people = float(row["population"])
            weight += people
            protein += people * float(row["protein_supply_g"])
    mean = protein / weight if weight else float("nan")
    present_ell = [float(row["loss_share"]) for row in rows if row["loss_share"]]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "supply_panel.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with (RESULTS / "splice_ratios.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iso3", "r_protein", "n_protein", "r_animal", "n_animal", "r_vegetal", "n_vegetal", "r_des", "n_des"))
        for iso, protein_r, animal_r, vegetal_r, des_r in ratio_rows:
            cells = [iso]
            for found in (protein_r, animal_r, vegetal_r, des_r):
                if found is None:
                    cells.extend(("", ""))
                else:
                    cells.extend((f"{found[0]:.6g}", found[1]))
            writer.writerow(cells)
    with (RESULTS / "anchors.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(anchors[0]))
        writer.writeheader()
        writer.writerows(anchors)
    covered_rows = coverage(anchor_isos)
    with (RESULTS / "coverage.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(covered_rows[0]))
        writer.writeheader()
        writer.writerows(covered_rows)
    with (RESULTS / "fbs_unmatched.txt").open("w", encoding="utf-8") as handle:
        handle.write("kind\tarea_code\tm49\tarea\n")
        handle.write("\n".join(sorted(set(unmatched))))
        handle.write("\nmissing_2018\t" + (", ".join(missing) if missing else "none") + "\n")
        handle.write("anchor_not_2018\t" + ", ".join(f"{row['iso3']}:{row['anchor_year']}" for row in shifted) + "\n")
        if outside:
            handle.write("splice_outside\t" + ", ".join(f"{iso}:{scale:.3f}" for iso, scale in sorted(outside)) + "\n")
    if not 75 <= mean <= 90:
        raise ValueError(f"2018 population-weighted protein supply is {mean:.2f} g/cap/day")
    if bad_ell:
        sample = ", ".join(f"{iso} {year} {share:.3f}" for iso, year, share in bad_ell[:8])
        raise ValueError(f"{len(bad_ell)} loss shares outside [0, 0.5]: {sample}")
    if animal_gaps and animal_ok < 0.95:
        raise ValueError(f"animal plus vegetal matches total protein within 1% on only {animal_ok:.1%} of rows")
    gap_median = float(np.median(gap_values)) if gap_values else float("nan")
    ratio_median = float(np.median(ratios)) if ratios else float("nan")
    ratio_p05 = float(np.quantile(ratios, 0.05)) if ratios else float("nan")
    ratio_p95 = float(np.quantile(ratios, 0.95)) if ratios else float("nan")
    summary = {
        "rows": seen_rows,
        "supply_rows": len(rows),
        "historic_rows": historic_rows,
        "countries_2018": len(covered),
        "anchors": len(anchors),
        "anchor_shifted": [(row["iso3"], int(row["anchor_year"])) for row in shifted],
        "missing_2018": missing,
        "world_protein_g": mean,
        "loss_tonnage_dropped": dropped_loss / total_loss if total_loss else float("nan"),
        "protein_tonne_ratio_median": float(np.median(tonne_ratios)) if tonne_ratios else float("nan"),
        "ader_official_rows": official_rows,
        "ader_fallback_rows": fallback_rows,
        "ader_gap_median": gap_median,
        "ader_gap_n": len(gap_values),
        "splice_n": len(ratios),
        "splice_median": ratio_median,
        "splice_p05": ratio_p05,
        "splice_p95": ratio_p95,
        "splice_outside": outside,
        "animal_match_share": animal_ok,
        "animal_match_n": len(animal_gaps),
        "coverage": covered_rows,
    }
    with (RESULTS / "build_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantity", "value"))
        for key in (
            "supply_rows", "historic_rows", "countries_2018", "anchors", "world_protein_g",
            "ader_official_rows", "ader_fallback_rows", "ader_gap_median", "ader_gap_n",
            "splice_n", "splice_median", "splice_p05", "splice_p95", "animal_match_share", "animal_match_n",
        ):
            writer.writerow((key, summary[key]))
    print(
        f"supply countries 2018={len(covered)} anchors={len(anchors)} shifted={len(shifted)} "
        f"world protein={mean:.2f} g historic={historic_rows} "
        f"ADER official={official_rows} fallback={fallback_rows} gap={gap_median:.4%} "
        f"splice median={ratio_median:.3f} p05={ratio_p05:.3f} p95={ratio_p95:.3f} "
        f"outside={len(outside)} animal-match={animal_ok:.3f}",
        file=sys.stderr,
    )
    for row in covered_rows:
        if row["year"] in ("2020", "2100") and row["scenario"] in ("1", "3"):
            print(
                f"  coverage SSP{row['scenario']} {row['year']}: {row['countries']} countries, share {float(row['share']):.3%}",
                file=sys.stderr,
            )
    return summary


def build(panel: Path | None = None) -> dict:
    study = set(study_isos(panel))
    classify = _classify_factory(study)
    national, items, unmatched, seen_rows = _read_new(classify)
    historic = _read_historic(classify)
    official = _official_ader(study, classify)
    return _aggregate(national, items, historic, _adequacy(ADEQUACY), official, study, unmatched, seen_rows)


def main() -> None:
    build()


if __name__ == "__main__":
    main()

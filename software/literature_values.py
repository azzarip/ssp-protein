"""Published comparison values. Only numbers copied from a table or page are stored.

The script converts tonnes and million tonnes of protein to million tonnes.
It does not convert kilograms of meat, kilocalories or exajoules into protein.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notes" / "literature_values.csv"
CONVERTED = ROOT / "notes" / "literature_converted.csv"
COLUMNS = ("source", "scenario", "year", "quantity", "unit", "value", "page_or_table")

# value is the published figure. year is blank when the source does not state one.
ROWS = [
    ("Henchion et al. 2017", "baseline availability", "", "protein availability", "million tonnes", "202.352", "Table 1"),
    ("Henchion et al. 2017", "added population at developing-world 2009-2011 intake", "", "protein availability", "tonnes/year", "263802000", "Table 1"),
    ("Henchion et al. 2017", "added population at world 2009-2011 intake", "", "protein availability", "tonnes/year", "267160000", "Table 1"),
    ("Henchion et al. 2017", "added population at developed-world 2009-2011 intake", "", "protein availability", "tonnes/year", "286468500", "Table 1"),
    ("Henchion et al. 2017", "entire population at current maximum", "", "protein availability", "tonnes/year", "360912000", "Table 1"),
    ("Henchion et al. 2017", "entire population at sedentary-adult requirement", "", "protein availability", "tonnes/year", "175200000", "Table 1"),
    ("Henchion et al. 2017", "added population at developing-world 2009-2011 intake", "", "protein availability", "g/capita/day", "76", "Table 1"),
    ("Henchion et al. 2017", "added population at world 2009-2011 intake", "", "protein availability", "g/capita/day", "80", "Table 1"),
    ("Henchion et al. 2017", "added population at developed-world 2009-2011 intake", "", "protein availability", "g/capita/day", "103", "Table 1"),
    ("Henchion et al. 2017", "entire population at sedentary-adult requirement", "", "protein availability", "g/capita/day", "50", "Table 1"),
    ("Bodirsky et al. 2020", "historical", "1965", "food demand", "EJ", "12", "Fig. 4"),
    ("Bodirsky et al. 2020", "historical", "2010", "food demand", "EJ", "30", "Fig. 4"),
    ("Bodirsky et al. 2020", "SSP range", "2050", "food demand", "EJ", "45", "Fig. 4"),
    ("Bodirsky et al. 2020", "SSP range", "2100", "food demand", "EJ", "48", "Fig. 4"),
    ("Bodirsky et al. 2020", "SSP range", "2010", "animal-source calorie share", "share of calories", "0.18", "Fig. 4A"),
    ("Bodirsky et al. 2020", "SSP range", "2050", "animal-source calorie share", "share of calories", "0.24", "Fig. 4A"),
    ("Alexandratos and Bruinsma 2012", "world", "2005/2007", "meat, carcass weight", "kg/person/year", "39", "Table 2.5"),
    ("Alexandratos and Bruinsma 2012", "world", "2030", "meat, carcass weight", "kg/person/year", "45", "Table 2.5"),
    ("Alexandratos and Bruinsma 2012", "world", "2050", "meat, carcass weight", "kg/person/year", "49", "Table 2.5"),
    ("Alexandratos and Bruinsma 2012", "world", "2005/2007", "total food", "kcal/person/day", "2772", "Table 2.5"),
    ("Alexandratos and Bruinsma 2012", "world", "2050", "total food", "kcal/person/day", "3070", "Table 2.5"),
    ("Alexandratos and Bruinsma 2012", "", "", "protein supply", "", "", ""),
    ("Springmann et al. 2018", "", "", "protein supply", "", "", ""),
    ("Bodirsky et al. 2020", "", "", "protein supply", "", "", ""),
]


def _convert(unit: str, value: str) -> tuple[str, str]:
    if not value or not unit:
        return "", ""
    number = float(value)
    if unit == "tonnes/year":
        return f"{number / 1e6:.6g}", "Mt/year"
    if unit == "million tonnes":
        return f"{number:.6g}", "Mt/year"
    if unit == "g/capita/day":
        return f"{number:.6g}", "g/capita/day"
    return "", ""


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(ROWS)
    with CONVERTED.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((*COLUMNS, "converted_value", "converted_unit"))
        for row in ROWS:
            record = dict(zip(COLUMNS, row))
            converted, unit = _convert(record["unit"], record["value"])
            writer.writerow((*row, converted, unit))
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()

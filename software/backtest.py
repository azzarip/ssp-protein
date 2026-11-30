"""Out-of-sample test of the demand equation against three baselines.

Every model is fitted on the waves up to 2010 and predicts 2015 and 2018 for
the same rows. Anchored models start from each country's last training wave.

    frozen                     intake at the last training wave
    country_trend              a straight line in year, per country
    engel_constant_elasticity  pooled log D = a + e log Y
    time_interaction           pooled D = (a1 + b1 t) log Y + a2 + b2 t, the
                               formula the five SSPs used before
    anchored_linear            anchored, within slope, no knot
    anchored_plateau           the projection model; knot chosen on training

Bias is predicted minus observed, in grams per person per day.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from fit_demand import anchored_prediction, estimate_plateau, history_arrays, load_history, within

LAST_TRAINING_YEAR = 2010
BACKTEST_COLUMNS = ("model", "region", "n", "rmse_g_per_day", "bias_g_per_day")


def _last_training(year, values, country):
    last: dict[str, tuple[int, float]] = {}
    for c, yr, v in zip(country, year, values):
        if c not in last or yr > last[c][0]:
            last[c] = (int(yr), float(v))
    return {c: v for c, (_yr, v) in last.items()}


def _country_trend(year, y, country, test_year, test_country):
    lines = {}
    for c in np.unique(country):
        keep = country == c
        if keep.sum() > 1:
            lines[c] = np.polyfit(year[keep], y[keep], 1)
        else:
            lines[c] = np.array([0.0, y[keep][0]])
    return np.array([np.polyval(lines[c], yr) for c, yr in zip(test_country, test_year)])


def _pooled(design_train, y_train, design_test):
    beta, *_ = np.linalg.lstsq(design_train, y_train, rcond=None)
    return design_test @ beta


def predictions(train, test) -> dict[str, np.ndarray]:
    year, log_y, y, country, _region = train
    t_year, t_log_y, _t_y, t_country, _t_region = test

    last_protein = _last_training(year, y, country)
    last_log_y = _last_training(year, log_y, country)
    anchor_protein = np.array([last_protein[c] for c in t_country])
    anchor_log_y = np.array([last_log_y[c] for c in t_country])

    plateau_fit = estimate_plateau(log_y, y, country, year)
    (linear_slope,), _se, _sse = within([log_y], y, country)
    linear_fit = plateau_fit._replace(knot=np.inf, slope=float(linear_slope))

    t, t_t = year - 1990.0, t_year - 1990.0
    interaction = lambda ly, tt: np.column_stack([np.ones_like(tt), ly, tt, tt * ly])

    return {
        "frozen": anchor_protein,
        "country_trend": _country_trend(year, y, country, t_year, t_country),
        "engel_constant_elasticity": np.exp(
            _pooled(np.column_stack([np.ones_like(log_y), log_y]), np.log(y),
                    np.column_stack([np.ones_like(t_log_y), t_log_y]))
        ),
        "time_interaction": _pooled(interaction(log_y, t), y, interaction(t_log_y, t_t)),
        "anchored_linear": anchored_prediction(linear_fit, t_log_y, anchor_protein, anchor_log_y)[0],
        "anchored_plateau": anchored_prediction(plateau_fit, t_log_y, anchor_protein, anchor_log_y)[0],
    }


def score(predicted: dict[str, np.ndarray], observed: np.ndarray, region: np.ndarray) -> list[tuple]:
    rows = []
    for model, hat in predicted.items():
        error = hat - observed
        for name in ("all", *sorted(set(region.tolist()))):
            keep = np.ones_like(observed, bool) if name == "all" else region == name
            e = error[keep]
            rows.append((model, name, int(e.size), float(np.sqrt(np.mean(e**2))), float(np.mean(e))))
    return rows


def backtest(panel: Path, db_path: Path) -> list[tuple]:
    _rows, history = load_history(panel, db_path)
    year, log_y, y, country, region = history_arrays(history)
    is_train = year <= LAST_TRAINING_YEAR
    trained = set(country[is_train].tolist())
    is_test = ~is_train & np.isin(country, list(trained))
    split = lambda keep: (year[keep], log_y[keep], y[keep], country[keep], region[keep])
    predicted = predictions(split(is_train), split(is_test))
    return score(predicted, y[is_test], region[is_test])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path, help="panel.csv from build_panel.py")
    parser.add_argument("db", type=Path, help="gdd.db, for the region of each country")
    parser.add_argument("-o", "--out", type=Path, required=True, help="backtest.csv")
    args = parser.parse_args(argv)
    for path in (args.panel, args.db):
        if not path.is_file():
            parser.error(f"not found: {path}")

    rows = backtest(args.panel, args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(BACKTEST_COLUMNS)
        writer.writerows(
            (model, region, n, f"{rmse:.6g}", f"{bias:.6g}") for model, region, n, rmse, bias in rows
        )
    for model, region, n, rmse, bias in rows:
        if region == "all":
            print(f"{model:27s} n={n} rmse={rmse:6.2f} bias={bias:6.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()

"""Run the supply build, the gates and the projection.

``--from chain`` starts at the multipliers. ``--from identity`` only assembles
tonnes from the saved projections. ``--draws N`` runs the country bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import sys

from build_supply import build
from density_model import fit_branch_s, fit_composition, fit_density
from energy import country_energy
from model_data import NEW, RESULTS
from model_fit import self_check
from protein_identity import assemble
from supply_chain import fit_chain


def _read_kv(path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["quantity"]: row["estimate"] if "estimate" in row else row["value"] for row in csv.DictReader(handle)}


def _summary(energy, density, branch, chain, totals, composition, boot) -> None:
    lines = ["Run log."]
    density_fit = _read_kv(RESULTS / "density_fit.csv")
    if density is None and density_fit.get("g1_share_below_1"):
        lines.append(
            f"G1 fail. Share of countries with protein omega below 1: {float(density_fit['g1_share_below_1']):.3f}. "
            f"Population-weighted median omega: {float(density_fit['g1_weighted_median_omega']):.3f}."
        )
        if density_fit.get("g1_share_below_1_upperci"):
            lines.append(
                f"G1 bounds. Share below 1 at the GDD upper CI: {float(density_fit['g1_share_below_1_upperci']):.3f}. "
                f"At the lower CI: {float(density_fit['g1_share_below_1_lowerci']):.3f}."
            )
    if density is not None:
        g1 = density["g1"]
        lines.append(
            f"G1 {'pass' if g1['pass'] else 'fail'}. Share of countries with protein omega below 1: {g1['below']:.3f}. "
            f"Population-weighted median omega: {g1['median']:.3f}. n={g1['n']}."
        )
        if "below_upper" in g1:
            lines.append(
                f"G1 bounds. Share below 1 at the GDD upper CI: {g1['below_upper']:.3f}. "
                f"At the lower CI: {g1['below_lower']:.3f}."
            )
    build_kv = {}
    path = RESULTS / "build_summary.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            build_kv = {row["quantity"]: row["value"] for row in csv.DictReader(handle)}
    if build_kv:
        lines.append(
            f"ADER: official FAO item 21057 on {build_kv.get('ader_official_rows', '')} rows; "
            f"fallback DES / (FAO_FS_21010 / 100) on {build_kv.get('ader_fallback_rows', '')} rows. "
            f"Median absolute percent gap where both exist: {float(build_kv['ader_gap_median']):.4%} "
            f"on {build_kv.get('ader_gap_n', '')} country-years."
        )
        lines.append(
            f"Splice ratio r_c, new/old protein over 2010-2013: median {float(build_kv['splice_median']):.3f}, "
            f"5th percentile {float(build_kv['splice_p05']):.3f}, 95th {float(build_kv['splice_p95']):.3f}, "
            f"n={build_kv.get('splice_n', '')}."
        )
        lines.append(
            f"Animal plus vegetal matches total protein within 1 percent on "
            f"{float(build_kv['animal_match_share']):.1%} of {build_kv.get('animal_match_n', '')} new-methodology rows."
        )
    if energy is not None:
        lines.append(
            f"V1 correlation of the age-structure prediction with the FAO ADER change, 2010 to 2022: "
            f"{energy['v1_correlation']:.3f} on {energy['v1_n']} countries."
        )
    supply_fit = _read_kv(RESULTS / "supply_fit.csv")
    if branch is None and supply_fit:
        lines.append(
            f"G2 supply half-life {supply_fit.get('half_life', '')} years; "
            f"grid winner {supply_fit.get('grid_half_life', '')}; "
            f"assumed {supply_fit.get('half_life_assumed', '')}."
        )
        lines.append(
            f"G3 supply Mundlak p {supply_fit.get('cre_p_delta', supply_fit.get('p_delta', ''))}. "
            f"S infinity {supply_fit.get('s_inf', '')}. "
            f"Highest observed {supply_fit.get('max_observed', '')} "
            f"({supply_fit.get('max_observed_iso', '')} {supply_fit.get('max_observed_year', '')})."
        )
    if branch is not None:
        choice = branch["choice"]
        curve = branch["curve"]
        lines.append(
            f"G2 supply half-life {choice.half_life:g} years"
            + ("; boundary on the grid, so the main run uses 25 years as an assumption" if choice.assumed else "; interior, and that value is the main run")
            + f". Grid winner {branch['grid_half']}. Mean out-of-sample RMSE {choice.rmse:.3f}."
        )
        lines.append(
            f"G3 supply Mundlak delta {curve.delta:.3f}, two-sided normal p {curve.p_delta:.3f}. "
            + ("Fixed effects, with S infinity held at the 2018 high-income mean "
               f"{branch['high_income_s']:.1f}." if branch["g3"] else
               "Delta is not significant at 5 percent, so the correlated-random-effects curve is the main curve.")
        )
        lines.append(
            f"S infinity {branch['main'].level_inf:.1f} g/capita/day. Highest observed country-year "
            f"{branch['max_observed']:.1f} ({branch['max_iso']} {branch['max_year']})."
        )
        lines.append(f"Projection countries: {len(branch['countries'])}.")
    if composition is not None:
        fitted = composition["fit"]
        gdd = composition["gdd"]
        lines.append(
            f"Food Balance protein energy share floor {fitted.level0:.3f}, ceiling {fitted.level_inf:.3f}. "
            f"GDD pi star floor {gdd.get('pi0', '')}, ceiling {gdd.get('pi_inf', '')}."
        )
    if chain is not None:
        lines.append(
            f"Loss beta {chain['beta']:.3f} (se {chain['se_beta']:.3f}). "
            f"Animal-share beta {chain['beta_animal']:.3f} (se {chain['se_animal']:.3f}). Sign not imposed."
        )
    if totals is not None:
        one, three = totals["ssp1"], totals["ssp3"]
        lines.append(
            f"2100 SSP1 retail {one['supply']:.1f}, primary {one['primary']:.1f}, animal {one.get('animal', float('nan')):.1f}, "
            f"plant {one.get('plant', float('nan')):.1f}. SDG primary {one['sdg_low']:.1f} to {one['sdg_high']:.1f}."
        )
        lines.append(
            f"2100 SSP3 retail {three['supply']:.1f}, primary {three['primary']:.1f}, animal {three.get('animal', float('nan')):.1f}, "
            f"plant {three.get('plant', float('nan')):.1f}. SDG primary {three['sdg_low']:.1f} to {three['sdg_high']:.1f}."
        )
        if totals.get("parts"):
            labels = ("population", "shares", "grams per capita", "lambda")
            share = totals["parts"].get("supply")
            if share is not None:
                text = ", ".join(f"{name} {value:.1f}" for name, value in zip(labels, share))
                lines.append(f"Shapley of the SSP3-SSP1 retail gap ({totals['gaps']['supply']:.1f} Mt): {text}.")
        waste = totals.get("waste")
        if waste:
            lines.append(
                f"Waste share correlation with log income {waste['correlation']:.3f}. "
                f"Direct estimates {waste['n_direct']}. Fallbacks {len(waste['fallbacks'])}. "
                f"Confidence {waste['confidence']}."
            )
            lines.append(
                "SDG assumption: wasted food has the average protein content of food. "
                "Waste is produce-heavy, so the larger retail saving overstates the protein saving."
            )
    coverage = RESULTS / "coverage.csv"
    if coverage.is_file():
        with coverage.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["scenario"] in ("1", "3"):
                    lines.append(
                        f"Coverage SSP{row['scenario']} {row['year']}: {row['countries']} countries, "
                        f"{float(row['share']):.1%} of the Wittgenstein country total."
                    )
    draws_path = NEW / "si" / "data" / "model_bootstrap_draws.csv"
    if boot is None and draws_path.is_file():
        with draws_path.open(encoding="utf-8", newline="") as handle:
            drawn = list(csv.DictReader(handle))
        counts: dict[str, int] = {}
        for row in drawn:
            counts[row["half_life"]] = counts.get(row["half_life"], 0) + 1
        lines.append(
            f"Bootstrap {len(drawn)} draws, seed 20261116. Half-life counts {counts}. "
            "Intervals are parameter uncertainty conditional on the model."
        )
    elif boot is None:
        lines.append("Bootstrap not run.")
    elif boot.get("stopped"):
        lines.append(
            f"Bootstrap stopped before {boot['draws']} draws. Time per draw {boot['seconds_per_draw']:.1f} s, "
            f"which would exceed 3 hours."
        )
    else:
        lines.append(
            f"Bootstrap {boot['n']} draws, seed 20261116. Failures {boot['failures']}. "
            f"Half-life counts {boot['counts']}. Intervals are parameter uncertainty conditional on the model."
        )
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", default="supply", choices=("supply", "energy", "density", "chain", "identity"))
    parser.add_argument("--draws", type=int, default=0, help="Country-bootstrap draws. 0 leaves the bootstrap off.")
    args = parser.parse_args(argv)
    if args.draws < 0:
        raise SystemExit("--draws must be zero or positive")
    if args.start == "supply" or not (RESULTS / "supply_panel.csv").is_file():
        build()
    self_check()
    energy = density = branch = chain = composition = totals = boot = None
    if args.start in ("supply", "energy", "density"):
        energy = country_energy()
        density = fit_density(energy["e_ref"], energy["shares"])
        if density["g1"]["pass"]:
            _summary(energy, density, None, None, None, None, None)
            print("G1 passed. Stopping so the branch can be confirmed before any projection.", file=sys.stderr)
            return density
        branch = fit_branch_s()
        composition = fit_composition()
    if args.start in ("supply", "energy", "density", "chain"):
        chain = fit_chain()
    totals = assemble()
    if args.draws:
        from model_bootstrap import bootstrap
        boot = bootstrap(args.draws)
        if not boot.get("stopped"):
            totals = assemble()
    _summary(energy, density, branch, chain, totals, composition, boot)
    if (RESULTS / "supply_projection_ssp1.csv").is_file() and (RESULTS / "shapley.csv").is_file():
        from model_figures import main as figures
        figures()
    return totals


if __name__ == "__main__":
    main()

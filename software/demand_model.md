# Demand model and back-test

Notes for the documentation of `fit_demand.py` and `backtest.py`. Written on 6 November 2026, when the per-SSP equations were replaced.

## Running

From the project root:

```
python software/fit_demand.py dataset/panel.csv dataset/gdd.db -o results
python software/backtest.py dataset/panel.csv dataset/gdd.db -o results/backtest.csv
```

`panel.csv` comes from `build_panel.py`. `gdd.db` is read only for the `countries` table, which gives each country its region. Both scripts need `numpy`. Both take a few seconds.

## What changed

The old `fit_demand.py` gave each SSP its own equation:

| SSP | Old formula | Old sample |
|---|---|---|
| 1 | saturating in time, `(w1 + w2 t/(t + w3)) log Y + alpha` | world |
| 2 | linear in time, `(alpha1 + beta1 t) log Y + alpha2 + beta2 t`, regional random intercept | world |
| 3 | linear in time | one fit per region |
| 4 | saturating in time | one fit per region |
| 5 | linear in time | world |

Those fits failed when run out to 2100. The saturating `w3` hit its bound or had a standard error several times the estimate. The linear slopes crossed zero or went strongly negative. The SAARC saturating parameters were not separately identified. `notes/stuck.md` has the details.

An exploratory check on the 1990–2018 history (1,160 rows, 171 countries) showed why:

- The log-income slope is about 7 g/day per log-point however it is estimated: pooled 7.06, between-country 6.95, within-country 6.90. The data contain no time path of the slope for a time-varying coefficient to find.
- 64% of the intake variance is between countries. A pooled equation without country levels leaves an RMSE near 20 g/day.
- Within countries, the slope is about 9.6 below $15,000 and roughly flat above. The saturation is in income, not in time.
- Median 2100 log income in four of the SSPs is at or past the highest income in the sample. A slope that keeps rising there is an extrapolation.

The old code, `MixedLM`, `curve_fit`, and the per-region fits are gone. The `statsmodels` and `scipy` imports went with them.

## The equation

One equation for all five SSPs. The scenarios differ only through their GDP and population paths.

```
D_c(year) = D_c(2018) + b * (g(log Y_c(year)) - g(log Y_c(2018)))
g(x)      = min(x, k)
```

- `D` is protein intake, grams per person per day (GDD national median).
- `Y` is GDP per capita, 2017 international dollars, PPP. `log` is natural.
- `D_c(2018)` is the country's observed 2018 intake. All 171 countries have one.
- `b` is the income slope below the knot `k`. Above the knot, income has no effect.

There is no time term.

## Estimation (`fit_demand.py`)

**Slope.** `within()` estimates `b` with country fixed effects, removed by subtracting each country's mean. Countries observed once contribute nothing. Standard errors are clustered by country:

```
V = c * (X'X)^-1 [ sum over countries of X_g' e_g e_g' X_g ] (X'X)^-1
c = G/(G-1) * (N-1)/(N-K)
```

`G` is the number of countries, `N` the number of rows, and `K` the number of regressors, not counting the absorbed country effects.

**Knot.** `estimate_plateau()` tries every knot on `KNOT_GRID`, from $5,000 to $40,000 in $1,000 steps, and keeps the one with the smallest residual sum of squares. The full profile goes to `knot_profile.csv`. If the chosen knot sits on the edge of the grid, the script prints a warning to stderr.

**Diagnostics.** These are reported next to `b` but not used in the projection:

- `slope_above_knot_free`: the knot model refitted with `min(log Y, k)` and `max(log Y - k, 0)` as separate regressors. The second coefficient is the slope above the knot. If it is near zero, the plateau is supported.
- `slope_below_knot_year_fe`: `b` with year dummies added, which removes any trend common to all countries.
- `rmse_within_no_knot_g_per_day`: within RMSE of the plain linear model, to compare with the knot model.

**Projection.** `anchored_prediction()` applies the equation to every panel row, in every scenario and every year. Rows before 2018 are therefore back-casts from the 2018 anchor, not in-sample fitted values. `income_coefficient` is `b` where log income is below the knot and 0 at or above it.

Million tonnes = g/person/day × population × 365 / 10^12. The column is blank where the panel has no population; Wittgenstein is five-yearly, so 2018 is one such year.

## Self-checks in `fit_demand.py`

Each run fails loudly if any of these fails:

- `_check_shared_history`: historical income and protein are identical across the five SSP copies in the panel.
- `_check_known_curve`: simulated data with 60 countries, seven waves, country effects, knot $15,000 and slope 9. The estimator must recover the knot exactly and the slope to within 1e-6.
- `_finite`: every estimate and standard error is finite.
- `_anchors`: every country with history has a 2018 intake.
- `_check_projections`: every income coefficient equals `b` or 0, every 2018 projection equals the observed 2018 intake, and every SSP has the same number of countries in 2100.

## Outputs

| File | Contents |
|---|---|
| `results/fit.csv` | Same columns as before (`scenario, formula, region, parameter, estimate, std_error`). `scenario` is `all`, `formula` is `anchored_plateau`, `region` is `world`. Parameters: knot, slope, the three diagnostics, `n`, `countries`, within RMSE. |
| `results/knot_profile.csv` | Knot in dollars and the residual sum of squares at that knot. |
| `results/ssp1.csv` … `ssp5.csv` | Same columns as before: `iso3, region, scenario, year, gdp_pc_ppp_2017, population, protein_g_per_day, protein_hat_g_per_day, income_coefficient, demand_million_tonnes`. |

The function `_arrays` was renamed `history_arrays` so `backtest.py` can import it. `load_history` was split out of `fit_scenarios` for the same reason.

## Back-test (`backtest.py`)

Every model is fitted on the waves up to 2010 and predicts the 2015 and 2018 waves. The test rows are the same for every model: the 2015 and 2018 observations of countries with at least one training wave. That is 340 rows from 170 countries. The one country with no wave before 2015 is left out. Anchored models start from each country's last training wave, which is 2010 for every test country.

| Model | What it predicts |
|---|---|
| `frozen` | Intake at the last training wave. |
| `country_trend` | Straight line in year, fitted per country. Countries with one training wave stay flat. |
| `engel_constant_elasticity` | Pooled `log D = a + e log Y`, transformed back with `exp`, with no retransformation correction. |
| `time_interaction` | Pooled `(a1 + b1 t) log Y + a2 + b2 t`, with `t` = year − 1990. This is the old SSP2, SSP3, and SSP5 formula. |
| `anchored_linear` | Anchored, within slope, no knot. |
| `anchored_plateau` | The projection model. The knot is chosen again on the training data only. |

`results/backtest.csv` has `model, region, n, rmse_g_per_day, bias_g_per_day` for each model, overall (`all`) and for each region. Bias is predicted minus observed.

## Results at the time of writing

Fit on the full history:

| Quantity | Value |
|---|---|
| Knot | $13,000 |
| Slope below the knot | 9.93 g/day per log-point (SE 2.16) |
| Slope above the knot, left free | -2.01 (SE 4.22) |
| Slope below the knot, with year fixed effects | 6.83 (SE 2.49) |
| Within RMSE, with knot and without | 12.93 and 13.00 g/day |

The knot profile is flat. Knots from about $9,000 to $19,000 fit almost equally well.

Back-test, all regions:

| Model | RMSE g/day | Bias g/day |
|---|---|---|
| frozen | 6.06 | 1.38 |
| anchored_plateau | 6.47 | 2.26 |
| anchored_linear | 6.51 | 2.37 |
| country_trend | 14.11 | 4.63 |
| engel_constant_elasticity | 20.95 | -2.75 |
| time_interaction | 21.11 | 4.04 |

Frozen intake has the lowest RMSE in every region; high-income countries are a tie. The anchored models are close behind. All pooled models are far worse.

## Known limits and open items

- Knot uncertainty is not yet propagated. The planned bootstrap resamples countries and chooses the knot again in every draw.
- Anchoring carries any error in the 2018 GDD estimate through to 2100.
- The plateau is supported by the data, but it is still a functional-form choice beyond the observed income range.
- The back-test window is eight years. Over that window, income adds nothing to persistence.
- Urbanisation and education are not in the equation. They are the candidates if predictors are added (Gate C, branch C3a).

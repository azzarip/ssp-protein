# Protein demand model: specification and agent task list

This file is the brief for the agent that will rebuild the projection model behind `new/main_new.tex`. Read it top to bottom before writing any code. Each task lists its inputs, steps, outputs and acceptance checks. Gates G1-G3 decide which branch to follow. Record every gate decision in `new/MODEL_DECISIONS.md`, one line each, with the number that drove it.

---

## 0. Why the model changes

1. **The dependent variable is energy-adjusted.** Every Global Dietary Database (GDD) 2018 estimate is standardised to a fixed age-specific energy intake ([GDD datafiles page](https://gdd.nutrition.tufts.edu/available-gdd-2018-estimates-datafiles)):

   | GDD age | Standard energy (kcal/day) |
   | --- | --- |
   | 0-0.9 | 700 |
   | 1-1.9 | 1,000 |
   | 2-5 | 1,300 |
   | 6-10 | 1,700 |
   | 11-74 | 2,000 |
   | 75+ | 1,700 |

   `total_proteins` in `dataset/gdd.db` is therefore protein **density** (diet composition at a fixed energy intake), not absolute intake. Population times that number is not total protein. The age-sex column built by `software/age_structure.py` mostly reproduces these energy standards. It does not measure intake differences by age and sex.

2. **The imposed knot is not identified.** The Hansen bootstrap gives p = 0.15. Year dummies cut the slope from 9.02 to 6.32. Frozen 2018 intake beats the model in the back-test.

3. **The intake-to-supply bridge is a flat 1.33.** It comes from Bodirsky et al. 2020 (`\revSupplyFactor` in `software/revision_analysis.py`, line 689). It is not protein-specific and does not vary by country.

4. **The food-loss model in `test/food-loss-mathematical-model-specification.md` is not adopted.**
   - Its development dummy is fixed and cannot follow SSP income.
   - Its linear trend in (year - 2000) is the drift the paper rejects for an 82-year projection.
   - It fits a Gaussian model to bounded percentages.
   - It does not control for data-collection method.

   Do not implement it. Its one usable message, that losses differ by stage and income, is carried by the loss multiplier in Section 2.4.

---

## 1. Data inventory

### 1.1 Already in the workspace (read only, never modify)

| File | Content used |
| --- | --- |
| `dataset/gdd.db` | `total_proteins`: columns `iso3, age, female, urban, edu, year, median, upperci_95, lowerci_95`. National aggregate is `age = female = urban = edu = 999`. Strata exist for every age-sex cell at `urban = edu = 999`. `countries`: `iso3, name, income_class, region`. |
| `dataset/panel.csv` | `iso3, scenario, year, gdp_pc_ppp_2017, population, protein_g_per_day, income_source`. Historical waves 1990-2018 and SSP years 2020-2100. Built by `software/build_panel.py`. |
| `dataset/wcde_v3_age_sex.csv` | Wittgenstein v3 population by SSP, five-year age group and sex. Read it with `wcde_rows()` in `software/gdp_per_capita.py`. |
| `dataset/gdp_ppp_2017int_full.csv` | World Bank GDP per capita, 2017 PPP, 1990-2022. |
| `dataset/gdp_oecd_envgrowth2025.csv`, `dataset/gdp_pc_oecd.csv` | OECD ENV-Growth 2025 and the spliced SSP income paths. |

### 1.2 Downloaded on 16 Nov 2026

| File | Content and filters |
| --- | --- |
| `dataset/FAO/FoodBalanceSheets_E_All_Data_(Normalized).csv` | FAOSTAT Food Balances, 2010-2023, 213 areas. **Encoding latin-1.** Columns: `Area Code, Area Code (M49), Area, Item Code, Item, Element Code, Element, Year, Unit, Value, Flag`. Elements used: `5142` Food (1000 t), `5123` Losses (1000 t), `5301` Domestic supply quantity (1000 t), `671` Protein supply quantity (t), `674` Protein supply quantity (g/capita/day), `664` Food supply (kcal/capita/day), `511` Population (1000). |
| `dataset/FAO/FoodBalanceSheets_E_AreaCodes.csv` | Area Code to M49. |
| `dataset/FAO_FS_WIDEF.csv` | World Bank Data360 extract of the FAO Suite of Food Security Indicators, wide by year (2002-2025). It has `FAO_FS_21010` (average dietary energy supply adequacy, %, 3-year average) and `FAO_FS_21013`/`FAO_FS_21014` (protein supply, total and animal, 3-year average). **It does not contain the Average Dietary Energy Requirement (ADER).** |

Food Balance rules the agent must apply:

- **Aggregates.** Area codes of 5000 and above are regional aggregates; drop them. Item codes 2901-2961 are item aggregates. Use item `2901` (Grand Total) only for national protein and kcal supply. Use individual items (2511-2899) for losses, to avoid double counting.
- **China.** Use area code `41` ("China; mainland", M49 156) for `CHN`. Drop `351` ("China", M49 159). Hong Kong (96) and Macao (128) map to their own ISO codes. Taiwan (214) is excluded from the study sample.
- **M49 to ISO3.** For countries, M49 equals the ISO 3166-1 numeric code. Use `dataset/m49_iso3.csv` if the user supplies it, otherwise `pycountry`. Print every Food Balance area that fails to match a study country.

### 1.3 Still to download (user)

- [ ] **ADER, required.** FAOSTAT, Suite of Food Security Indicators (domain FS), item `21057` "Average dietary energy requirement (kcal/cap/day)", all countries, 2000-2025. Bulk file `Food_Security_Data_E_All_Data_(Normalized).csv`, saved to `dataset/FAO/`. API alternative: `https://fenixservices.fao.org/faostat/api/v1/en/data/FS?item=21057&output_type=csv`.
  - *Fallback if unavailable:* ADER = DES / (adequacy / 100), where DES is Food Balance element 664, item 2901, and adequacy is `FAO_FS_21010`. Adequacy is a rounded integer 3-year average, so ADER precision is about 0.5%. Log the use of the fallback in `MODEL_DECISIONS.md`.
- [ ] **Optional: FAOSTAT Food Balances (Historic), 1961-2013** (`FoodBalanceSheetsHistoric_E_All_Data_(Normalized).csv`). This extends the waste multiplier to GDD waves 1990-2005. The methodology breaks at 2010, so add a dummy for old versus new methodology.
- [ ] **Optional: UNEP Food Waste Index Report 2024**, country annex table (household, food service and retail kg/capita/year, with confidence level). Save to `dataset/unep_fwi_2024.csv`. It is used only to bound the SDG 12.3 scenario.
- [ ] **Optional: FAO Food Loss and Waste database export** (`dataset/FAO/flw.csv`). Used only to validate the stage split of losses. It is never an estimation input.
- **Not needed:** World Bank health expenditure. The k-means typology is not used.

---

## 2. Model specification

Notation:

| Symbol | Meaning |
| --- | --- |
| c | country |
| a | age group |
| x | sex |
| s | SSP |
| t | year |
| N | population |
| w | population share |
| Y | GDP per capita (2017 PPP) |

All logs are natural.

### 2.1 Identity

$$
P^{\text{intake}}_s(t) = \frac{365}{10^{12}} \sum_c N_{cs}(t)\, I_{cs}(t), \qquad
I_{cs}(t) = \sum_{a,x} w_{caxs}(t)\, E_{cax}\, \rho_{cax}(t)
$$

$$
P^{\text{supply}}_s(t) = \frac{365}{10^{12}} \sum_c N_{cs}(t)\, I_{cs}(t)\, \omega_{cs}(t), \qquad
P^{\text{primary}}_s(t) = \frac{365}{10^{12}} \sum_c N_{cs}(t)\, I_{cs}(t)\, \omega_{cs}(t)\, \lambda_{cs}(t)
$$

| Factor | Meaning | Driver |
| --- | --- | --- |
| E | energy intake, kcal/person/day | age-sex structure, body size |
| ρ | protein density, g protein per kcal | income (nutrition transition) |
| ω | retail supply divided by intake (waste, inedible parts, misreporting) | income |
| λ | primary supply divided by retail supply (pre-retail losses) | income |

### 2.2 Energy intake E

$$
E_{cax} = k_c\, e^{\text{ref}}_{ax}, \qquad
k_c = \frac{\text{ADER}_c(2018)}{\sum_{a,x} w_{cax}(2018)\, e^{\text{ref}}_{ax}}
$$

- **Adults** (FAO/WHO/UNU 2004): e^ref = PAL × BMR, with PAL = 1.75. BMR comes from the Schofield equations in kcal/day, with W in kg:

  | Age | Males | Females |
  | --- | --- | --- |
  | 18-29.9 | 15.057 W + 692.2 | 14.818 W + 486.6 |
  | 30-59.9 | 11.472 W + 873.1 | 8.126 W + 845.6 |
  | 60+ | 11.711 W + 587.7 | 9.082 W + 658.5 |

  Reference weight W = 22 × H², with H = 1.70 m for males and 1.58 m for females. The country scale k_c absorbs level differences in body size.

- **Ages 0-17.** Transcribe the energy requirements per kg and the reference median weights from FAO/WHO/UNU (2004), *Human energy requirements*, FNRTS 1 (infant and child/adolescent tables), into `dataset/energy_reference_children.csv`. Columns: `age_from, age_to, sex, kcal_per_kg, ref_weight_kg, source_table`. Record the table numbers. Do not guess values. If the report is not available, stop and ask the user.

- **Aggregation.** Aggregate the profile to Wittgenstein five-year groups. Weight the GDD under-five cells as `age_structure.py` does: 1, 1, 3.

- **Historical years** (for ω): compute k_c(t) from ADER_c(t).

- **Projection:** k_c is held at its 2018 value, and only w_caxs(t) changes.

### 2.3 Protein density ρ

**Construction.** Divide each GDD stratum by its standard energy:

$$
\rho_{cax}(t) = \frac{\text{GDD}_{cax}(t)}{E^{\text{std}}_a}
$$

The agent must list the distinct `age` values in `total_proteins` and map each to its standard energy from Section 0. The expected mapping by group midpoint is 0.5 to 700, 1.5 to 1,000, 3.5 to 1,300, 7.5 to 1,700, 12.5-72.5 to 2,000, and 77.5 and above to 1,700. Verify it against the GDD documentation and log any deviation.

The national protein energy share (fraction of energy) is energy-weighted:

$$
\pi_c(t) = 4 \cdot \frac{\sum_{a,x} w_{cax}(t)\, \rho_{cax}(t)\, e^{\text{ref}}_{ax}}{\sum_{a,x} w_{cax}(t)\, e^{\text{ref}}_{ax}}
$$

Use Wittgenstein shares for the wave year if the file contains it. Otherwise use 2020 shares, and log that choice.

**Long-run target.** A bounded log-logistic curve in income:

$$
\pi^*(Y) = \pi_0 + \frac{\pi_\infty - \pi_0}{1 + (Y_h / Y)^{\gamma}}, \qquad 0 \le \pi_0 < \pi_\infty \le 0.35,\ \gamma > 0
$$

**Estimation of the long-run curve (correlated random effects).** Nonlinear least squares on the pooled GDD waves 1990-2018:

$$
\pi_{ct} = \pi^*(Y_{ct}) + \delta\,(\overline{\log Y}_c - \overline{\log Y}) + u_c + e_{ct}
$$

- Standard errors are clustered by country.
- δ is the Mundlak term. Testing δ = 0 is Gate G3.
- Report the profile of the residual sum of squares over π∞.

**Partial adjustment** (projection and back-test):

$$
\pi_c(t) = \pi_c(t-\Delta) + \left(1 - e^{-\kappa\Delta}\right)\left[\pi^*(Y_c(t)) + \mu_c - \pi_c(t-\Delta)\right]
$$

- **Country offset.** μ_c = π_c(t0) − π*(Y_c(t0)), measured at the anchor year t0. The anchor is 2018 for projection and the last training wave in the back-test. Anchoring this way puts the gap at zero in t0.
- **Nesting.** κ = 0 is frozen intake. κ going to infinity is the static anchored curve.
- **Choosing κ.** Do not estimate κ by in-sample least squares with fitted country effects: regression to the mean biases it upward. Choose κ out of sample instead. On the back-test origins 2000, 2005 and 2010, refit π* on training waves only. Anchor μ_c at the last training wave. Score root-mean-square error on later waves over a half-life grid {0, 5, 10, 25, 50, 100, ∞} years, where κ = ln 2 / half-life. This is Gate G2.
- **Sensitivity on the offset.** μ_c can decay with a half-life of 25 or 50 years, which lets countries converge to the cross-country curve.

**Projection of strata:**

$$
\rho_{cax}(t) = \rho_{cax}(2018) \cdot \frac{\pi_c(t)}{\pi_c(2018)}
$$

Time steps follow the panel (five years). Use Y from `panel.csv` for each SSP.

### 2.4 Waste multiplier ω and loss multiplier λ

**Waste multiplier.**

$$
\omega_{ct} = \frac{S^{\text{FBS}}_{ct}}{I_{ct}}
$$

- S^FBS is Food Balance protein supply (element 674, item 2901), averaged over t−1..t+1 where available.
- I is absolute intake from Section 2.1, built with k_c(t).
- Estimation years: GDD waves 2010, 2015 and 2018, plus 1990-2005 if the Historic file is supplied.
- Form: an additive version of Bodirsky et al. 2020, Eq. 6, fitted by nonlinear least squares with country-clustered errors:

$$
\omega_{ct} = 1 + \varepsilon\,\frac{Y_{ct}}{\zeta + Y_{ct}} + u_c + e_{ct}
$$

- Projection, anchored at 2018:

$$
\omega_c(t) = \omega_c(2018) + \varepsilon\left[\frac{Y_c(t)}{\zeta + Y_c(t)} - \frac{Y_c(2018)}{\zeta + Y_c(2018)}\right]
$$

ω is a supply requirement per unit of reported intake. Do not call it "waste" in the manuscript without the qualifier.

**Loss multiplier (pre-retail).**

- Protein factor per item: q_i = element 671 (t) / (element 5142 × 1000), using individual items only. Drop items with Food = 0, and report the share of loss tonnage dropped.
- Protein-weighted loss share:

$$
\ell_{ct} = \frac{\sum_i \text{Losses}_{cit}\, q_i}{\sum_i \text{DomesticSupply}_{cit}\, q_i}, \qquad \lambda_{ct} = \frac{1}{1 - \ell_{ct}}
$$

  As a sensitivity, use the denominator Food + Losses.
- Model: a fractional logit with a Mundlak term, estimated by Bernoulli quasi-maximum likelihood (Papke and Wooldridge 1996) on annual data 2010-2023, with country-clustered sandwich errors:

$$
\text{logit}\,\ell_{ct} = \alpha + \beta \log Y_{ct} + \delta_\ell\,\overline{\log Y}_c + e_{ct}
$$

- Projection: logit ℓ_c(t) = logit ℓ_c(2018) + β (log Y_c(t) − log Y_c(2018)).

### 2.5 Scenarios and decomposition

- **Main:** the five SSPs, using the G1-G3 outcomes.
- **SDG 12.3 (illustrative), from 2030 onward:**
  - Upper bound on savings: ω_SDG = 1 + 0.5 (ω − 1) and ℓ_SDG = 0.5 ℓ.
  - Lower bound: ω unchanged and ℓ_SDG = 0.5 ℓ.
  - If the UNEP file is supplied, report the UNEP waste share next to the bounds.
- **Shapley decomposition** of the SSP3 − SSP1 gap in 2100, separately for intake, supply and primary tonnes. Six factors: population size, country shares, age-sex mix, density π, waste multiplier ω and loss multiplier λ. Compute exactly over the 2^6 subsets.
- **Sensitivities** (rows in one SI table): PAL 1.55 and 1.95; GDD standard energies as the e^ref profile; μ decay with a 25- or 50-year half-life; κ half-lives 10, 25 and 50 years plus 0 and ∞; the old imposed plateau re-expressed as a density curve; a GDD 95% interval draw.

### 2.6 Uncertainty

Run a country bootstrap with 1,000 draws and `SEED = 20261116`. In each draw, refit π*, re-select κ on the back-test grid, and refit ω and ℓ on the same resampled countries. Report the point estimate, bootstrap median and 5th-95th percentiles. Compute pathway differences within draws (paired), as `revision_analysis.py` does now. Label intervals as "parameter uncertainty conditional on the model".

---

## 3. Tasks

```mermaid
flowchart TD
  T1[T1 build_supply] --> T2[T2 energy]
  T2 --> T3{T3 Gate G1}
  T3 -->|pass| T4[T4 density_model]
  T3 -->|fail| BS[Branch S supply-anchored]
  T4 --> T5[T5 supply_chain]
  BS --> T5
  T5 --> T6[T6 protein_identity]
  T6 --> T7[T7 SI outputs]
  T7 --> T8[T8 manuscript]
  T8 --> T9[T9 final checks]
```

### Conventions for all tasks

- **Code style.** Python 3 in `software/`, in the same style as `fit_demand.py`: `pathlib`, `NamedTuple`, and `_check_*` functions that raise on failure. numpy is the default; `scipy.optimize` is allowed for nonlinear least squares and quasi-maximum likelihood. No statsmodels.
- **Data.** Never write to `dataset/`. Intermediate files go to `results/model/`.
- **Numbers.** Every number that appears in the manuscript is written as a `\newcommand` to `new/si/model_numbers.tex`, with the header `% Written by software/protein_identity.py. Do not edit by hand.`, using `put()`/`f1()`/`f2()` helpers like `revision_analysis.py`. Never type a result into a `.tex` file.
- **Log.** Write a run log to `new/model_summary.txt`, in the same style as `new/revision_summary.txt`.
- **Reuse.** Use `study_iso`, `NAME_TO_STUDY` and `wcde_rows` from `gdp_per_capita.py`. Use `national_protein` from `read_protein.py`. Use `history_arrays`, `load_history` and the clustered sandwich in `within()` from `fit_demand.py`. Copy the back-test split logic from `backtest.py`.

### T1. `software/build_supply.py`

- **Inputs:** Food Balances, area codes, ADER (or the fallback), `panel.csv`.
- **Steps:**
  - Filter the Food Balances by the rules in 1.2 and map areas to ISO3.
  - Build national rows by country and year: protein supply (g/cap/day), DES (kcal/cap/day), protein-weighted losses and domestic supply, ℓ, and ADER.
- **Outputs:**
  - `results/model/supply_panel.csv` with columns `iso3, year, protein_supply_g, des_kcal, loss_protein_t, domsupply_protein_t, loss_share, ader_kcal, ader_source`.
  - `results/model/fbs_unmatched.txt`.
- **Checks:**
  - The 174 study countries are covered for 2018, or the missing ones are listed.
  - World population-weighted protein supply in 2018 lies between 75 and 90 g/cap/day.
  - ℓ lies in [0, 0.5] for every row.
  - No aggregate items or areas are included.

### T2. `software/energy.py`

- **Inputs:** `dataset/energy_reference_children.csv`, Schofield equations, Wittgenstein file, ADER.
- **Steps:**
  - Build e^ref by Wittgenstein age group and sex.
  - Compute k_c(t) for 2010, 2015 and 2018, and the projected mean E for each country, SSP and year.
- **Outputs:** `results/model/energy_profile.csv` and `results/model/energy_country.csv`.
- **Checks and validation:**
  - Adult male e^ref is between 2,500 and 3,200 kcal, and adult female between 1,900 and 2,500.
  - Mean projected E in 2020 reproduces ADER(2020) within 1%.
  - **V1:** the change in ADER predicted by age structure alone between 2010 and 2022 correlates positively with FAO's own ADER change. Report the correlation.

### T3. Energy reconciliation: Gate G1 (go/no-go, run before any model fitting)

- **Steps:**
  - Compute ω_c(2018) = S^FBS / I for every country.
  - As a sanity check, compute energy-unit ω_E = DES / ADER and compare it with the protein ω.
- **Output:** `results/model/g1_reconciliation.csv` (`iso3, I_g, S_g, omega, omega_E`).
- **Gate G1:**
  - **Pass:** at most 10% of countries have ω < 1 and the population-weighted median ω is above 1. Continue to T4.
  - **Fail:** go to **Branch S**. Model retail protein supply per capita from the Food Balances directly, with the same anchored saturating partial-adjustment form as Section 2.3, applied to S^FBS in g/cap/day. Fit it on annual 2010-2023 data, plus the Historic file if supplied. Then:
    - Primary demand is supply × λ.
    - GDD-based results are reported only as "protein at standard energy" (density × standard energy × population) and labelled as such.
    - The G1 diagnostic itself (the share of countries where GDD-implied intake exceeds supply) is reported in the SI as a finding about energy under-reporting in dietary surveys.
- **Expected risk.** Rough arithmetic: world GDD intake of 63.9 g at a mean standard energy of about 1,850 kcal gives a density of about 0.0345 g/kcal (13.8% of energy). Multiplied by a world ADER of about 2,350 kcal, that is about 81 g/day, close to the Food Balance supply of about 81-83 g/day. So ω may sit near 1 and G1 may fail. Run T3 first, report the result to the user, and wait for confirmation before T4.

### T4. `software/density_model.py`

- **Steps:**
  - Construct π_ct for all waves.
  - Fit π* with the Mundlak term. Run the back-test grid over κ (origins 2000, 2005, 2010), with frozen intake and the old anchored plateau (re-expressed as density) as comparators.
- **Gate G2:**
  - If the best out-of-sample κ is interior, it becomes the main value.
  - If the best is κ = 0 or ∞, the main run uses a 25-year half-life, labelled an assumption. The 10- and 50-year half-lives are the range, and κ = 0 and ∞ are reported as bounds.
- **Gate G3:**
  - If the Mundlak δ is significant at 5% (two-sided Wald, clustered), refit π* with country fixed effects. π∞ is then fixed at the 2018 population-weighted high-income mean of π, because within-country data do not identify it. That becomes the main curve, and the correlated-random-effects curve becomes a sensitivity.
  - Otherwise the correlated-random-effects curve is the main curve.
- **Outputs:** `results/model/density_fit.csv`, `results/model/density_backtest.csv` and `results/model/density_projection_ssp{1..5}.csv`.
- **Checks:**
  - A simulated panel with a known curve and κ is recovered, as in `fit_demand._check_known_curve`.
  - Every projected π lies in [π0, 0.35].

### T5. `software/supply_chain.py`

- **Steps:** Fit ω (Section 2.4, skipped in Branch S) and ℓ, then project both for every SSP.
- **Outputs:** `results/model/omega_fit.csv`, `results/model/loss_fit.csv` and `results/model/multipliers_ssp{1..5}.csv`.
- **Checks:**
  - Projected ω lies in [0.8, 2.5].
  - Projected ℓ lies in (0, 0.5).
  - The sign of β (loss falling with income) is reported, not imposed.
  - **V2:** compare the 2018 stage split implied by the FAO Food Loss and Waste export, if supplied, with ℓ by income tercile. This is descriptive only.

### T6. `software/protein_identity.py`

- **Steps:**
  - Combine T2, T4 and T5 into intake, supply and primary tonnes for each SSP and year, 2020-2100.
  - Run the bootstrap (2.6), the SDG 12.3 bounds and the six-factor Shapley split.
  - Write all `\newcommand`s.
- **Outputs:**
  - `new/si/model_numbers.tex`.
  - `new/si/tables/model_demand2100.tex`, `model_decomp.tex`, `model_sensitivity.tex` and `model_backtest.tex`.
  - `new/si/data/model_bootstrap_draws.csv`.
  - `new/model_summary.txt`.
- **Checks:**
  - 2018 retail supply in tonnes, summed over the sample, equals the Food Balance total within 1%. This holds by construction in the main branch.
  - Shapley components sum to the gap within 0.1 Mt.
  - Every SSP has the same countries in 2100.

### T7. SI outputs (`software/si_analysis.py` or a new `software/si_model.py`)

Produce the following, then add the matching sections to `new/SI.tex`:

- **Figures:** the energy profile; π against log Y with the fitted π* and the high-income cloud; the back-test RMSE against half-life; the distribution of ω and λ against income; bootstrap densities.
- **SI sections:**
  - "Energy adjustment and energy intake"
  - "Protein density model"
  - "Supply and loss multipliers"
  - "Gate outcomes" (copied from `MODEL_DECISIONS.md`)
  - "Sensitivity"

### T8. Manuscript edits in `new/main_new.tex`

Add `\input{si/model_numbers.tex}` after the existing `\input` lines. Write connected paragraphs; avoid strings of short defensive sentences (REVIEW.md, minor point 5). Section by section:

- **Title.** LOCKED: "Dietary Protein Availability to 2100 under the Five Shared Socioeconomic Pathways". Never change it without explicit permission from the user (see `.cursor/rules/title-lock.mdc`).
- **Abstract.** At most 200 words. Give intake, supply and primary totals for SSP1 and SSP3 in 2100 and the SDG 12.3 range. Drop the $13,000 and Hansen sentences.
- **`sec:intro`.** One sentence placing the paper relative to Bodirsky et al. 2020 (energy-based, ω form) and Baykoca and Yılmaz 2025 (losses by stage and development level).
- **`sec:current`.** State the GDD energy adjustment explicitly and define density and protein energy share. Report 2018 world intake in both standard-energy and absolute terms.
- **`subsec:data`.** Add FAOSTAT Food Balances and ADER. State the coverage and the matching rules (China mainland, aggregates).
- **`subsec:equation`.** Replace with the identity, the energy equation, the density curve, partial adjustment, and the ω and λ equations (numbered). State estimators, standard errors and n for each.
- **`subsec:projection`.** Replace the age-sex paragraph; the age-sex effect is now built into E and ρ. Keep the posterior mean versus median sentence.
- **`subsec:uncertainty`, `subsec:backtest`, `subsec:decomposition`.** Update to Sections 2.5-2.6 and the κ grid.
- **Results.**
  - Replace `tab:demand2100` with intake, supply and primary rows plus the SDG 12.3 bounds, keeping the frozen row.
  - Extend `tab:decomp` to six factors.
  - Keep `tab:forms` as density forms, including the old plateau.
  - Update `tab:backtest` with the κ grid.
  - Keep `tab:pop2100` and `tab:region2100`, recomputed.
- **`sec:discussion`.** Replace the `\revSupplyFactor` paragraph with the estimated multipliers. Add one paragraph on why the stage-and-commodity loss model of Baykoca and Yılmaz is not used for projection (fixed dummy, linear trend). Add one paragraph on UNEP 2024 finding similar household waste across income groups. Compare with Bodirsky et al. 2020 directly in energy units. Mention the G1 outcome either way.
- **Spotlight, conclusion.** Update the numbers through macros. Remove "about a third above intake" if ω contradicts it.
- **Data and code availability.** Add FAOSTAT (FBS, FS item 21057) and the new scripts.
- **Bibliography (`new/sn-bibliography.bib`).** Add FAO/WHO/UNU 2004 *Human energy requirements*; Schofield 1985 (*Hum. Nutr. Clin. Nutr.* 39C Suppl 1); FAOSTAT Food Balances; FAOSTAT Suite of Food Security Indicators; UNEP *Food Waste Index Report 2024*; FAO *SOFA 2019*; Baykoca and Yılmaz 2025 (*Sci. Rep.*, doi:10.1038/s41598-025-13156-3; take volume and article number from the DOI); Papke and Wooldridge 1996 (*J. Appl. Econ.* 11:619-632); Mundlak 1978 (*Econometrica* 46:69-85); Shorrocks 2013 (*J. Econ. Inequal.* 11:99-126). Cite the GDD energy adjustment with the existing `miller2021global`/`miller2022global` keys.
- **Remove** macros and sentences that no longer apply (imposed knot as main result, `\revSupplyFactor`, the old age-sex column). Keep `revision_numbers.tex` only for macros still cited.

### T9. Final checks

- `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` on `main_new.tex` and `SI.tex`, with no undefined references, citations or macros.
- Search the `.tex` files for digits followed by `~\g` or "Mt" that are not macros. Each must be justified or converted to a macro.
- The abstract is at most 200 words; every table fits on one page; every reported test states its name, n, tail and p-value.
- `new/MODEL_DECISIONS.md` has one line per gate (G1, G2, G3), plus the ADER source and any mapping deviations.
- Report to the user:
  - the three gate outcomes;
  - the 2100 intake, supply and primary totals for SSP1 and SSP3;
  - the SDG 12.3 range;
  - the Shapley shares;
  - anything that contradicts the current title or abstract.

---

## 4. Do not

- Implement the k-means typology, a development dummy, or a linear time trend for projection.
- Fit Gaussian models to shares or percentages (use the fractional logit).
- Estimate κ in sample with fitted country effects.
- Call ω "food waste" without the qualifier that it also contains inedible parts and misreporting.
- Edit anything under `dataset/`, or type result numbers directly into `.tex` files.
- Proceed past T3 without reporting G1 to the user.

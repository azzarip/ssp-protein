# Historical GDP per capita

Series used in the fit: `dataset/gdp_ppp_2017int_full.csv`.

- Quantity: GDP per capita.
- Unit: constant 2017 international dollars, PPP.
- Coverage: 266 World Bank economies and aggregates, every year from 1990 through 2022. The file includes aggregates (for example AFE, AFW), not only the 185 study countries.

`dataset/gdd.db`, table `gdp_ppp`, is the same series restricted to 1990, 1995, 2000, 2005, 2010, 2015, and 2018. Same 266 codes. On those seven years every value matches the CSV exactly. The table does not contain the other years, so the CSV is the source to keep.

## Projected GDP

Two SSP files, both total GDP, not per capita. The scale is billions of dollars: the United States in 2010 is about 13,000 in both files, which is about 13 trillion dollars. That is the IIASA SSP unit (billion PPP dollars), not the 2017 international dollars per capita used to fit the demand equation.

They are different models, not two price years of one series. On the 855 shared country-scenario rows the ratio (OECD file / `gdp_2005.csv`) has median 1.04 in 2010 but ranges from 0.07 to 3.2. By 2100 the median ratio is 1.50 and the upper tail reaches about 15. A price-year conversion would be one number for every country.

Main projections use `dataset/gdp_oecd.csv` (OECD / Dellink). It has 184 countries and all five SSPs, yearly from 2000 to 2100 in five-year steps. Of the 185 study countries it misses eight, mostly small islands, plus South Sudan. Thirty series store 2000 as 0; those are missing, not a true zero.

`gdp_2005.csv` was the other model and has been removed. It had 172 countries, years 2010–2100, and missed 16 study countries, including Afghanistan, Angola, Myanmar, Qatar, and Taiwan. Malawi in 2100 under SSP1 was 2,936 in the OECD file and 1,028 in that file, against a 2010 level near 10, so the choice changes the low-income path by a lot.

`dataset/gdp_pc_oecd.csv` is that division for 176 study countries (`gdp_per_capita.py`). Nine study countries have no row: ATG, DMA, FSM, GRD, KIR, MHL, SSD, SYC, TWN. The dollar is the OECD file's own PPP dollar, not 2017 WDI. On SSP2 in 2010 and 2015, WDI 2017 per capita divided by this per capita has median 1.52, with the 10th percentile at 1.22 and the 90th at 2.23.

The series used as income is `dataset/panel.csv`, built by `build_panel.py`, for the 171 countries that have both a World Bank history and an OECD--Wittgenstein path to 2100. The fourteen omitted countries are Cuba, Eritrea, South Sudan, Syria, Taiwan, Venezuela, Yemen, Antigua and Barbuda, Dominica, the Federated States of Micronesia, Grenada, Kiribati, the Marshall Islands, and Seychelles. Observed years (1990, 1995, 2000, 2005, 2010, 2015, 2018) are WDI 2017 PPP per capita. From 2020 to 2100, each SSP follows OECD per-capita growth off that country's own 2015 WDI level:

`gdp_pc_2017(t) = WDI_2015 × OECD_pc(t) / OECD_pc(2015)`

Country-specific growth avoids a single price-year factor. 2018 stays on observed WDI, so the first projected step is 2020. The same file carries Wittgenstein population where the population file has a year, and GDD protein on the seven dietary waves.

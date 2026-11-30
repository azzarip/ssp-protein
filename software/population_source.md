# SSP population

Source: KC and Lutz (2017), "The human core of the shared socioeconomic pathways: Population scenarios by age, sex and level of education for all countries to 2100", Global Environmental Change 42, 181–192. https://pmc.ncbi.nlm.nih.gov/articles/PMC5310112/

This is the population paper cited in the manuscript. It is not a GDP dataset. The version printed in the article is WIC-SSPs 1.0 (assumptions fixed January 2013). The country data are not in the article. They were released through the IIASA SSP database. A later WIC-SSPs 1.1 exists; the article says 1.0 is the version the GDP teams used as input.

Table 2, world population in 2100, millions:

| SSP | 2100 |
| --- | --- |
| 1 | 6,881 |
| 2 | 9,000 |
| 3 | 12,627 |
| 4 | 9,267 |
| 5 | 7,363 |

The manuscript's Table 4 reports 6.7, 8.8, 12.3, 9.0, and 7.2 billion for those same scenarios. That is not rounding. SSP3 in this paper is 12.6 billion, not 12.3. Do not use the 2025 SSP population update for that check.

Working population file: `dataset/wicdf.csv`, downloaded from the Wittgenstein Centre Data Explorer version 1.2 (https://dataexplorer.wittgensteincentre.org/wcde-v1/). The file header cites Wittgenstein Centre (2015). Population is in thousands. This extract is the national total only (area, scenario, year). It is not the age-sex-education table, so it cannot serve the later age-specific protein requirement.

The file's own World row in 2100, billions: SSP1 7.08, SSP2 8.95, SSP3 12.75, SSP4 9.34, SSP5 7.60. That matches neither Table 2 above nor Table 4 of the manuscript. It is the population used to turn OECD total GDP into per capita anyway, because it is the country file in hand and it covers 179 of the 185 study countries. Missing: Antigua and Barbuda, Dominica, Kiribati, Marshall Islands, Seychelles, Taiwan.

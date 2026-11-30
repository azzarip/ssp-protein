# Protein supply under the Shared Socioeconomic Pathways

Code for the projections in Azzari, Green and Mathys, *Population drives the difference in protein supply between two socioeconomic pathways to 2100*.

From this directory, with the data files listed below placed in `dataset/`:

```
python software/run_model.py --from identity
```

That rebuilds the tonne totals and writes `new/si/model_numbers.tex` and `new/si/model_narrative.tex`. A full rebuild from the raw files is `python software/run_model.py`. The country bootstrap is `python software/run_model.py --draws 1000`.

The code is Python and uses NumPy and SciPy.

## Data, not included

The scripts read files that are not in this repository.

- FAOSTAT Food Balance Sheets and food-security indicators, https://www.fao.org/faostat
- World Bank World Development Indicators, GDP per capita, 2017 PPP dollars
- OECD ENV-Growth 2025, IIASA SSP Scenario Database release 3.2, https://data.ece.iiasa.ac.at/ssp
- Wittgenstein Centre Data Explorer version 3
- Global Dietary Database 2018, total protein, https://gdd.nutrition.tufts.edu/data-download
- UNEP Food Waste Index Report 2024

The Global Dietary Database terms allow non-commercial research use and prohibit redistribution of the original files, so the extract is not included. File names expected by the loaders are in `software/model_data.py`.

# Beyond Degree Days: Functional Data Analysis of Greenland Ice Sheet Melt

**Caden Biela¹, Israel Martínez-Hernández², Ignacio Segovia-Domínguez¹**
¹ School of Mathematics and Data Sciences, West Virginia University
² School of Mathematical Sciences, Lancaster University

Code and results behind the poster [`poster.pdf`](poster.pdf).

<p align="center">
  <img src="figs_poster/Q1_station_map.png" alt="Map of Greenland showing satellite elevation change since 1992, with the 9 weather-station sites used in the study" width="420">
</p>
<p align="center"><em>Satellite elevation change since 1992 (red = surface lowered) and the 9 station sites, coloured by region.</em></p>

## Question

Melting of the Greenland ice sheet adds to sea-level rise. Melt models often summarise a
summer with one number: **positive degree days (PDD)**, the sum of daily temperatures above
0 °C. Two summers with the same PDD can melt very differently. Does the full shape of a
summer's daily temperature and albedo curves explain more melt than PDD, and can machine
learning on those curves do better?

## Data

- **Weather stations:** 21 PROMICE and GC-NET automatic weather stations in the melt zone of
  the ice sheet (GEUS), grouped into 9 sites; 278 summers of daily air temperature, surface
  albedo and surface height. Melt = surface lowering from June 1 to August 31.
- **Satellite:** Copernicus Climate Change Service (C3S) monthly surface elevation change on a
  5 km grid, 1992-2026.

## Methods

1. **Smoothing:** each summer's daily data become a smooth curve (25 cubic B-splines with a
   roughness penalty, λ chosen by generalized cross-validation).
2. **Functional PCA:** each curve is summarised by a few scores; the first (65% of the
   variation) is a warm vs cool summer.
3. **Models:** functional linear regression β(t), linear models on FPCA scores, random forest,
   gradient boosting and functional k-nearest neighbours.
4. **Testing:** stations at one site share weather, so every model is scored by
   **leave-one-site-out** cross-validation (9 folds). All tuning (number of components,
   penalties, tree settings) happens inside the training sites, and 95% intervals resample
   whole sites.
5. **Checks:** shuffled-melt negative controls (R² ≤ 0, no leakage) and simulations with a
   known answer.

## Main results

| Model | R² on unseen sites |
|---|---|
| PDD only | 0.53 |
| PDD + temperature curve | 0.60 |
| Random forest / gradient boosting on FPCA scores + scalars | 0.64 / 0.63 |
| Temperature + albedo curves + elevation + latitude | 0.69 |
| PDD + mean albedo + elevation + latitude (linear) | **0.70** |

- The temperature curve adds information beyond PDD: +0.074 R² (95% interval +0.011 to
  +0.198), and +0.036 beyond PDD plus June/July/August mean temperatures. Suggestive, not
  established.
- Machine learning does not beat the linear model on new sites (tree models pull extreme
  sites such as QAS toward the middle), but it reveals a melt threshold near albedo 0.6-0.7,
  roughly where snow gives way to bare ice.
- Warm days in early June bring extra melt beyond the PDD total (suggestive).
- The west (UPE, SWC/JAR) and south (QAS) lost about 9-16 m of surface height since 1992,
  fastest around 2014; yearly satellite changes track station melt at 8 of 9 sites.

Full output is in `tables/*_results.txt`; figures are in `figs_*/`.

## Repository contents

| File | What it does |
|---|---|
| `fda_greenland.py` | Data loading, gap handling, smoothing, FPCA, a first functional regression and satellite clustering (G1-G5). Imported by the other scripts. |
| `fda_final.py` | Main analysis (F1-F9): basis-size check, melt models with site-level cross-validation, β(t), station vs satellite, regional elevation change, melt onset, functional ANOVA, final models with nested selection. |
| `ml_models.py` | Machine learning on FDA features (M1-M4): model comparison, permutation importance, partial dependence, negative control. |
| `verify_analysis.py` | Checks (V1-V3): data sanity, shuffled-melt leakage test, known-answer simulations. |
| `poster_figures.py` | The poster's figures (map, FDA illustration, β(t), partial dependence, regional change). |
| `check_more_stations.py` | Screens all 57 GEUS stations: on the main ice sheet, at least 5 usable summers, median melt ≥ 0.2 m. |
| `download_stations.py`, `download_satellite.py` | Download the data (see below). |
| `run_all.py` | Runs every step in order. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`scikit-fda 0.10.1` needs `multimethod<2` (pinned in `requirements.txt`).

## Data download

The data are not included. Download them into `data/`:

```bash
python download_stations.py     # 21 daily station files from GEUS (~50 MB)
python download_satellite.py    # Copernicus C3S elevation-change product (~280 MB)
```

The satellite download needs a free Copernicus Climate Data Store account, the dataset licence
accepted once on its website, and your API key in `~/.cdsapirc`. Never commit that file.

## Running

```bash
python run_all.py                 # everything (several hours)
python run_all.py --only ml       # one step: greenland, final, ml, verify, poster
```

Each script can also be run on its own, e.g. `python fda_final.py --only F2 F9`.

## Data sources

- PROMICE and GC-NET automatic weather stations, Geological Survey of Denmark and Greenland
  (GEUS).
- Copernicus Climate Change Service (C3S): ice sheet surface elevation change from 1992 to
  present derived from satellite observations.
- Methods follow the functional data analysis lecture notes at
  acallesalda.github.io/files/fda_notes.pdf, implemented with scikit-fda.

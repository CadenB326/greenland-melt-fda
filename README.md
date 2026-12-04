# Beyond Degree Days: Functional Data Analysis of Greenland Ice Sheet Melt

**Caden Biela¹, Israel Martínez-Hernández², Ignacio Segovia-Domínguez¹**
¹ School of Mathematics and Data Sciences, West Virginia University
² School of Mathematical Sciences, Lancaster University

Code for the DSCI 450 capstone project presented at the WVU symposium (December 2026).

## Question

Summer melt on the Greenland ice sheet is often predicted from one number per summer:
**positive degree days (PDD)**, the sum of daily temperatures above 0 °C. Two summers with the
same PDD can melt very differently. Does the full shape of a summer's daily temperature and
albedo curves explain more melt than PDD, and can machine learning on those curves do better?

## Main results

All scores are **leave-one-site-out**: each of the 9 sites is held out in turn, and the
model predicting it never saw any station from that site.

| Model | R² on unseen sites |
|---|---|
| PDD only | 0.53 |
| PDD + temperature curve (FPCA) | 0.60 |
| Random forest / gradient boosting on FPCA features + scalars | 0.64 / 0.63 |
| Temperature + albedo curves + elevation + latitude | 0.69 |
| PDD + mean albedo + elevation + latitude (linear) | **0.70** |

- The temperature curve adds information beyond PDD: +0.074 R² (95% interval +0.011 to
  +0.198), and +0.036 beyond PDD plus June/July/August mean temperatures. This is suggestive,
  not established.
- Machine learning does not beat the linear model on new sites (tree models pull extreme
  sites such as QAS toward the middle), but it reveals a melt threshold near albedo 0.6-0.7,
  roughly where snow gives way to bare ice.
- Warm days in early June bring extra melt beyond the PDD total (suggestive).
- The satellite record shows the west (UPE, SWC/JAR) and south (QAS) lost about 9-16 m of
  surface height since 1992, fastest around 2014, and its yearly changes track station melt
  at 8 of 9 sites.

Full results are in `tables/*_results.txt`.

## Repository contents

| File | What it does |
|---|---|
| `fda_greenland.py` | Data loading, gap handling, smoothing (B-splines + roughness penalty, λ by GCV), FPCA, first functional regression and satellite clustering (G1-G5). Imported by the other scripts. |
| `fda_final.py` | Main analysis (F1-F9): basis check, melt models with site-level cross-validation, β(t), station vs satellite, regional elevation change, melt onset, functional ANOVA, final models with nested selection. |
| `ml_models.py` | Machine learning on FDA features (M1-M4): random forest, gradient boosting, functional k-NN, permutation importance, partial dependence, negative control. |
| `verify_analysis.py` | Checks (V1-V3): data sanity, shuffled-melt leakage test, known-answer simulations. |
| `fda_tutorial_replication.py` | Replication of the examples and exercises in the FDA lecture notes in Python (data in `data_tutorial/`). |
| `poster_figures.py`, `presentation_figures.py` | Figures for the poster and slides. |
| `download_stations.py`, `download_satellite.py` | Get the data (see below). |
| `check_more_stations.py` | Screens all 57 GEUS stations to decide which ones fit the study. |
| `run_all.py` | Runs every step in order. |
| `tables/`, `figs_*/` | Results and figures from the last full run. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`scikit-fda 0.10.1` needs `multimethod<2` (pinned in `requirements.txt`).

## Data

The data are not included. Download them into `data/`:

```bash
python download_stations.py     # 21 PROMICE / GC-NET daily station files from GEUS (~50 MB)
python download_satellite.py    # Copernicus C3S elevation-change product (~280 MB)
```

The satellite download needs a free account on the Copernicus Climate Data Store, the
dataset licence accepted once on its website, and your API key in `~/.cdsapirc`. Never commit
that file.

## Running

```bash
python run_all.py                 # everything, several hours
python run_all.py --only ml       # one step: tutorial, greenland, final, ml, verify, poster, presentation
```

Each script can also be run on its own, e.g. `python fda_final.py --only F2 F9`.

## Methods in brief

- **Stations and summers:** stations on the main ice sheet, in the melt zone (median summer
  melt ≥ 0.2 m), with at least 5 summers that have ≥ 80% of June-August days for temperature,
  albedo and surface height: 21 stations, 278 station-summers.
- **Melt:** surface lowering from June 1 to August 31 (m). Gaps of up to 20 days are
  bridged unless the implied change is faster than 0.15 m/day; jumps over 0.5 m/day are
  treated as sensor resets.
- **Sites:** stations at the same location share weather, so they are grouped into 9
  sites. Cross-validation holds out whole sites, all tuning is done inside the training
  sites, and intervals resample whole sites.

## Data sources

- PROMICE and GC-NET automatic weather stations, Geological Survey of Denmark and Greenland
  (GEUS).
- Copernicus Climate Change Service (C3S): ice sheet surface elevation change from 1992 to
  present derived from satellite observations.
- Methods follow the functional data analysis lecture notes at
  acallesalda.github.io/files/fda_notes.pdf, implemented with scikit-fda.

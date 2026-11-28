# Using Satellite Data to Guide Infrastructure Investment in Mexico

15.095 (Machine Learning under a Modern Optimization Lens) project: Anna Andriiko and Beatriz Leao Braga Nogueira.

We predict CONAPO's urban marginalization index for AGEBs (census neighborhoods) in Mexico's 17 largest
metro areas from AlphaEarth satellite embeddings. We then use those predictions to allocate an infrastructure budget.

**Contents:** [Quick start](#quick-start) · [Notebooks](#notebooks) · [Report](#report) · [Data](#data) ([what it looks like](#what-the-data-looks-like-eda-14-nov-2026)) ·
[Convention for the target](#convention-for-the-target-agreed-14-nov-2026) · [What re-runs](#what-re-runs-and-what-does-not) ·
Tasks: [3 splits](#task-3-evaluation-splits-agreed-14-nov-2026) · [4 2010 data](#task-4-the-2010-index-and-the-pairing) · [5 harness](#task-5-the-evaluation-harness) · [6 baselines](#task-6-baselines-findings-21-nov-2026) · [7 sparse regression](#task-7-sparse-regression-findings-22-nov-2026) ([why it falls short](#why-the-sparse-models-fall-short-notebook-06-part-d-23-nov-2026)) · [8–9 median, robust and stable](#tasks-89-median-robust-and-stable-regression-findings-23-nov-2026) · [10–11 allocation from point predictions](#tasks-1011-allocation-from-point-predictions-findings-25-nov-2026) · [12 prescriptive allocation](#task-12-prescriptive-allocation-findings-26-nov-2026)

## Quick start

The environment is defined in `environment.yml` (conda env **`mexico-ageb`**). Create it once:

```bash
conda env create -f environment.yml
conda activate mexico-ageb
python -m ipykernel install --user --name mexico-ageb --display-name "Python (mexico-ageb)"
```

If `conda env create` hangs on "Solving environment" (old Anaconda installs use a slow solver), install
Miniforge (`brew install --cask miniforge`), run `mamba env create -f environment.yml`, then
`/opt/homebrew/Caskroom/miniforge/base/bin/conda init bash` (or `zsh`) and open a new terminal.

Then, every time:

```bash
conda activate mexico-ageb
jupyter lab                      # open the notebooks in order (kernel "Python (mexico-ageb)"), run all
```

If someone adds a package to `environment.yml`, update your env with
`conda env update -f environment.yml --prune`.

**You do not need Earth Engine or any download to run the notebook.** Everything expensive is already in
`data/processed/` and the notebook loads it in a couple of minutes. Earth Engine is called only for AGEBs that are
not stored yet. To (re-)extract, authenticate once with `earthengine authenticate`.

**Gurobi** (`gurobipy`, installed by `environment.yml`) is needed for sparse regression (notebook 06). The pip package
includes a size-limited license, enough for the 64-feature models; the 128-feature models need a free academic license
(gurobi.com, academic program), activated once with `grbgetkey`. Notebook 06 loads its saved results without solving
anything, so a license is only needed to refit. The allocation (notebook 10) solves knapsacks over all 17,357 AGEBs,
which also needs the academic license the first time; later runs load the saved plans. Notebook 12 uses the same
knapsack and license. `pip` installs the newest `gurobipy`, which must match the major version of your license
(e.g. `pip install "gurobipy>=13,<14"` for a version 13 license).

## Notebooks

| Notebook | Tasks | Produces |
|---|---|---|
| `01_build_dataset.ipynb` | 1–2: metro areas, shared AGEB list, AlphaEarth extraction, drop funnel, light EDA | the files below, except the two that follow |
| `02_splits.ipynb` | 3: four frozen evaluation splits (random, spatial blocks, municipalities, cities), QA, tuning rule | `splits_2020.csv` |
| `03_pair_2010.ipynb` | 4: CONAPO's 2010 index matched to the 2020 AGEBs (by code, then by boundaries), rank comparisons, 2010 baseline definition | `ageb_2010_pairing.csv` |
| `04_eval_harness.ipynb` | 5: the shared evaluation harness (four splits, R² and MAE), checked against notebook 03 | no data file (documents `src/`) |
| `05_baselines.ipynb` | 6: 11 baselines (no satellite, satellite, satellite + 2010 census), go/no-go on the pilot | `results/` for 11 models |
| `06_sparse_regression.ipynb` | 7: best-subset regression with Gurobi (64 means, 128 features, 128 features + census), solver behavior, exact vs lasso, stability; Part D: why the sparse models fall short (k = 40, PCR, boosting on the selected features) | `results/` for 31 models, `results/fold_info/sparse_traces.csv` |
| `07_median_robust.ipynb` | 8: median and robust regression (and Huber as reference), on satellite and satellite + census; error on the most marginalized AGEBs; stress test with noisy features; price of robustness; improvements (pessimistic quantile models, robust tuned for noise, a targeting score) | `results/` for `median*`, `robust*`, `huber*`, `quantile*` and the noise runs |
| `08_stable.ipynb` | 9: stable regression over the hardest AGEBs, on satellite and satellite + census; stability across folds; which AGEBs are hardest | `results/` for `stable*` |
| `09_stable_cities.ipynb` | 9 (extension): stable regression over the hardest **cities**, each city weighted equally | `results/` for `stable_cities*`, `ridge_citybalanced` |
| `10_allocation_point.ipynb` | 10–11: budget allocation from point predictions (census, satellite + census, 2020 oracle); why a better prediction does not give a better plan; sensitivities | `results/allocation/` |
| `12_allocation_prescriptive.ipynb` | 12: prescriptive allocation with residual-forest SAA (expected need from the model's errors on similar AGEBs), against point prediction + completion; coverage of new AGEBs, need R², city-by-city reliability; simpler variants in the appendix | `results/allocation/prescriptive_final/` |

`exploration/` holds the earlier prescriptive notebooks (every method tried, including tuning); `12_allocation_prescriptive.ipynb` is the final version.

Run them in order: each notebook reads the files made by the ones before it. Notebooks 05 onwards load saved
results from `results/` when they exist, so re-running them takes seconds.

**Notebooks 01–03 are self-contained:** helpers (funnel logger, INEGI download, Earth Engine extraction with
cache) are defined in the notebook, right before the section that uses them. Each data source has a "source card"
in the section that uses it, with the institution, links and known quirks.

**From notebook 04 on, shared code lives in `src/`,** because every model must be evaluated the same way. Each
notebook explains the code it uses and shows its results; the notebook must be opened from the project root.

| File | What it contains |
|---|---|
| `src/data.py` | Paths, constants (`SEED = 2026`, `IM_SD = 4.635`), feature lists, and `load_table()`: dataset + splits + 2010 pairing (including `census_2010`) in one table |
| `src/evaluate.py` | The harness: `inner_cv` (copied from notebook 02), `run_model` (runs a model on every fold and saves it), `score`, `score_by_city`, `compare` |
| `src/models/baselines.py` | The task 6 baselines, in three groups: `NO_SATELLITE`, `SATELLITE`, `SATELLITE_CENSUS` |
| `src/models/sparse.py` | Sparse regression (task 7): `best_subset` (the Gurobi model, indicator constraints or big-M), `sparse_model` and `lasso_k` (the exact choice and its lasso comparison, for any list of candidate features), `solver_traces` (bounds over time), `selection_frequency`, `jaccard_between_folds`; and the diagnostics of notebook 06, Part D: `pcr` (ridge on the first r principal components) and `boosting_on_selected` (boosting on the features a sparse model chose in the same fold, or on as many random ones) |
| `src/models/robust.py` | Median and robust regression (task 8): `MedianRegression`, `RobustRegression` (with `unprotected` columns, e.g. the census), `QuantileRegression`; `median_on`, `robust_on`, `huber_on`, `quantile_on`; `with_noise` (stress test: noise on the test features) and `robust_for_noise` / `ridge_for_noise` (setting chosen on noisy validation data) |
| `src/models/stable.py` | Stable regression (task 9): `StableRegression` (hardest AGEBs) and `StableCitiesRegression` (hardest cities); `stable_on`, `stable_fixed`, `stable_cities_on` |
| `src/allocation.py` | Allocation (tasks 10–11): constants `T = 118.609`, `U = 126`, `BUDGETS`; `NEEDS` (gap, linear, quadratic), `cost`, `solve_knapsack` (Gurobi, exact, ineligible AGEBs removed, optional spend tie-break), `plan` (national or per metro), `evaluate`, `need_breakdown`, `swaps`, and `load_or_run` (solve once, then load from `results/allocation/`) |

**Adding a model.** A model is any function `fit_predict(train, test, cv, groups) -> (pred, info)`: fit on `train`
only, tune on the inner split `(cv, groups)`, return one prediction per test row and a dict of anything worth keeping
per fold. Put it in the file of its family under `src/models/` and run it with
`run_model("name", fit_predict, load_table())`. Notebook 04, section 9, has a full example.

The earlier pilots (Mexico City with 800 AGEBs, Brazil) live in a local `pilot/` folder that is **not** in git.
Nothing in the main notebook depends on them; their key result (R² ≈ 0.46 on spatial blocks in Mexico City) is
quoted in the EDA section of Data below.

## Report

The final report lives in `report/`. It is built only from saved results: nothing is refit.

| File | What it is |
|---|---|
| `report.tex` | The report (8 pages plus references): Introduction, Literature Review, Methods (data, evaluation, baselines, the four prediction formulations, the three allocation formulations), Results, Discussion |
| `references.bib` | Bibliography, read by biblatex + biber (style `authoryear`). Cite with `\parencite{key}` → (Author 2020) or `\textcite{key}` → Author (2020); institutions carry a `shortauthor` (CONAPO, INEGI, SEDATU) used in the text |
| `make_figures.py` | Draws the figures from `results/predictions/` (scored with `src/evaluate.score`) and `results/allocation/prescriptive_final/results.csv` |
| `figures/fig_prediction_dots.pdf` | Figure 1: held-out R² of every model, grouped into baselines, classic ML and ML + optimization (128 features + census); (a) all AGEBs, four splits; (b) AGEBs created after 2010, spatial and city splits |
| `figures/fig_allocation_budget.pdf` | Figure 2: true need reached (% of the oracle) by budget, census point (with and without completion), boosting + census point + completion, and residual-forest SAA (census, census + satellite); spatial blocks and held-out cities |
| `figures/tab_prediction.tex` | Table 1 (generated, `\input` by `report.tex`): R² and MAE in the spatial and city splits, each column shaded from light to dark blue (darker = better) |
| `figures/prediction_scores.csv` | R², MAE and MAE in SD for the models of Figure 1, every split, all AGEBs and new AGEBs (the numbers of Table 1) |
| `report.pdf` | The compiled report |
| `draft_intro_data.tex` | Earlier draft of the introduction and data sections (18 Nov), kept for reference |

**Where the numbers come from.** Table 1 and Figure 1: notebooks 05–08 (recomputed by `make_figures.py`).
Table 2: point plans from notebook 10 (`results/allocation/gap_s0.1_national_c0x1_metrics.csv`), residual-forest
SAA from notebook 12. Figure 2: notebook 12 (`results.csv`); its point + completion plans can differ from notebook 10
by up to 0.1 points. The other numbers in the text are quoted from the task findings below.

**Rebuilding** (from the project root, in the `mexico-ageb` environment, with a LaTeX distribution):

```bash
python report/make_figures.py
```

```bash
cd report && latexmk -pdf report.tex
```

`latexmk` runs pdflatex and biber as many times as needed; with plain `pdflatex` run
`pdflatex report && biber report && pdflatex report && pdflatex report` (on Overleaf, compile normally: it detects biber). The auxiliary files it leaves
(`.aux`, `.bbl`, `.log`, …) are ignored by `.gitignore`.

## Data

The folder follows a **raw → interim → processed** logic:

```
data/
  raw/conapo/     official files, exactly as downloaded            (in git, 16 MB)
  interim/        working leftovers, rebuilt automatically         (NOT in git, ~90 MB)
  processed/      what the notebooks produce and everyone uses     (in git, 39 MB)
results/          held-out predictions of every model              (in git, ~11 MB)
report/           final report, its figures and the script that draws them (in git, <1 MB)
```

**If you only need to model, use `load_table()` from `src/data.py`** (dataset + splits + 2010 pairing in one
table), or read `data/processed/ageb_dataset_2020.parquet` directly. Everything else is there for reproducibility,
maps and splits.

This section goes from the files to what is in them: the official sources (`raw/`), what the notebooks build from
them (`processed/`), the model outputs (`results/`), leftovers and external sources, and finally **what the data
looks like**: the EDA findings that shaped the modeling choices.

### `data/raw/conapo/`: official files

| File | Size | Rows | What it is |
|---|---|---|---|
| `IMU_2020.csv` | 15 MB | 50,790 | **The label.** CONAPO's *Índice de marginación urbana 2020*: one row per urban AGEB in Mexico. |
| `IMM_2020.xlsx` | 1 MB | 2,469 | CONAPO's *Índice de marginación por municipio 2020*: the same idea at municipality level. |
| `metropolis_poblacion.csv` | 12 KB | 92 | *Metrópolis de México 2020*: one row per official metro area (population 1990–2020, area, density). |
| `municipios_poblacion.csv` | 60 KB | 421 | Each municipality and the metro area it belongs to. |
| `municipios_tipologia.csv` | 56 KB | 421 | Why each municipality is in its metro (central or outer). Reference only, not used. |
| `IMU_2000_2010.csv` | 25 MB | 116,873 | CONAPO's *Índice de marginación urbana por AGEB 2000–2010*: 2000, 2005 and 2010 stacked (column `AÑO`). Downloaded by `03_pair_2010.ipynb`. **Its index points the other way** (see below). |

**`IMU_2020.csv` (the label).** CONAPO (Consejo Nacional de Población) builds the index from the 2020 Census
(INEGI), combining 11 indicators: children 6–14 not in school, adults without basic education, no access to
health services, dwellings without drainage, electricity, piped water, refrigerator, internet or mobile phone,
dirt floors, and overcrowding. Key columns: `CVE_AGEB` (13-character AGEB code), `IM_2020` (the index;
**higher = better conditions**), `GM_2020` (grade from *Muy bajo* to *Muy alto*), `POB_TOTAL` (population), and
state, municipality and locality names. **The 11 indicators are never used as features:** they *are* the target,
so using them would be leakage.
Source: [CONAPO, *Índices de marginación 2020*](https://www.gob.mx/conapo/documentos/indices-de-marginacion-2020-284372).
We commit it because gob.mx links break often.

**`IMM_2020.xlsx` (municipal index).** Same concept, computed per municipality with 9 indicators (including
illiteracy, small localities and low wages), so it is on a **different scale** (≈ 52–62 in our metros, against
≈ 90–128 for the AGEB index): compare rankings, not levels. Read the sheet `IMM_2020`; the sheet `Diccionario`
describes the columns. Used for the "municipal index" baseline: each AGEB gets its municipality's value.
Source: same CONAPO page ([direct xlsx](https://conapo.segob.gob.mx/work/models/CONAPO/Datos_Abiertos/Municipio/IMM_2020.xlsx)).

**The three *Metrópolis de México 2020* files.** The official delimitation of metro areas by SEDATU, CONAPO and
INEGI: 92 metros (48 *zonas metropolitanas*, 22 *metrópolis municipales*, 22 *zonas conurbadas*) made of 421
whole municipalities. We use them to rank metros by population and map each AGEB to its metro through its
municipality. Source: [datos.gob.mx](https://www.datos.gob.mx/dataset/metropolis_mexico_2020); the site blocks
scripts, so download in a browser. Methodology and maps:
[full report (PDF)](https://www.gob.mx/cms/uploads/sedatu/MM2020_06022024.pdf).

### `data/processed/`: what the notebook produces (all in git)

| File | Size | Shape | What it is |
|---|---|---|---|
| `ageb_dataset_2020.parquet` | 14 MB | 17,357 × 149 | **The modeling table.** One row per AGEB: identifiers, label, geography, municipal index and embeddings. |
| `ageb_sample_2020.csv` | 1.4 MB | 17,357 × 9 | **The shared AGEB list**: code, metro, municipality, coordinates, population. Every task (splits, models, allocation) uses this sample. Fingerprint `0123c541556c`. |
| `ageb_alphaearth_2020.parquet` | 13 MB | 17,357 × 130 | **Embeddings only**, by `key`: 64 means, 64 standard deviations and the pixel count. This is the expensive Earth Engine result, kept separate so changing a join never requires re-extracting. |
| `ageb_polygons_2020.gpkg` | 9.3 MB | 18,611 polygons | AGEB outlines from INEGI (WGS84, simplified ≤ 5 m). Includes 1,254 urban AGEBs that CONAPO did not index. |
| `metros_17.csv` | 12 KB | 177 × 6 | The 17 metros and their 177 municipalities. |
| `drop_log.csv` | <1 KB | 5 × 5 | The funnel: how many AGEBs each step removed and why. |
| `dropped_agebs.csv` | <1 KB | empty | One row per lost AGEB. Empty because no AGEB was lost. |
| `splits_2020.csv` | ~1 MB | 17,357 × 10 | **The frozen evaluation splits** (`02_splits.ipynb`): for each AGEB, its test fold under each split, plus the block, municipality and metro groups. Never edited; new splits become new columns. |
| `ageb_2010_pairing.csv` | ~2 MB | 17,357 × 15 | **The 2010 side** (`03_pair_2010.ipynb`): how each AGEB was matched to 2010 (`match_type`), its 2010 index flipped to higher = better, its percentile within its metro in 2010 and 2020, the boundary-match details (`iou`, `share_covered`, `n_2010_sources`), and `census_2010` (own 2010 value, or the neighbors' for AGEBs created after 2010) with `census_source` and `census_km`. |

**Columns of `ageb_dataset_2020.parquet`:**

| Column(s) | Meaning |
|---|---|
| `key` | 13-character AGEB code: state (2) + municipality (3) + locality (4) + AGEB (4). Same as INEGI's `CVEGEO`. |
| `metro_id`, `metro_name`, `rank` | Metro area (official id, e.g. `09.1.01`), name, population rank (1–17). |
| `cve_ent`, `cve_mun`, `nom_ent`, `nom_mun`, `nom_loc` | State and municipality codes and names, locality name. |
| **`im_2020`** | **Target.** CONAPO's index, unchanged. Higher = better conditions. |
| `gm_2020`, `imn_2020` | CONAPO's grade (*Muy bajo* … *Muy alto*) and 0–1 normalized index (also higher = better). |
| `lon`, `lat`, `area_km2` | Polygon centroid (WGS84) and area. |
| `pop_total`, `pop_density` | 2020 population and people per km². |
| `imm_2020`, `gm_mun_2020` | Municipal index and grade (baseline). |
| `emb_mean_A00` … `emb_mean_A63` | Average AlphaEarth 2020 embedding over the AGEB's 10 m pixels. |
| `emb_std_A00` … `emb_std_A63` | Standard deviation of each band across those pixels: how *mixed* the AGEB is. |
| `n_pixels`, `low_pixels` | Valid 10 m pixels read; flag for fewer than 20 (no AGEB is flagged). |

### `results/`: held-out predictions of every model (in git)

Written by `run_model` (notebook 04 onwards), one pair of files per model:

| File | Shape | What it is |
|---|---|---|
| `results/predictions/<model>.parquet` | 4 × 17,357 rows | `key`, `split`, `fold`, `y_pred`: each AGEB predicted once per split, by the model fit without its fold. Join on `key` with `load_table()` for the true value. |
| `results/fold_info/<model>.csv` | 32 rows | one row per split and outer fold: `n_train`, `n_test`, `seconds`, and what the model reported (e.g. the chosen `alpha`) |

These files are what later tasks use: the allocation needs held-out predictions and errors for every AGEB, and
reads them from here instead of refitting.

**Model names.** Baselines (notebook 05): `coords`, `density`, `municipal`, `census_2010`, `ridge_mean64`, `ridge`,
`lasso`, `rf`, `boosting`, `ridge_census`, `boosting_census`. Sparse regression (notebook 06): `sparse_k{k}` and
`lasso_k{k}` (64 means), `sparse128_k{k}` and `lasso128_k{k}` (128 features), `sparse128c_k{k}` and `lasso128c_k{k}`
(128 features + `census_2010`), for k = 5, 10, 20, plus `sparse128c_k40`. Diagnostics (notebook 06, Part D):
`pcr128_r{r}` and `pcr128c_r{r}` (ridge on r principal components, without and with the census, r = 5, 10, 20, 40),
`boosting128_sel20` and `boosting128c_sel20` (boosting on the features of `sparse128_k20` / `sparse128c_k20`), and
`boosting128_rand20` and `boosting128c_rand20` (the same number of random features, census kept). One extra file, `results/fold_info/sparse_traces.csv`, holds the
solver's upper and lower bounds over time for 10 solves on one fold (notebook 06, sections 1.3 and 3).

Median, robust and stable regression (notebooks 07–09): `median`, `robust`, `huber` and their `_census` versions; the
pessimistic models `quantile40`, `quantile25`, `quantile25_census`; the stress test `ridge_noise{s}`, `median_noise{s}`,
`robust_noise{s}` (s = 0.25, 0.5; spatial and city splits); the price of robustness `robust_rho{ρ}` and
`robust_rho{ρ}_noise0.25` (spatial split); models tuned on noisy validation data `ridge_noisetuned`, `robust_noisetuned`
and their `_census` versions (each with `_noise0.25`); `stable`, `stable_census` and `stable_k{k}`; `stable_cities`,
`stable_cities_census`, `ridge_citybalanced` and `stable_cities_k{k}`.

**Allocation plans** (notebook 10), in `results/allocation/`, three files per setting, written by `load_or_run`:

| File | What it is |
|---|---|
| `<setting>_metrics.csv` | one row per split and plan (`oracle`, `population`, `census_2010`, `ridge_census`, `boosting_census`): % of the oracle, value, budget spent, AGEBs and residents funded, coverage of the need of new and old AGEBs, Alto/Muy alto residents covered |
| `<setting>_plans.parquet` | the funded AGEBs: `key`, `split`, `plan` |
| `<setting>_solves.csv` | one row per knapsack: status, solver time, objective, bound, gap, eligible AGEBs |

Setting names: `{need}_s{share}_{scope}_c0x{c0 multiple}[_U{U}][_tiebreak]`, e.g. `gap_s0.1_national_c0x1` (the main
model at 10%) or `quadratic_s0.1_national_c0x1_U126`.

### `data/interim/`: working leftovers (not in git)

- `inegi_ageb/` (43 MB): the urban AGEB layer of the 18 states, extracted from INEGI's zips. The `.gpkg` was built from it.
- `emb_chunks/` (45 MB, 366 files): the blocks Earth Engine returned, one per request. The embeddings parquet was built from them.

Both are redundant now and can be deleted (`rm -rf data/interim`); the notebook rebuilds them only if it needs to.

**Added for task 4:** `data/interim/inegi_2010/` (70 MB) holds INEGI's 2010 urban AGEB outlines (`AGEB_urb_2010_5.shp`
with its `.shx`, `.dbf`, `.prj`), used by the boundary step of `03_pair_2010.ipynb`. It is **downloaded by hand**
(see the table below) and not rebuilt automatically, so delete only `inegi_ageb/` and `emb_chunks/` if you want to
rerun notebook 03 with the boundary step.

### Sources that are not stored in the repo

| Source | What we use it for | Where it ends up |
|---|---|---|
| INEGI *Marco Geoestadístico 2020* ([product page](https://www.inegi.org.mx/app/biblioteca/ficha.html?upc=889463807469)), one zip per state, ~1.5–2 GB in total | AGEB boundaries | Downloaded by the notebook (section 3), reduced to `ageb_polygons_2020.gpkg`, zips deleted. |
| INEGI *Marco Geoestadístico 2010. Versión 5.0. Censo de Población y Vivienda 2010* (INEGI product page, button "SHP", 95.7 MB) | 2010 AGEB boundaries, for the boundary step of the 2010 pairing | Downloaded by hand. The download holds five zips; only `mgau2010v5_0.zip` (urban AGEBs, 56,195 outlines) is used, unzipped into `data/interim/inegi_2010/`. |
| AlphaEarth *Satellite Embedding V1*, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2020 ([catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL), [paper](https://arxiv.org/abs/2507.22291)) | The features: 64 numbers per 10 m pixel summarizing a year of satellite observations | Averaged per AGEB inside Earth Engine (section 7); only the result is stored. |

### What the data looks like (EDA, 14 Nov 2026)

Internal notes from the first look at the data, before any modeling. Most numbers come from sections 9–11 of
`01_build_dataset.ipynb`. Points marked *(side analysis)* were computed outside the notebook and are not yet in it.

#### 1. The sample is complete and clean

- **17,357 AGEBs, 50.8 million people**, in 17 metro areas, 177 municipalities and 18 states.
- **No AGEB was lost in any join.** Of CONAPO's 50,790 urban AGEBs, 33,433 are outside the 17 metros (a scope
  choice), and every one of the remaining 17,357 has an index, an INEGI polygon, a valid geometry and satellite pixels.
  For the paper: *the only filter was geographic scope*.
- For reference, 1,254 INEGI urban AGEBs in these metros have no CONAPO index (CONAPO skips AGEBs with very few
  dwellings or confidential data). They have no label, so they were never candidates.
- **Pixel quality is good.** The smallest AGEB has 52 valid 10 m pixels, the median about 3,200. Pixel
  coverage matches polygon area (pixels × 100 m² ≈ area), so no AGEB has missing satellite data. The `low_pixels`
  flag (< 20 pixels) is empty.
- The cut-off between metro #17 (Culiacán, 1,003,530 people) and #18 (Morelia) is only 14,826 people. Any top-k
  rule would face this; we document it rather than tune it.

#### 2. Mexico City dominates the sample

| Metro | AGEBs | Share |
|---|---|---|
| Ciudad de México | 5,573 | 32% |
| Monterrey | 2,008 | 12% |
| Guadalajara | 1,790 | 10% |
| Puebla-Tlaxcala | 850 | 5% |
| The other 13 metros | 382–748 each | 2–4% each |

**Implications.** (a) Pooled metrics will mostly reflect Mexico City, so we should also report results per city.
(b) In the held-out-city setting, the fold that leaves Mexico City out trains on a third less data.

#### 3. The label (`im_2020`)

- **Distribution.** Most AGEBs sit between about 118 and 125 (median 121.9 in our sample). There is a **long
  left tail** of very marginalized AGEBs, down to 90 (the national minimum is 53). These rare, extreme AGEBs are
  exactly the ones the program cares about most, and they will weigh heavily on squared-error models: a reason
  to test median and robust regression.
- **By grade:** 4,760 *Muy bajo* · 5,685 *Bajo* · 4,494 *Medio* · 1,754 *Alto* · 664 *Muy alto*. Only 14% of
  our AGEBs are *Alto* or *Muy alto*: big cities are better off than the national average.
- **Metros differ.** Share of AGEBs graded *Alto* or *Muy alto*:

  | Most marginalized metros | Least marginalized metros |
  |---|---|
  | Puebla-Tlaxcala 31%, León 29%, Toluca 28%, Cuernavaca 18% | Aguascalientes 3%, Monterrey 3%, Saltillo 4%, San Luis Potosí 4%, Mexicali 5% |

- **Most of the variation is within municipalities.** Metro averages explain only 10% of the variance of
  `im_2020`, and municipality averages 26%. **74% of the variation is between neighborhoods of the same
  municipality.** This is the most important finding for the project: municipal data misses most of the inequality,
  so there is real room for a neighborhood-level model to add value. The 26% is also an upper bound on what the
  "municipal index" baseline can achieve.

#### 4. Simple geography

- **Distance to the metro center is the clearest simple signal** (Spearman −0.27): the farther from the
  population-weighted center, the lower the index. The maps show it: in Mexico City the most marginalized AGEBs
  cluster on the eastern and southern edges, while Monterrey is mostly well off with marginalized pockets on its
  outskirts. The *coordinates only* baseline will capture this center–periphery pattern, so the satellite has to
  beat it.
- **Density on its own is almost unrelated to the index** (Spearman +0.05). Dense AGEBs can be well-off central
  neighborhoods or crowded informal settlements, so the *density only* baseline should be weak.
- **Outliers worth knowing about:**
  - 194 AGEBs have fewer than 100 residents (often industrial or peri-urban areas). They are candidates for the
    robust and median regressions.
  - **San Felipe**: 16 AGEBs of a coastal town 180 km from Mexicali's center, included because the whole municipality
    of Mexicali is a metro. They form an isolated cluster, which matters for spatial blocks.
  - Mexico City's metro also reaches small towns 60+ km away (e.g. Atotonilco de Tula, Progreso).

#### 5. The AlphaEarth embeddings

- **The signal exists but is spread out.** No single band is strongly related to the index: the largest
  Spearman correlations are about ±0.35. The information is in the combination of bands, which is why a simple
  ridge on the 64 means already reaches R² ≈ 0.5 (see point 7).
- **The spread features (std) matter.** The single feature most correlated with the index is a standard deviation
  (`emb_std_A01`, +0.35), and three std features are in the top ten. How *mixed* a neighborhood is carries
  information beyond its average appearance. Keep both means and stds as candidate features.
- **The 64 bands are redundant.** After principal component analysis (PCA), 8 components explain 80% of the
  variance, 13 explain 90% and 19 explain 95%. Good news for sparse regression (a 5–20 feature model may keep most of
  the signal), but among correlated bands *which* one gets selected may change from sample to sample, so
  feature-selection stability needs to be checked.
- **The embeddings recognize the city.** In the PC1 × PC2 plot (the two directions along which AGEBs differ the
  most, together 46% of the variance) the metros form clear groups: the northern desert cities (Juárez, Mexicali,
  Tijuana) on one side, the central cities (Mexico City, Puebla-Tlaxcala, Toluca) on the other, Mérida and Monterrey
  in their own regions. The largest source of variation in the embeddings is *which region of Mexico* (climate,
  vegetation, soil), not living conditions. Within a city, PC1 also tracks the center–periphery pattern, which is
  why the most marginalized AGEBs cluster on one side of the plot. **This is the main risk of the project:** in
  the held-out-city setting a model may confuse "looks like a northern city" with "is well off". Expect lower accuracy
  there, especially for the most distinctive cities.

#### 6. How homogeneous the AGEBs are

- **Every AlphaEarth pixel vector has length 1.** Averaging the pixels of an AGEB gives a vector of length ≤ 1:
  close to 1 if all pixels look alike, shorter if they point in different directions. In fact
  *sum of the 64 band variances = 1 − (length of the mean)²*, which is why the plot of "length of the mean" against
  "average std" is an almost perfect curve: they measure the same thing.
- **AGEBs are quite homogeneous inside.** The median length is 0.94 (90% between 0.90 and 0.97), meaning the
  typical pixel is about 20° away from its AGEB's average direction. To the satellite, a typical AGEB is one
  consistent kind of place. *(There is no published benchmark to say whether this is more or less than "normal";
  these are within-sample comparisons.)*
- **Size is the main driver of heterogeneity** *(side analysis)*: correlation −0.54 between the length of the mean
  and log area. Larger AGEBs are more mixed. **So the std features partly encode AGEB size**, which matters when
  comparing them with the area and density baselines.
- **Marginalization has a weak but consistent link** *(side analysis)*: correlation −0.10, and −0.09 after
  controlling for area and metro. Among the largest AGEBs (top area quintile), the best-off are the most mixed
  (median length 0.900 for *Muy bajo*) and the most marginalized the most uniform (0.933 for *Muy alto*). A
  plausible reading: large wealthy areas mix houses, gardens, parks and campuses, while large marginalized areas are
  continuous self-built housing. Among small AGEBs there is no difference.
- **By metro** *(side analysis)*: Tijuana (0.922) and Querétaro (0.929) are the most heterogeneous; Mexico City and
  Mexicali (0.953) the most homogeneous (dense, continuous, flat urban fabric).
- **Idea to test in modeling:** compare *64 means + area* against *64 means + 64 stds*. If the std model wins only
  because it carries size, the simpler model is preferable.

#### 7. Sanity check against the pilot

Ridge regression on the 64 mean bands, Mexico City only:

| | Random 5-fold R² | Spatial blocks R² |
|---|---|---|
| Pilot (800 AGEBs, 30 m) | 0.56 | 0.46 |
| Full data (5,573 AGEBs, 10 m) | **0.52** | **0.37** |

The random-fold number is almost the same as the pilot, which confirms the joins and the label are right. The
spatial number is lower but in the same range: our 10 spatial blocks now cover the whole metro area, so each
held-out block is larger and more different from the training data. This is a sanity check, not the evaluation
(that is task 5).

#### What this means for the next tasks

| Task | Takeaway |
|---|---|
| 3. Splits | Mexico City is 32% of the sample, so report per-city results. San Felipe and other remote towns form isolated spatial clusters. |
| 5–6. Harness and baselines | Expect *coordinates only* to be a real competitor (center–periphery) and *density only* to be weak. The municipal baseline is capped near R² ≈ 0.26. |
| 7. Sparse regression | Bands are redundant (8 PCs → 80%), so small models are promising; check selection stability. |
| 8. Median and robust regression | The long left tail of very marginalized AGEBs and 194 near-empty AGEBs are where they should help. |
| Held-out cities | Embeddings encode the city, so expect the largest accuracy drop in this setting. |
| Features | Keep means and stds, but test whether stds add more than area. |
| 10–13. Allocation | Only 14% of AGEBs are *Alto*/*Muy alto*, concentrated in Puebla-Tlaxcala, León, Toluca and Mexico City's periphery. |

*Task numbers follow the project plan: 5 harness, 6 baselines, 7 sparse, 8 median and robust, 9 stable regression,
10–13 allocation. The table above was written before modeling; Task 6 above checks these expectations (coordinates
were a competitor only in the random split; the municipal baseline reached 0.19).*

## Convention for the target (agreed 14 Nov 2026)

- **We predict `im_2020` exactly as CONAPO publishes it.** No flip, no standardization.
  **Higher = better living conditions (less marginalized).** The same holds for `imm_2020` (municipal) and for
  `im10_aligned` (the 2010 index after flipping).
- **MAE** is reported in index points. To express it in standard deviations, divide by **4.635**,
  the SD over all 50,790 urban AGEBs (`IM_SD_NATIONAL` in the notebook).
- **The 2010 index is the exception:** CONAPO published it the other way round (higher = *more* marginalized).
  `03_pair_2010.ipynb` flips it, and only the flipped column `im10_aligned` should be used.
- **The direction only matters in the allocation (tasks 10–13).** There the predicted index is turned into a positive
  *need*: the gap below CONAPO's *Alto* boundary, `max(0, 118.609 − im_2020)` (notebook 10), or, as a sensitivity,
  the distance to `U = 126`, `max(0, U − im_2020)` and its square. The budget goes to the most marginalized AGEBs. In
  the robust version, the adverse error is *over*-predicting the index.

## What re-runs and what does not

| Step | Skipped when | Force with |
|---|---|---|
| INEGI download | `ageb_polygons_2020.gpkg` exists | `FORCE_REBUILD_POLYGONS = True` |
| CONAPO 2010 download (notebook 03) | `data/raw/conapo/IMU_2000_2010.csv` exists | delete the file |
| Boundary step (notebook 03) | never skipped while `USE_2010_POLYGONS = True`; needs `data/interim/inegi_2010/AGEB_urb_2010_5.shp`, the **only input not in git** | set `USE_2010_POLYGONS = False` to match by code only (then do not save over `ageb_2010_pairing.csv`). Notebook 03 does not need to be rerun to use its result: the CSV and its outputs are saved |
| Earth Engine extraction | `ageb_alphaearth_2020.parquet` covers every AGEB; otherwise only missing AGEBs are requested, and interrupted runs resume from `data/interim/emb_chunks/` | `FORCE_REEXTRACT = True` |
| Fitting a model (notebooks 05 onwards) | `results/predictions/<model>.parquet` and `results/fold_info/<model>.csv` exist | `run_model(..., overwrite=True)`, or delete the two files |
| Allocation plans (notebook 10) | the three `results/allocation/<setting>_*` files exist | `OVERWRITE = True` in the setup, or delete the files; from scratch a few minutes |
| Prescriptive allocation (notebook 12) | the saved models and plans in `results/allocation/prescriptive_final/` exist (only missing plans are solved) | `OVERWRITE = True` in the setup, or delete the files; from scratch about 30–40 minutes, mostly the need forests and the held-out-city models |
| Sparse regression solves (notebook 06) | same as above; from scratch they take about 4.5 hours (288 solves of up to 60 seconds), plus about 30 minutes for `sparse128c_k40` and 25 for the Part D diagnostics | same as above; the solver traces with `solver_traces(df, overwrite=True)` |

## Task 3: evaluation splits (agreed 14 Nov 2026)

Every model is evaluated on the **same frozen folds**, read from `data/processed/splits_2020.csv` (never re-drawn
inside a notebook). All splits use seed **2026**.

| Column | Rule | Folds | Role |
|---|---|---|---|
| `fold_random` | Random, stratified by metro | 5 | Optimistic upper bound |
| `fold_spatial` | Whole 5 km × 5 km blocks (EPSG:6372), balanced within each metro | 5 | **Main** spatial test |
| `fold_mun` | Whole municipalities (`GroupKFold`) | 5 | Unseen municipality |
| `fold_city` | One metro per fold (0 = Mexico City … 16 = Aguascalientes) | 17 | Unseen city |
| `fold_spatial_10km` | Whole 10 km blocks | 5 | Robustness check only |

Median distance from a test AGEB to the nearest training AGEB grows from about 0.5 km (random) to 1.2 km (spatial),
about 4 km (municipalities) and about 60 km (cities): each split removes more of the help from nearby neighborhoods.

**Rule for tuning (task 5).** Hyperparameters are chosen only on the training part of each outer fold, with the
**same kind** of split inside it: random → `KFold(5)`; spatial → `GroupKFold(5)` on `block_id`; municipalities →
`GroupKFold(5)` on `cve_mun`; cities → `GroupKFold(4)` on `metro_id` over the 16 training metros. The function
`inner_cv` in `02_splits.ipynb` (section 10) does this.

**Reporting.** Pooled scores in the city split are dominated by Mexico City (32% of AGEBs), so also report each
city's score on its own.

## Task 4: the 2010 index and the pairing

- **Source:** CONAPO, *Índice de marginación urbana por AGEB 2000–2010*, saved as `data/raw/conapo/IMU_2000_2010.csv`.
  2010 has 43,640 AGEBs nationally and about 15,140 in our 177 municipalities.
- **Direction:** in 2010, higher `IMU` = **more** marginalized. We use `im10_aligned = −IMU` (higher = better).
- **Scale and method differ** from 2020 (10 indicators instead of 11, different scale): compare **ranks within a
  metro** or fit a line, never raw values.
- **Match, step 1: by code.** 84.5% of 2020 AGEBs (14,672) have the same code in 2010 (about 95% in Mexico City,
  about 65% in Querétaro).
- **Match, step 2: by boundaries** (`USE_2010_POLYGONS = True`). INEGI's 2010 AGEB outlines are laid over the 2020
  ones (both in EPSG:6372). The two maps line up well (median overlap 0.99 for same-code AGEBs).
  - Same code, outline changed a lot (IoU < 0.8): `same_key_changed`, 630 AGEBs. They keep their 2010 value, flagged.
    146 of them have IoU < 0.5, i.e. the code now covers mostly different land; consider excluding them in task 5.
  - New code, but at least 50% of the area was inside 2010 AGEBs (mostly splits of old AGEBs): `overlap`, 451 AGEBs.
    They get the area-weighted average of the 2010 AGEBs underneath.
- **Result:** 87.1% of AGEBs (15,123) have a 2010 value: `exact` 14,042 · `same_key_changed` 630 · `overlap` 451.
  The other 2,234 are `new`: neighborhoods built after 2010, mostly on the edges of fast-growing cities.
- **Rank comparison:** Spearman between 2010 and 2020 is 0.91 pooled (median 0.90 across metros).
- **Reproducibility:** the boundary step uses geometry calculations whose last decimals depend on library versions,
  so the pairing fingerprint can differ between machines. Check the `match_type` counts above instead.
- **2010 prediction baseline:** inside each training fold, fit `im_2020 ~ im10_aligned` on AGEBs with a 2010 value;
  score only on AGEBs with a 2010 value and report that share. *Kept in notebook 04 as a check of the harness.*
- **`census_2010`, the 2010 census for every AGEB** (section 8.1): the AGEB's own `im10_aligned`, or, for the 2,234
  AGEBs created after 2010, the inverse-distance average of the 5 nearest AGEBs of its metro with a 2010 value
  (median distance 1.2 km). It ranks the new AGEBs much less well than an own value ranks the others (Spearman 0.56
  against 0.91). This is the 2010 baseline of notebook 05, scored on all AGEBs.
- **2010 targeting baseline (allocation):** need = 1 − `im10_pct_metro`; AGEBs without a 2010 value get no priority.
  *Open decision: `census_2010` estimates those AGEBs from their neighbors instead; one convention should be used for
  both prediction and allocation.*

## Task 5: the evaluation harness

`04_eval_harness.ipynb` documents and checks `src/evaluate.py`.

- **Same folds, same tuning, same scores for every model.** `run_model` fits each model 32 times (5 random + 5
  spatial + 5 municipal + 17 city folds), tunes it on the inner split of `inner_cv`, checks that no AGEB is in both
  training and test, and saves the predictions. If the files exist, it only loads them (`overwrite=True` refits).
- **Scores** (`score`), computed on the pooled test predictions of each split:

  | Column | Meaning |
  |---|---|
  | `R2` | share of the variance of `im_2020` explained |
  | `MAE`, `MAE_in_SD` | mean absolute error in index points, and divided by 4.635 |
  | `n_scored`, `share_scored` | AGEBs with a prediction (below 100% only for models that return NaN) |
  | `R2_fold_sd` | spread of the R² across folds |
  | `R2_within_city_median` | R² inside each metro, median over the 17: does the model rank neighborhoods *within* a city? |

  `subset="has_2010"` or `"new"` scores only AGEBs with or without a 2010 value; `score_by_city` gives each metro.
- **Checks.** Predicting the training mean gives R² ≈ 0 in every split. The 2010 line of notebook 03, run through the
  harness, reproduces its numbers exactly (R² 0.781 / 0.781 / 0.780 / 0.778).
- **Reading MAE.** The index sits mostly between 118 and 125 in our sample. Predicting the average everywhere gives an
  MAE of 2.4 points (0.52 SD); the best satellite model 1.56 (0.34 SD); the 2010 value of the same AGEB 0.96 (0.21 SD).

## Task 6: baselines (findings, 21 Nov 2026)

`05_baselines.ipynb`. All numbers are R² on all 17,357 AGEBs unless stated.

**What was tested.**

| Group | Models |
|---|---|
| No satellite | `coords` (boosting on longitude, latitude), `density` (boosting on log density), `municipal` (line on the 2020 municipal index), `census_2010` (line on the 2010 census, below) |
| Satellite | `ridge_mean64` (64 means; the pilot's model), `ridge`, `lasso`, `rf`, `boosting` (128 features: 64 means + 64 standard deviations) |
| Satellite + census | `ridge_census`, `boosting_census`: 128 features + `census_2010`, for the satellite models best in at least one split |

**`census_2010`, the old census for every AGEB.** The AGEB's own 2010 value when it existed in 2010 (87.1%);
otherwise the inverse-distance average of the 2010 values of the 5 nearest AGEBs of its metro (median distance
1.2 km). It is defined in `03_pair_2010.ipynb` (section 8.1) and saved in `ageb_2010_pairing.csv`, so that prediction
and allocation can share one definition of the 2010 status quo.

**Results** (R², all AGEBs):

| Model | random | spatial | municipalities | cities |
|---|---|---|---|---|
| `coords` | 0.46 | 0.29 | 0.00 | −1.87 |
| `density` | 0.01 | 0.01 | −0.00 | −0.02 |
| `municipal` | 0.19 | 0.19 | 0.19 | 0.18 |
| `census_2010` | 0.66 | 0.66 | 0.66 | 0.66 |
| `ridge_mean64` | 0.44 | 0.42 | 0.33 | 0.29 |
| `ridge` | 0.49 | 0.48 | 0.41 | **0.38** |
| `lasso` | 0.49 | 0.48 | 0.41 | 0.33 |
| `rf` | 0.52 | 0.48 | 0.41 | 0.33 |
| `boosting` | **0.58** | **0.53** | **0.44** | 0.33 |
| `ridge_census` | 0.71 | 0.71 | 0.69 | 0.67 |
| `boosting_census` | **0.75** | **0.72** | **0.70** | **0.68** |

**Findings.**

1. **The satellite beats every rule without imagery** in the honest splits. Location looks good only in the random
   split, where each test AGEB has neighbors in training, and collapses for unseen cities. Density explains nothing.
2. **Which satellite model is best depends on the split.** Boosting wins when the test area has neighbors in training;
   ridge is the most robust for an unseen city. The standard deviations add 0.05–0.08 to ridge in every split.
3. **The 2010 census vs the satellite** (spatial split):

   | | AGEBs with a 2010 value (15,123) | AGEBs created after 2010 (2,234) |
   |---|---|---|
   | `census_2010` | **0.78** (own value) | 0.33 (neighbors' value) |
   | `boosting` | 0.54 | **0.50** |
   | `boosting_census` | **0.79** | **0.53** |

   Where the AGEB existed in 2010, its own old value is hard to beat, and the satellite adds little (it even lowers
   R² slightly for unseen cities: 0.75 against 0.78). Where the AGEB is new, the satellite clearly beats the
   neighbors' 2010 value, which on average *underestimates* the conditions of the new AGEBs. Satellite + census is
   the best baseline overall, and almost all its gain comes from the 12.9% of AGEBs the 2010 census misses.
4. **Inside each city** (median within-city R², spatial): satellite 0.44, census 0.61, satellite + census 0.67,
   location 0.11, municipal index ≈ 0. The satellite ranks best where neighborhoods differ most (Spearman 0.82 between
   a metro's spread of the index and its R²); low scores in uniform metros (Aguascalientes, Monterrey, Saltillo) say
   more about how little there is to rank than about the model.
5. **Go/no-go: go.** `ridge_mean64` scores 0.41 on Mexico City with spatial blocks (pilot: 0.46); the satellite beats
   the rules without imagery; it keeps R² 0.38 in a city never seen in training.

**Framing for the paper.** The satellite does not replace a census where one exists. Its value is in the places the
last census missed, the newest neighborhoods, and combined with the old census it gives the best estimate for every
AGEB.

**Open decision.** `census_2010` assumes a planner knows the new AGEBs exist and estimates them from their neighbors;
the current targeting convention gives them no priority. One definition should be chosen and used in both
prediction and allocation.

## Task 7: sparse regression (findings, 22 Nov 2026)

`06_sparse_regression.ipynb`. All numbers are R² on all 17,357 AGEBs unless stated.

**The problem.** Choose exactly the best k features (k = 5, 10, 20) for a ridge regression:
minimize training error + λ‖β‖² subject to at most k nonzero coefficients. The constraint gives sparsity, the ridge
term robustness (ridge is a regression protected against feature perturbations; λ is tuned on the inner split).
Solved with Gurobi as a mixed-integer program built on XᵀX/n, so its size does not depend on the number of AGEBs.

**Choices, and why.**

| Choice | Why |
|---|---|
| Indicator constraints (z = 0 ⇒ β = 0), not big-M | Tested on one fold: a tight big-M proved k = 10 optimal in 12 s but cut off the best model for k = 20; a guaranteed big-M is too loose here (small λ). Indicator constraints never cut off the best model. |
| Warm start: ridge refit on the k largest ridge coefficients | Gives the solver a good first solution, and is the obvious heuristic: the solver's improvement over it measures what optimization adds. |
| `MIPFocus = 3` | Good solutions come fast; the time goes into proving them. This setting raised the lower bound faster (gap 6.1% → 3.8% for k = 10 in 60 s, same solution). |
| 60 seconds per solve, gaps reported | The best subset appears in the first seconds and never changes; doubling the time from 30 to 60 s closed the gaps by only 0.2–2.4 points. More time would buy a stronger certificate for the same predictions. |
| Lasso at the same k as comparison | Same k, same penalty, same refit: only the way features are chosen differs. |

**Three candidate sets.**

| Part | Candidates | Models |
|---|---|---|
| A | 64 embedding means | `sparse_k*`, `lasso_k*` |
| B | 128 features (means + standard deviations) | `sparse128_k*`, `lasso128_k*` |
| C | 128 features + `census_2010`, as one more candidate (not forced in) | `sparse128c_k*`, `lasso128c_k*` |

**Results** (R², spatial split / held-out cities; solver: median gap, 32 solves each):

| k | Part A, 64 means | Part B, 128 features | Part C, 128 + census |
|---|---|---|---|
| 5 | 0.27 / 0.10 (all proven optimal) | 0.32 / 0.14 (gap 11%) | 0.68 / 0.66 (gap 1%) |
| 10 | 0.35 / 0.19 (gap 2.6%) | 0.39 / 0.20 (gap 11%) | 0.69 / 0.64 (gap 6%) |
| 20 | 0.40 / 0.30 (gap 1.1%) | 0.43 / 0.29 (gap 7%) | 0.70 / 0.66 (gap 4%) |
| reference | `ridge_mean64` 0.42 / 0.29 | `ridge` 0.48 / 0.38 · `boosting` 0.53 / 0.33 | `census_2010` 0.66 / 0.66 · `ridge_census` 0.71 / 0.67 · `boosting_census` 0.72 / 0.68 |

**Findings.**

1. **Exact selection beats the lasso.** With the same k, the exact choice has a lower training objective in all 288
   folds and almost always a higher test R² (e.g. 0.35 against 0.27 with 10 of the 64 means, spatial). The lasso path
   adds features one at a time and cannot find features that work well together.
2. **The solver finds the best subset quickly and spends its time proving it.** With 64 means, k = 5 is proven optimal
   in about 14 s and k = 10, 20 stop within 1–4%; with 128 features the gaps are 7–11%.
3. **A third of the means matches all of them:** 20 of the 64 means reach the accuracy of ridge on all 64 (0.40 against
   0.42 spatial, 0.30 against 0.29 for held-out cities). With 128 features, sparse models stay below full ridge and
   boosting: the information in the standard deviations is spread out.
4. **The 128 features help most with few features** (+0.05 at k = 5 and 10, spatial) and not for held-out cities at
   k = 10 and 20 (±0.01, which is noise in that split).
5. **Given the census as a candidate, the solver chooses it in every fold.** A few satellite features then add to it
   almost only where it is missing: on the AGEBs created after 2010, R² rises from 0.33 to 0.46 with 19 features
   (`ridge_census` 0.50, `boosting_census` 0.53). With 19 features the sparse model gets about 80% of ridge's gain
   over the census and 60% of boosting's: **it is the readable model, not the most accurate one.**
6. **A stable core of features.** Without the census: A46, A52, A17, A14 and the spread of A14 (`sd_A14`) are chosen in
   nearly every fold. With the census, the complementary features are different (`sd_A14`, A34, A21, A06, A61), a
   plausible sign that they carry what the 2010 census misses (an interpretation, not shown by the model).

**Decision recorded in the notebook.** For Part C, a rule was set before seeing Part B (use 128 features only if they
beat the 64 means by 0.03 R² in both the spatial and the city split). It held only for k = 5. The rule was relaxed
after seeing the results, and the notebook says so: the city-split differences were ±0.01, within the noise of that
split (fold-to-fold standard deviation 0.2–0.8), and the 128 features match the other census models.

### Why the sparse models fall short (notebook 06, Part D, 23 Nov 2026)

**Reference setting from here on: 128 features + `census_2010`,** with `ridge_census` and `boosting_census` as the
full models. With the census, the satellite features matter almost only on the 2,234 AGEBs created after 2010 (13% of
the sample); on the others every model stays at the census's 0.78. So the gaps below are on those **new AGEBs**.

**The gap, split in two** (R², new AGEBs, spatial split / held-out cities):

| Model | R² | What it isolates |
|---|---|---|
| `census_2010` alone | 0.33 / 0.33 | |
| sparse, best 20 (`sparse128c_k20`) | 0.46 / 0.43 | |
| sparse, best 40 (`sparse128c_k40`) | 0.48 / 0.46 | more features, still linear |
| PCR, 40 components + census (`pcr128c_r40`) | 0.43 / 0.41 | a few rotated directions instead of bands |
| boosting on the sparse model's 20 features (`boosting128c_sel20`) | 0.51 / 0.43 | nonlinear shape, same features |
| boosting, census + 19 random features (`boosting128c_rand20`) | 0.46 / 0.42 | the choice of features |
| `ridge_census` (all 128 + census) | 0.50 / 0.47 | |
| `boosting_census` (all 128 + census) | 0.53 / 0.47 | |

Over all AGEBs the differences are small: the sparse model with 20 features is 0.01 below `ridge_census`, with 40
features at most 0.004.

**Findings.**

1. **The gap to ridge is a spread signal.** It shrinks as k grows (40 features come within 0.01 of ridge, 20 leave
   0.03), and it is not in the main directions of the embedding: principal components do worse than bands at every
   size (40 components 0.43 against 0.48 for 40 bands). Caveat: PCA ignores the target; supervised directions (PLS)
   were not tested.
2. **Dropping features never helps.** No k beats ridge in any split, not even in held-out cities; the tuned lasso of
   notebook 05 says the same (where it drops features, in held-out cities, it falls to 0.33 against 0.38 for ridge).
   With 14,000 training AGEBs and 129 features, ridge has little to overfit.
3. **The gap from ridge to boosting is nonlinearity, and it does not transfer.** Boosting on the sparse model's 20
   features (0.51) already beats ridge on all 128 (0.50) in the spatial split; in held-out cities the shape adds
   nothing (ridge = boosting = 0.47). The two gaps are not additive: depending on the order, features account for
   0.02–0.03 and the shape for 0.035–0.045.
4. **The choice of features matters:** boosting on 19 random features plus the census falls to 0.46, against 0.51 on
   the sparse model's choice.
5. **k = 40 is easier for the solver than k = 20:** median gap 1.5% (max 1.8%) against 3.9%, census chosen in every
   fold.

**For the paper.** Sparse regression is the optimization result: exact selection clearly beats the standard
heuristic, and it measures how concentrated the signal is. It is **not** a much more readable predictor: matching
ridge takes about 40 bands with no published meaning, which qualifies finding 5 above ("the readable model"). Its
interpretive value is the stable core of features. For prediction and allocation, `ridge_census` and
`boosting_census` remain the models; for a new city, ridge (linear, all features) transfers at least as well as
boosting.

## Tasks 8–9: median, robust and stable regression (findings, 23 Nov 2026)

`07_median_robust.ipynb`, `08_stable.ipynb`, `09_stable_cities.ipynb`. All numbers are R² on all 17,357 AGEBs unless
stated. Every model is run through the harness on the **128 satellite features** and on **128 features + `census_2010`**,
like the baselines and sparse regression.

**The methods.** All are linear in the standardized features, like ridge; they differ in what they minimize.

| Model | Minimizes | Protects against | Tuned on the inner split |
|---|---|---|---|
| median (`median`) | mean absolute error + α‖β‖₁ | a few AGEBs with extreme values pulling the fit | α ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1} |
| robust (`robust`) | the squared error in the worst case when every feature of every AGEB may be off by ρ standard deviations, which equals Σ(\|rᵢ\| + ρ‖β‖₁)² (Bertsimas & Copenhaver) | noise in the satellite features | ρ ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1} |
| Huber (`huber`, reference) | squared error for small errors, absolute for large ones + ridge penalty | outliers (standard method) | α ∈ {0.001, 0.1, 10} |
| stable (`stable`) | squared error on the hardest `k_frac` share of training AGEBs + λ‖β‖² (Bertsimas & Paskov) | results that depend on which AGEBs are in training | `k_frac` ∈ {0.5, 0.7, 0.9}, λ ∈ {0.1 … 1,000} |
| stable over cities (`stable_cities`) | the sum of per-city mean squared errors over the hardest `k_frac` share of training cities, each city weighted equally | large differences between cities | `k_frac` ∈ {0.5, 0.75, 1}, λ ∈ {0.0001 … 0.1} |

**Solver.** The exact problems are linear or conic programs; an exact LP takes about 90 s per fit with 14,000 AGEBs and
the harness needs hundreds of fits. The absolute values (or the "if positive" of stable regression) are smoothed very
slightly and solved with L-BFGS, under a second per fit. Checked in each notebook: median regression matches the exact LP
(HiGHS) within 0.03 index points on average (max 0.33, against a label SD of about 3); robust regression with ρ = 0 equals
least squares; stable regression with `k_frac` = 1 equals ridge, and at `k_frac` < 1 equals ridge refit on its own hardest
group (the optimality condition).

**Results** (R², spatial split / held-out cities):

| Model | Satellite only | Satellite + census |
|---|---|---|
| `ridge` (notebook 05) | 0.48 / 0.38 | 0.71 / 0.67 |
| `boosting` (notebook 05) | 0.53 / 0.33 | 0.72 / 0.68 |
| median | 0.47 / 0.32 | 0.70 / 0.66 |
| robust | 0.48 / 0.34 | 0.71 / 0.68 |
| Huber | 0.47 / 0.28 | 0.70 / 0.68 |
| stable | 0.48 / 0.37 | 0.71 / 0.67 |
| stable over cities | 0.46 / 0.32 | 0.70 / 0.66 |

**Findings.**

1. **None of the three methods beats the baselines.** Robust and stable regression land on ridge; median and Huber
   slightly below it, most for held-out cities. With the census, every linear model is within 0.01 of `ridge_census`,
   and `boosting_census` stays the best.
2. **Median regression is more optimistic about the poorest AGEBs.** On *Alto*/*Muy alto* AGEBs every model predicts
   better conditions than the truth; median makes it worse (mean error +0.71 SD against +0.62 for ridge, spatial).
   The label has a long tail on the marginalized side, so among AGEBs that look alike the median is better off than the
   mean. One exception: on AGEBs with a 2010 value, `median_census` is the best model (0.79 spatial, 0.77 held-out cities,
   against 0.78 and 0.75 for `ridge_census`), but it is worse on the AGEBs created after 2010 (0.44 against 0.50).
3. **A pessimistic quantile removes that bias, not the ranking problem.** Quantile regression at the 25th percentile
   cuts the over-prediction of *Alto*/*Muy alto* AGEBs to +0.29 SD, and to **+0.07 SD with the census** (ridge +
   census: +0.31). It finds the same share of them among its predicted poorest (56%; 71% with the census) and has a
   lower R² by design (0.33; 0.64 with the census). Useful for a cutoff rule ("fund every AGEB predicted below X"), not
   for a ranking rule.
4. **Robust regression protects against noisy features only when ρ is chosen for the noise.** Tuned on clean data it
   picks ρ = 0.001–0.01 and equals least squares. With noise of 0.25 SD added to the test features, ρ = 0.01 keeps R²
   at 0.42 against 0.30 for ρ = 0, at a cost of 0.02 on clean data (the price of robustness). Choosing ρ on noisy
   validation data selects ρ = 0.01 (0.42 under noise against 0.35 when tuned on clean data), but **ridge with its
   penalty chosen the same way does as well** (0.43): ridge is itself a robust regression. With the census, noise barely
   matters (0.69–0.70 under noise).
5. **Stable regression equals ridge.** The tuning chose `k_frac` = 0.9 in every split; accuracy, spread across folds
   (city split: 0.143 against 0.140) and worst city (Aguascalientes, about 0) are those of ridge. The variability of the
   city split comes from cities being different, not from the training sample.
6. **Stable regression over cities does worse.** It helps the two hardest cities for ridge (Aguascalientes +0.08,
   Monterrey +0.09) but hurts others badly (Tijuana 0.20 → −0.75, Mexicali, Culiacán): mean R² over the 17 held-out
   cities 0.19 against 0.29. Weighting every city equally (`ridge_citybalanced`) is what hurts; the focus on the hardest
   cities only recovers a little of it.
7. **For targeting, the census matters more than the method.** Share of *Alto*/*Muy alto* AGEBs among each model's
   predicted poorest 13.9% (spatial): satellite-only models 56–59%, `census_2010` alone 70%, any model with the census
   71–72%.

**For the paper.** The course methods each address a problem that turns out to be small in this data, so they match
ridge but do not beat it: median and Huber resist the most marginalized AGEBs, which are the ones the program is about;
the test features come from the same year as the training features, so there is little noise for robust regression to
protect against (it does help under added noise, as ridge does); and
with 14,000 training AGEBs the training sample is stable. The results that carry into the allocation are the pessimistic
quantile model (less optimistic about the poorest AGEBs, with the census) and the price-of-robustness curve.

## Tasks 10–11: allocation from point predictions (findings, 25 Nov 2026)

`10_allocation_point.ipynb`. The question: **does the better prediction of satellite + census turn into a better
allocation of the budget**, and if not, why?

**The model.** Each AGEB gets a whole project or none (binary knapsack, Gurobi):

| Element | Value |
|---|---|
| Objective | max Σ `P_i · max(0, T − predicted im_2020_i) · z_i`: the predicted gap below `T = 118.609` (CONAPO's *Alto*/*Medio* boundary), weighted by population |
| Cost | `c_i = c0 + P_i`, `c0` = 2,570 (median population): for a median AGEB, half fixed, half per resident (hypothetical units) |
| Budget | `B = s · Σ c_i`, `s` = 5, 10, 15% of the cost of funding every AGEB, one national budget for the 17 metros |
| Rules fixed before the results | AGEBs with zero predicted gap are not eligible; the budget is a ceiling; exact solutions (`MIPGap = 0`) |
| Plans | `census_2010`, `ridge_census`, `boosting_census` (held-out predictions, spatial blocks and held-out cities); `population` (same need for every AGEB); the **oracle** (true 2020 index) |
| Score | the value of each plan under the **true** 2020 gap, as % of the oracle's |

This is a retrospective simulation: costs and weights use 2020 population and boundaries. The AGEBs with a positive
predicted gap cost 10.5–12.6% of the total, so the budget binds at 5% and 10%; at 15% every plan funds all the AGEBs
its model predicts below `T`.

**Results** (% of the oracle, budget 10%):

| Plan | Spatial blocks | Held-out cities | Alto/Muy alto residents covered (spatial / cities) |
|---|---|---|---|
| oracle (2020 truth) | 100 | 100 | 83% / 83% |
| `census_2010` | 82.4 | 82.6 | 64% / 64% |
| `ridge_census` | 82.6 | 80.0 | 64% / 59% |
| `boosting_census` | 82.2 | 77.8 | 62% / 55% |
| `population` | 14.0 | 14.0 | 18% / 18% |

**Findings.**

1. **The better prediction does not become a better allocation.** With spatial blocks the satellite plans are within
   ±0.3 points of the census plan at 5% and 10%; for held-out cities they are 1.7–7.7 points worse at every budget.
   Most of the loss in held-out cities comes from one metro: Mexico City accounts for −1.3 of ridge's −2.6 points and
   −5.1 of boosting's −4.9; the other metros are within ±0.4 (Mérida −1.2 for ridge).
2. **Part of the R² gain disappears once AGEBs are weighted by population**, as the allocation does: over all AGEBs,
   +0.03 (ridge) and +0.05 (boosting) with spatial blocks instead of +0.05 and +0.06; −0.01 and +0.01 for held-out
   cities. New AGEBs are 12.9% of AGEBs but 6.7% of residents.
3. **Why, from the most general reason to the most specific.**
   - **Under every need, the plan is decided on AGEBs that existed in 2010.** They are 84–94% of the AGEBs competing
     for the budget, and there the satellite model repeats the census's errors (correlation 0.85–0.90): its
     population-weighted error in predicted need is about the census's with spatial blocks (−3% to +2%) and larger for
     held-out cities (+2% to +15%). Its error reduction is on new AGEBs (−17% to −27% among the candidates), which are
     few among the AGEBs that compete.
   - **With the gap, most of the distance to the oracle is need no plan can see.** 15–23% of the true weighted gap is
     in AGEBs predicted above `T`, against 1–5% that is eligible but unfunded. The satellite does not reduce it (15–17%
     with spatial blocks) and increases it for held-out cities (20–23% against 15%).
   - **The swaps cancel.** The satellite changes a quarter to a third of the plan, but the AGEBs it adds and drops are worth
     about the same (ridge, spatial: +3.1 and −2.9 points).
4. **The satellite helps new AGEBs, at the expense of old ones.** Coverage of the gap of new AGEBs rises from 55%
   (census) to 60–67%; coverage of old AGEBs, which hold 89% of the weighted gap, falls slightly (84% to 82–84%
   spatial; 78–81% for held-out cities).
5. **The conclusion holds under every sensitivity** (10%): gain between −1.1 and +1.4 points with spatial blocks and
   about zero or negative for held-out cities.
   - **Linear and squared need**, `max(0, U − IM)` and its square, with `U = 126` (the largest index predicted from the
     2010 census alone, the same for every plan): the satellite's best results (up to +1.4), still zero or negative for
     held-out cities. Here the census also covers more of the new AGEBs' need (linear 16% against 12–14%), because its
     neighbor fill predicts the less marginalized new AGEBs as poorer than they are (mean error −1.7 against −1.0).
   - **`U` is a policy choice.** "Turning the index around" adds `U · P_i` to every AGEB's value: from `U` = 126 to 135,
     population alone goes from 64% to 89% of the linear oracle and the census plan's Alto/Muy alto coverage falls from
     63% to 49%, while the satellite's gain stays within ±1.4 points.
   - **Per-metro budgets** (each metro gets 10% of its own cost) cost every plan about 2 points and lower the oracle's
     Alto/Muy alto coverage from 83% to 67%; metros with little need leave money unused (the census plan spends 82%).
   - **Fixed cost** (0.25× and 2× the median) and a spend tie-break do not change the result.
6. **Solver.** Every plan that uses a prediction and every oracle was solved to proven optimality; two knapsacks of the
   population-only reference stopped at the 60-second limit (gaps 0.09% and 0.002%).

**For the paper.** Better R² is not the target: what matters is the error on the AGEBs that compete for the budget,
weighted by population, and with a threshold, whether an AGEB is predicted on the right side of it. On those AGEBs the
satellite + census model mostly reproduces the census, and in cities it has not seen it adds error. The choice of
need, of `U` and of how the budget is split across metros changes **who** is funded far more than the choice of model.
The invisible need (15–23% of the gap) is what accounting for prediction uncertainty in the decision would target.

## Task 12: prescriptive allocation (findings, 26 Nov 2026)

`12_allocation_prescriptive.ipynb`. Notebook 10 found that point predictions hide real need: an AGEB predicted just
above `T` gets zero need, so no plan can fund it, and 15–23% of the true weighted need is "invisible". We account for
the prediction uncertainty in the decision with stochastic optimization, solved by **residual-forest SAA**, without
changing the costs, budgets or scoring.

**The problem: a stochastic knapsack.** Notebook 10 solves a deterministic problem: each predicted index is treated
as the truth. Here the true 2020 index `IM_i` is unknown when deciding, a random variable given what we know about the
AGEB (`x_i`), and we choose the plan that maximizes the **expected** true value (stochastic optimization):

$$\max_{z \in \{0,1\}^n} \; \mathbb{E}\Big[\sum_i P_i \, \max(0,\, T - IM_i) \, z_i \;\Big|\; x\Big]
\qquad \text{s.t.} \qquad \sum_i (c_0 + P_i)\, z_i \le B,$$

with `c0 = 2,570` and `T = 118.609`, the costs and budget of notebook 10. We solve it by **sample average
approximation (SAA)**: the expectation is replaced by an average over scenarios of the true index, `ŷ_i + r_j`, built
from the model's out-of-sample errors `r_j` on AGEBs similar to `i` (below). Because the objective is linear in `z` and
adds up AGEB by AGEB, the expectation can be taken one AGEB at a time: the SAA problem is the knapsack of notebook 10
with each AGEB's need replaced by its average over the scenarios, `n̂_i ≈ E[max(0, T − IM_i) | x_i]`, solved exactly
with Gurobi. Point prediction is the special case of a single scenario per AGEB (zero error). Because need is bent at
`T`, the average need is larger than the need of the average prediction for AGEBs near the threshold: exactly the
invisible need. Every plan is scored with the true 2020 need as % of the oracle. Budgets are 5, 10, 15, 20 and 30% of
the cost of funding every AGEB; evaluation uses the spatial and city folds.

**Residual-forest SAA** (sample average approximation).

1. A boosting model gives the point prediction `ŷ_i`. Inside each outer training fold, inner cross-validation gives
   honest residuals `r_j = IM_j − ŷ_j` on AGEBs the model did not see; the outer test labels are never used.
2. A random forest (100 trees, leaves of at least 100 AGEBs) is trained on those residuals, with the residual and its
   absolute value as targets, so it groups AGEBs whose errors are similar in direction and size. Inputs: the
   information set and the point prediction.
3. For a test AGEB, each tree's leaf `L_k(i)` holds the training AGEBs that look like it, and
   `n̂_i = (1/K) Σ_k mean over j in L_k(i) of max(0, T − ŷ_i − r_j)`, computed exactly (no random scenarios). These
   are the course's predictive-to-prescriptive forest weights (Bertsimas & Kallus), applied to the residuals: the
   point prediction stays, and only "who has similar errors" is learned.

Two information sets, with the same algorithms: **census** (2010 value, how it was matched, population, area and
density) and **census + satellite** (the same plus the 128 embedding features; five principal components of the
means and the average variability for the residual forest). Every gain is measured against **census point +
completion**: the census plan of notebook 10, with the money it leaves unused spent on the AGEBs predicted closest
above `T`. Without completion, point plans leave 16–63% of the budget unused from 15% on, and any method that spends
it would look better.

The method is used with fixed settings. Simpler versions (one pool of residuals; groups by new/old and distance to
`T`) and need forests with population weights were also tested and did worse; they are in the notebook's appendix and
in `exploration/`. In the exploration, the comparison fixed in advance (tuned residual-forest SAA, census + satellite,
held-out cities, 10%) gave −0.69 points [−1.76, +0.32], and tuning did not beat the fixed settings.

**Results** (% of the oracle; budgets 5 / 10 / 15 / 20 / 30%):

| Plan | Spatial blocks | Held-out cities |
|---|---|---|
| Census point (no completion) | 79.7 / 82.4 / 85.3 / 85.3 / 85.3 | 79.7 / 82.6 / 84.9 / 84.9 / 84.9 |
| Census point + completion | 79.7 / 82.4 / 89.1 / 92.7 / 97.1 | 79.7 / 82.6 / 88.8 / 92.6 / 97.0 |
| Census, residual-forest SAA | 78.3 / 82.0 / 89.3 / 92.8 / 97.0 | 77.7 / 81.6 / 88.4 / 92.7 / 96.7 |
| **Census + satellite, residual-forest SAA** | **80.2 / 83.9 / 89.8 / 93.7 / 97.7** | 77.6 / 81.9 / 88.2 / 93.0 / 97.3 |

**Findings.**

1. **Uncertainty differs across AGEBs.** New AGEBs have prediction errors 2.5–2.8 times as spread out as old ones
   (standard deviation 3.3–3.8 against 1.3–1.4 points). After the prediction itself, the forest separates AGEBs mainly
   by the distance of the 2010 census match, the 2010 value, population and new/old status; the satellite summaries
   matter little.
2. **Accounting for uncertainty improves the same model.** Residual-forest SAA beats the point + completion plan of
   its own boosting model in 19 of 20 settings (two information sets, two splits, five budgets), by 0.1 to 3.4
   points. Its estimate of need is the closest to the truth of every method tried: population-weighted R² of the need
   0.611 (spatial) and 0.568 (cities), against 0.565 / 0.518 for boosting + census point and 0.543 / 0.544 for census
   point.
3. **It reaches new AGEBs without losing old ones.** At 10%, with census + satellite, it covers 74.5% / 65.9% of the
   true weighted need of new AGEBs (spatial / cities), against 54.5% / 55.5% for census point + completion, while
   old-AGEB coverage falls only from 84.0% / 84.1% to 83.1% / 82.1%. New AGEBs hold about 11% of the weighted need, so
   this large subgroup gain becomes a small national one.
4. **It does not reliably beat the census.** With census + satellite it is above census point + completion at every
   spatial budget (+0.5 to +1.5 points), but below at 5–15% for held-out cities and about level at 20–30%. The
   bootstrap intervals over metros include zero (at 10%: +1.48 [−0.21, +3.32] spatial, 9 of 17 metros won;
   −0.61 [−2.23, +1.31] cities, 4 won).
5. **The satellite adds a little, only with spatial blocks.** Census + satellite against census, same method:
   +0.5 to +1.9 points spatial, −0.2 to +0.6 for held-out cities.
6. **Solver and limits.** Largest optimality gap 0.01%; budget, oracle and finite-score checks pass. Costs are
   hypothetical and use 2020 population and boundaries. The bootstrap resamples the 17 metros' contributions to fixed
   plans (2,000 draws), not the fitting or optimization. The folds were also used while exploring the methods, so
   small gains are not independent confirmation.

**Outputs** (`results/allocation/prescriptive_final/`): point predictions and residuals (`point_*.pkl`), residual
forest scores (`resforest_*`), plans (`plans_*.pkl`), and `results.csv`, `comparisons.csv`, `need_r2.csv` and
`city_by_city.csv`.

**For the paper.** Residual-forest SAA is the right way to use prediction uncertainty here: it learns where the
uncertainty is, improves every model it is applied to, and reaches new AGEBs without losing old ones. But the 2010
census already carries most of the information the population-weighted decision needs, so the best prescriptive plan
only ties census point prediction + completion. Its main value is the diagnosis: the uncertainty is concentrated on
new AGEBs and on census values borrowed from distant neighbors, which hold a small share of the need.

# Using Satellite Data to Guide Infrastructure Investment in Mexico

**Authors:** Anna Andriiko ([@annaandriiko1](https://github.com/annaandriiko1)) and Beatriz Leao Braga Nogueira ([@blnogueira](https://github.com/blnogueira))

Course project for *15.095 Machine Learning under a Modern Optimization Lens*, MIT, Fall 2026.

Mexico measures how marginalized each urban neighborhood is only once a decade, with the census. We ask whether
satellite imagery can fill the gap between censuses, and whether better predictions lead to better spending decisions.

1. **Prediction.** We predict CONAPO's 2020 urban marginalization index for **17,357 AGEBs** (census neighborhoods,
   50.8 million people) in Mexico's 17 largest metro areas, from Google's **AlphaEarth satellite embeddings** and the
   2010 census. We compare standard baselines with the optimization-based methods of the course: exact sparse
   regression, median, robust and stable regression.
2. **Allocation.** We use the predictions to allocate an infrastructure budget across AGEBs (a binary knapsack solved
   with Gurobi), first from point predictions and then with a prescriptive method that accounts for prediction
   uncertainty (residual-forest sample average approximation).

![Mexico City: the marginalization index (left) and the first three principal components of the AlphaEarth embeddings (right)](figures/mexico_city_label_vs_embeddings.png)

## Main findings

- **Most inequality is within municipalities.** Only 26% of the variance of the index is explained by municipality
  averages: 74% is between neighborhoods of the same municipality, which municipal statistics cannot see.
- **Satellite data predicts marginalization, but does not replace a census.** Satellite features alone reach
  R² 0.53 on unseen spatial blocks and 0.38 in cities never seen in training. Where an AGEB existed in 2010, its own
  2010 census value is hard to beat. The satellite's value is in the **neighborhoods built after 2010**, where it raises
  R² from 0.33 (neighbors' 2010 value) to 0.53 when combined with the census.
- **The optimization methods match, but do not beat, ridge regression.** Exact sparse regression clearly beats the
  lasso at the same number of features, and 20 of the 64 embedding means match ridge on all 64. Median, robust and
  stable regression land within 0.01 of ridge: the problems they protect against are small in this data.
- **A better prediction does not give a better allocation.** At a budget of 10%, the census plan reaches 82.4% of
  the oracle's value and the satellite + census plans 82.2–82.6% (spatial blocks). The plan is decided on AGEBs that
  existed in 2010, where the satellite model mostly repeats the census.
- **Accounting for uncertainty helps where it matters.** Residual-forest SAA improves on the point plan of the same
  model in 19 of 20 settings and covers 74.5% of the need of new AGEBs (against 54.5%) without losing old ones, but it
  does not reliably beat the census plan overall.

## Results

**Prediction** (R², all 17,357 AGEBs; spatial blocks / held-out cities):

| Model | Spatial blocks | Held-out cities |
|---|---|---|
| Municipal index | 0.19 | 0.18 |
| 2010 census | 0.66 | 0.66 |
| Ridge, satellite (128 features) | 0.48 | **0.38** |
| Boosting, satellite | **0.53** | 0.33 |
| Ridge, satellite + census | 0.71 | 0.67 |
| Boosting, satellite + census | **0.72** | **0.68** |
| Sparse regression, best 20 of 128 + census | 0.70 | 0.66 |
| Median / robust / stable regression, + census | 0.70–0.71 | 0.66–0.68 |

**Allocation** (value of each plan under the true 2020 need, % of the oracle, budget 10%):

| Plan | Spatial blocks | Held-out cities |
|---|---|---|
| 2010 census, point prediction | 82.4 | 82.6 |
| Ridge, satellite + census | 82.6 | 80.0 |
| Boosting, satellite + census | 82.2 | 77.8 |
| Residual-forest SAA, satellite + census | **83.9** | 81.9 |
| Same need for every AGEB (population only) | 14.0 | 14.0 |

Every model is evaluated on the same frozen folds, in four settings of increasing difficulty: random, spatial blocks
(5 km × 5 km), whole municipalities, and whole cities.

![The four evaluation splits, shown for Mexico City](figures/evaluation_splits_mexico_city.png)

## Quick start

The environment is defined in `environment.yml` (conda env **`mexico-ageb`**). Create it once:

```bash
conda env create -f environment.yml
conda activate mexico-ageb
python -m ipykernel install --user --name mexico-ageb --display-name "Python (mexico-ageb)"
```

If `conda env create` hangs on "Solving environment" (old Anaconda installs use a slow solver), install
Miniforge (`brew install --cask miniforge`) and run `mamba env create -f environment.yml` instead.

Then:

```bash
conda activate mexico-ageb
jupyter lab                      # open the notebooks in order (kernel "Python (mexico-ageb)"), run all
```

**You do not need Earth Engine or any download to build the dataset.** Everything expensive is already in
`data/processed/`. Earth Engine is called only for AGEBs that are not stored yet; to (re-)extract, authenticate once
with `earthengine authenticate`.

**Model predictions are not included in this repository** (`results/predictions/`, about 60 MB). The first time you
run notebooks 05–08 they fit the models and save the predictions; later runs load them. Notebooks 10 and 12 read those
predictions, so run 05–08 first. Most models take minutes; the sparse regression solves in notebook 06 take about
4.5 hours, and the prescriptive allocation in notebook 12 about 30–40 minutes.

**Gurobi** (`gurobipy`, installed by `environment.yml`) is needed for sparse regression (notebook 06) and for the
allocation (notebooks 10 and 12). The pip package includes a size-limited license, enough for the 64-feature models;
the 128-feature models and the knapsacks over all 17,357 AGEBs need a free academic license (gurobi.com, academic
program), activated once with `grbgetkey`. `pip` installs the newest `gurobipy`, which must match the major version of
your license (e.g. `pip install "gurobipy>=13,<14"` for a version 13 license).

## Notebooks

| Notebook | What it does | Produces |
|---|---|---|
| `01_build_dataset.ipynb` | Metro areas, shared AGEB list, AlphaEarth extraction, drop funnel, exploratory analysis | the files in `data/processed/`, except the two below |
| `02_splits.ipynb` | Four frozen evaluation splits (random, spatial blocks, municipalities, cities), checks, tuning rule | `splits_2020.csv` |
| `03_pair_2010.ipynb` | CONAPO's 2010 index matched to the 2020 AGEBs (by code, then by boundaries), rank comparisons, 2010 baseline | `ageb_2010_pairing.csv` |
| `04_eval_harness.ipynb` | The shared evaluation harness (four splits, R² and MAE), checked against notebook 03 | no data file (documents `src/`) |
| `05_baselines.ipynb` | 11 baselines: no satellite, satellite, satellite + 2010 census | `results/` for 11 models |
| `06_sparse_regression.ipynb` | Best-subset regression with Gurobi (64 means, 128 features, 128 features + census), exact vs lasso, stability, and why the sparse models fall short | `results/` for 31 models, `results/fold_info/sparse_traces.csv` |
| `07_median_robust.ipynb` | Median, robust and Huber regression; error on the most marginalized AGEBs; stress test with noisy features; price of robustness; pessimistic quantile models | `results/` for `median*`, `robust*`, `huber*`, `quantile*` and the noise runs |
| `08_stable.ipynb` | Stable regression over the hardest AGEBs; stability across folds; which AGEBs are hardest | `results/` for `stable*` |
| `10_allocation_point.ipynb` | Budget allocation from point predictions (census, satellite + census, 2020 oracle); why a better prediction does not give a better plan; sensitivities | `results/allocation/` |
| `12_allocation_prescriptive.ipynb` | Prescriptive allocation with residual-forest SAA, against point prediction + completion; coverage of new AGEBs, city-by-city reliability | `results/allocation/prescriptive_final/` |

Run them in order: each notebook reads the files made by the ones before it.

**Notebooks 01–03 are self-contained:** helpers (funnel logger, INEGI download, Earth Engine extraction with
cache) are defined in the notebook, right before the section that uses them. Each data source has a "source card"
in the section that uses it, with the institution, links and known quirks.

**From notebook 04 on, shared code lives in `src/`,** because every model must be evaluated the same way. The
notebooks must be opened from the project root.

| File | What it contains |
|---|---|
| `src/data.py` | Paths, constants (`SEED = 2026`, `IM_SD = 4.635`), feature lists, and `load_table()`: dataset + splits + 2010 pairing (including `census_2010`) in one table |
| `src/evaluate.py` | The harness: `inner_cv`, `run_model` (runs a model on every fold and saves it), `score`, `score_by_city`, `compare` |
| `src/models/baselines.py` | The baselines, in three groups: `NO_SATELLITE`, `SATELLITE`, `SATELLITE_CENSUS` |
| `src/models/sparse.py` | Sparse regression: `best_subset` (the Gurobi model), `sparse_model` and `lasso_k`, `solver_traces`, `selection_frequency`, `jaccard_between_folds`, and the diagnostics `pcr` and `boosting_on_selected` |
| `src/models/robust.py` | Median, robust and quantile regression: `MedianRegression`, `RobustRegression`, `QuantileRegression`, and the noise stress tests |
| `src/models/stable.py` | Stable regression: `StableRegression` (hardest AGEBs) and `StableCitiesRegression` (hardest cities) |
| `src/allocation.py` | Allocation: constants `T = 118.609`, `U = 126`, `BUDGETS`; `NEEDS`, `cost`, `solve_knapsack` (Gurobi, exact), `plan`, `evaluate`, `need_breakdown`, `swaps`, and `load_or_run` (solve once, then load from `results/allocation/`) |

**Adding a model.** A model is any function `fit_predict(train, test, cv, groups) -> (pred, info)`: fit on `train`
only, tune on the inner split `(cv, groups)`, return one prediction per test row and a dict of anything worth keeping
per fold. Put it in the file of its family under `src/models/` and run it with
`run_model("name", fit_predict, load_table())`. Notebook 04, section 9, has a full example.

## The target

- **We predict `im_2020` exactly as CONAPO publishes it: higher = better living conditions** (less marginalized).
  MAE is reported in index points; to express it in standard deviations, divide by **4.635**, the SD over all 50,790
  urban AGEBs.
- **The 2010 index points the other way** (higher = more marginalized). `03_pair_2010.ipynb` flips it; only the
  flipped column `im10_aligned` should be used.
- **In the allocation**, the predicted index is turned into a positive *need*: the gap below CONAPO's *Alto*
  boundary, `max(0, 118.609 − im_2020)`, weighted by population.
- **The 11 indicators behind the index are never used as features:** they *are* the target.

## Data

```
data/
  raw/conapo/     official files, exactly as downloaded            (in git, 40 MB)
  interim/        working leftovers, rebuilt automatically         (not in git)
  processed/      what the notebooks produce and everyone uses     (in git, 41 MB)
results/
  fold_info/      per-fold details of every model                  (in git)
  allocation/     allocation plans and their scores                (in git)
  predictions/    held-out predictions of every model              (not in git: regenerated by notebooks 05–08)
```

**If you only need to model, use `load_table()` from `src/data.py`** (dataset + splits + 2010 pairing in one
table), or read `data/processed/ageb_dataset_2020.parquet` directly.

### `data/raw/conapo/`: official files

| File | Rows | What it is |
|---|---|---|
| `IMU_2020.csv` | 50,790 | **The label.** CONAPO's *Índice de marginación urbana 2020*: one row per urban AGEB in Mexico. |
| `IMM_2020.xlsx` | 2,469 | CONAPO's *Índice de marginación por municipio 2020*, used for the municipal baseline (different scale: compare rankings, not levels). |
| `metropolis_poblacion.csv` | 92 | *Metrópolis de México 2020*: one row per official metro area (population 1990–2020, area, density). |
| `municipios_poblacion.csv` | 421 | Each municipality and the metro area it belongs to. |
| `municipios_tipologia.csv` | 421 | Why each municipality is in its metro (central or outer). Reference only. |
| `IMU_2000_2010.csv` | 116,873 | CONAPO's *Índice de marginación urbana por AGEB 2000–2010* (2000, 2005 and 2010 stacked). **Its index points the other way.** |

We commit these files because gob.mx links break often.

### `data/processed/`: what the notebooks produce

| File | Shape | What it is |
|---|---|---|
| `ageb_dataset_2020.parquet` | 17,357 × 149 | **The modeling table.** One row per AGEB: identifiers, label, geography, municipal index and embeddings. |
| `ageb_sample_2020.csv` | 17,357 × 9 | **The shared AGEB list**: code, metro, municipality, coordinates, population. |
| `ageb_alphaearth_2020.parquet` | 17,357 × 130 | **Embeddings only**, by `key`: 64 means, 64 standard deviations and the pixel count (the expensive Earth Engine result). |
| `ageb_polygons_2020.gpkg` | 18,611 polygons | AGEB outlines from INEGI (WGS84, simplified ≤ 5 m). |
| `metros_17.csv` | 177 × 6 | The 17 metros and their 177 municipalities. |
| `drop_log.csv`, `dropped_agebs.csv` | | The funnel: how many AGEBs each step removed (none were lost). |
| `splits_2020.csv` | 17,357 × 10 | **The frozen evaluation splits**: each AGEB's test fold under each split, plus its block, municipality and metro. |
| `ageb_2010_pairing.csv` | 17,357 × 15 | **The 2010 side**: how each AGEB was matched to 2010, its flipped 2010 index, and `census_2010` (own 2010 value, or its neighbors' for AGEBs created after 2010). |

**Main columns of `ageb_dataset_2020.parquet`:** `key` (13-character AGEB code, same as INEGI's `CVEGEO`), metro and
municipality identifiers, **`im_2020` (the target)**, `gm_2020` (CONAPO's grade), `lon`, `lat`, `area_km2`,
`pop_total`, `pop_density`, `imm_2020` (municipal index), `emb_mean_A00` … `emb_mean_A63` (average AlphaEarth
embedding over the AGEB's 10 m pixels), `emb_std_A00` … `emb_std_A63` (how *mixed* the AGEB is), `n_pixels`.

### Sources not stored in the repo

| Source | Used for |
|---|---|
| INEGI *Marco Geoestadístico 2020* ([product page](https://www.inegi.org.mx/app/biblioteca/ficha.html?upc=889463807469)) | AGEB boundaries, downloaded by notebook 01 and reduced to `ageb_polygons_2020.gpkg` |
| INEGI *Marco Geoestadístico 2010, v5.0* (downloaded by hand into `data/interim/inegi_2010/`) | 2010 AGEB boundaries, for the boundary step of notebook 03 (the only input not in git; notebook 03's result is saved, so it does not need to be rerun) |
| AlphaEarth *Satellite Embedding V1*, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2020 ([catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL), [paper](https://arxiv.org/abs/2507.22291)) | The features, averaged per AGEB inside Earth Engine; only the result is stored |

## What re-runs and what does not

| Step | Skipped when | Force with |
|---|---|---|
| INEGI download | `ageb_polygons_2020.gpkg` exists | `FORCE_REBUILD_POLYGONS = True` |
| Earth Engine extraction | `ageb_alphaearth_2020.parquet` covers every AGEB | `FORCE_REEXTRACT = True` |
| Fitting a model (notebooks 05–08) | `results/predictions/<model>.parquet` and `results/fold_info/<model>.csv` exist | `run_model(..., overwrite=True)`, or delete the two files |
| Allocation plans (notebook 10) | the three `results/allocation/<setting>_*` files exist | `OVERWRITE = True`, or delete the files |
| Prescriptive allocation (notebook 12) | the saved models and plans in `results/allocation/prescriptive_final/` exist | `OVERWRITE = True`, or delete the files |

## Data sources and credits

- **AlphaEarth embeddings.** The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google
  DeepMind. It is licensed under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/); the embeddings in
  `data/processed/ageb_alphaearth_2020.parquet` (and the dataset table that includes them) are derived from it.
- **Marginalization indices** (2000–2020) and the delimitation of metro areas: Consejo Nacional de Población (CONAPO),
  [*Índices de marginación 2020*](https://www.gob.mx/conapo/documentos/indices-de-marginacion-2020-284372), and
  SEDATU, CONAPO and INEGI, [*Metrópolis de México 2020*](https://www.datos.gob.mx/dataset/metropolis_mexico_2020).
- **AGEB boundaries:** Instituto Nacional de Estadística y Geografía (INEGI), *Marco Geoestadístico* 2010 and 2020.

## License

The code is released under the [MIT License](LICENSE). The data files keep the terms of their original sources (see
above).

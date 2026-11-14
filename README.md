# Using Satellite Data to Guide Infrastructure Investment in Mexico

15.095 (Machine Learning under a Modern Optimization Lens) project: Anna Andriiko and Beatriz Leao Braga Nogueira.

We predict CONAPO's urban marginalization index for AGEBs (census neighborhoods) in Mexico's 17 largest
metro areas from AlphaEarth satellite embeddings. We then use those predictions to allocate an infrastructure budget.

**Contents:** [Quick start](#quick-start) · [Notebooks](#notebooks) · [Data](#data) ·
[Convention for the target](#convention-for-the-target-agreed-14-nov-2026) · [What re-runs](#what-re-runs-and-what-does-not) ·
[EDA findings](#eda-findings-first-pass-14-nov-2026)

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
jupyter lab                      # open 01_build_dataset.ipynb (kernel "Python (mexico-ageb)"), run all
```

If someone adds a package to `environment.yml`, update your env with
`conda env update -f environment.yml --prune`.

**You do not need Earth Engine or any download to run the notebook.** Everything expensive is already in
`data/processed/` and the notebook loads it in a couple of minutes. Earth Engine is called only for AGEBs that are
not stored yet. To (re-)extract, authenticate once with `earthengine authenticate`.

## Notebooks

| Notebook | Tasks | Produces |
|---|---|---|
| `01_build_dataset.ipynb` | 1–2: metro areas, shared AGEB list, AlphaEarth extraction, drop funnel, light EDA | everything in `data/processed/` |

The notebook is self-contained: helpers (funnel logger, INEGI download, Earth Engine extraction with
cache) are defined in the notebook, right before the section that uses them. Each data source has a "source card"
in the section that uses it, with the institution, links and known quirks.

The earlier pilots (Mexico City with 800 AGEBs, Brazil) live in a local `pilot/` folder that is **not** in git.
Nothing in the main notebook depends on them; their key result (R² ≈ 0.46 on spatial blocks in Mexico City) is
quoted in the EDA findings below.

## Data

The folder follows a **raw → interim → processed** logic:

```
data/
  raw/conapo/     official files, exactly as downloaded            (in git, 16 MB)
  interim/        working leftovers, rebuilt automatically         (NOT in git, ~90 MB)
  processed/      what the notebook produces and everyone uses     (in git, 39 MB)
```

**If you only need to model, read `data/processed/ageb_dataset_2020.parquet`.** Everything else is there for
reproducibility, maps and splits.

### `data/raw/conapo/`: official files

| File | Size | Rows | What it is |
|---|---|---|---|
| `IMU_2020.csv` | 15 MB | 50,790 | **The label.** CONAPO's *Índice de marginación urbana 2020*: one row per urban AGEB in Mexico. |
| `IMM_2020.xlsx` | 1 MB | 2,469 | CONAPO's *Índice de marginación por municipio 2020*: the same idea at municipality level. |
| `metropolis_poblacion.csv` | 12 KB | 92 | *Metrópolis de México 2020*: one row per official metro area (population 1990–2020, area, density). |
| `municipios_poblacion.csv` | 60 KB | 421 | Each municipality and the metro area it belongs to. |
| `municipios_tipologia.csv` | 56 KB | 421 | Why each municipality is in its metro (central or outer). Reference only, not used. |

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

### `data/interim/`: working leftovers (not in git)

- `inegi_ageb/` (43 MB): the urban AGEB layer of the 18 states, extracted from INEGI's zips. The `.gpkg` was built from it.
- `emb_chunks/` (45 MB, 366 files): the blocks Earth Engine returned, one per request. The embeddings parquet was built from them.

Both are redundant now and can be deleted (`rm -rf data/interim`); the notebook rebuilds them only if it needs to.

### Sources that are not stored in the repo

| Source | What we use it for | Where it ends up |
|---|---|---|
| INEGI *Marco Geoestadístico 2020* ([product page](https://www.inegi.org.mx/app/biblioteca/ficha.html?upc=889463807469)), one zip per state, ~1.5–2 GB in total | AGEB boundaries | Downloaded by the notebook (section 3), reduced to `ageb_polygons_2020.gpkg`, zips deleted. |
| AlphaEarth *Satellite Embedding V1*, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2020 ([catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL), [paper](https://arxiv.org/abs/2507.22291)) | The features: 64 numbers per 10 m pixel summarizing a year of satellite observations | Averaged per AGEB inside Earth Engine (section 7); only the result is stored. |

## Convention for the target (agreed 14 Nov 2026)

- **We predict `im_2020` exactly as CONAPO publishes it.** No flip, no standardization.
  **Higher = better living conditions (less marginalized).** The same holds for `imm_2020` (municipal) and the 2010 index.
- **MAE** is reported in index points. To express it in standard deviations, divide by **4.635**,
  the SD over all 50,790 urban AGEBs (`IM_SD_NATIONAL` in the notebook).
- **The direction only matters in the allocation (task 11).** There the predicted index is turned into a positive
  *need*, e.g. `need = IM_max − predicted im_2020`, so the budget goes to the most marginalized AGEBs. In the robust
  version, the adverse error is *over*-predicting the index.

## What re-runs and what does not

| Step | Skipped when | Force with |
|---|---|---|
| INEGI download | `ageb_polygons_2020.gpkg` exists | `FORCE_REBUILD_POLYGONS = True` |
| Earth Engine extraction | `ageb_alphaearth_2020.parquet` covers every AGEB; otherwise only missing AGEBs are requested, and interrupted runs resume from `data/interim/emb_chunks/` | `FORCE_REEXTRACT = True` |

## EDA findings (first pass, 14 Nov 2026)

Internal notes from the first look at the data, before any modeling. Most numbers come from sections 9–11 of
`01_build_dataset.ipynb`. Points marked *(side analysis)* were computed outside the notebook and are not yet in it.

### 1. The sample is complete and clean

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

### 2. Mexico City dominates the sample

| Metro | AGEBs | Share |
|---|---|---|
| Ciudad de México | 5,573 | 32% |
| Monterrey | 2,008 | 12% |
| Guadalajara | 1,790 | 10% |
| Puebla-Tlaxcala | 850 | 5% |
| The other 13 metros | 382–748 each | 2–4% each |

**Implications.** (a) Pooled metrics will mostly reflect Mexico City, so we should also report results per city.
(b) In the held-out-city setting, the fold that leaves Mexico City out trains on a third less data.

### 3. The label (`im_2020`)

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

### 4. Simple geography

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

### 5. The AlphaEarth embeddings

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

### 6. How homogeneous the AGEBs are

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

### 7. Sanity check against the pilot

Ridge regression on the 64 mean bands, Mexico City only:

| | Random 5-fold R² | Spatial blocks R² |
|---|---|---|
| Pilot (800 AGEBs, 30 m) | 0.56 | 0.46 |
| Full data (5,573 AGEBs, 10 m) | **0.52** | **0.37** |

The random-fold number is almost the same as the pilot, which confirms the joins and the label are right. The
spatial number is lower but in the same range: our 10 spatial blocks now cover the whole metro area, so each
held-out block is larger and more different from the training data. This is a sanity check, not the evaluation
(that is task 5).

### What this means for the next tasks

| Task | Takeaway |
|---|---|
| 3. Splits | Mexico City is 32% of the sample, so report per-city results. San Felipe and other remote towns form isolated spatial clusters. |
| 5–6. Baselines | Expect *coordinates only* to be a real competitor (center–periphery) and *density only* to be weak. The municipal baseline is capped near R² ≈ 0.26. |
| 8. Sparse regression | Bands are redundant (8 PCs → 80%), so small models are promising; check selection stability. |
| 9. Median and robust regression | The long left tail of very marginalized AGEBs and 194 near-empty AGEBs are where they should help. |
| Held-out cities | Embeddings encode the city, so expect the largest accuracy drop in this setting. |
| Features | Keep means and stds, but test whether stds add more than area. |
| 11. Allocation | Only 14% of AGEBs are *Alto*/*Muy alto*, concentrated in Puebla-Tlaxcala, León, Toluca and Mexico City's periphery. |

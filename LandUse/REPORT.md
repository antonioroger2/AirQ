# AirQ-CV project status report

18 December 2026. This report covers the whole project: the original idea, every line of work since then, where the work moved away from the goal, and the current version 12 run. Sources: the saved conversation in this project, the GitHub repo `Adxrsh-17/AirQ-CV` (all branches), all 11 Kaggle notebook versions, the Google Drive data folders, and the Review 2 deck.

---

## 1. The objective (non-negotiable)

> Learn pollution signatures from **land use**, using **Sentinel-2 surface reflectance**, rather than memorising temporal or climatic patterns. If an implementation has gone down the wrong path, do not patch it. Stop, re-read the specification and rebuild it properly.

This objective goes back to the start of the project. In the original conversation the user stated it as follows: land use changes over months to years, while gases change over hours to days; the task is a 2-D spatial problem, not a time series; and Sentinel-2 must not be treated as a static background map while the model learns only gas fluctuations from Sentinel-5P. The primary goal was to learn the relationship between land transformation and emission shifts.

`Rule.md` then made this concrete:
- **Stage A:** a spatial baseline that uses Sentinel-2 alone.
- **No shortcuts:** no lags, timestamps or weather.
- **Evaluation:** spatial block cross-validation.
- **Resolution:** no downsampling of Sentinel-2 to about 600–700 m.
- **Ablations:**
  - Config A: Sentinel-2 only.
  - Config B: no Sentinel-2.
  - Config C: combined.

---

## 2. Timeline of the work

| Period | Line of work | What it tested | Outcome | Served the objective? |
|---|---|---|---|---|
| Sep | ST-ResUNet and phases 3–5 (SSL4EO encoder, Sentinel-2 injection depth, attention gates) | Deep forecasting with Sentinel-2 as an input | R²: NO₂ 0.14–0.29, CO 0.17–0.45 (CO −0.37 in k-fold), SO₂ about 0. The winner was chosen on the test set; no persistence or climatology baseline | No |
| 18 Sep | Model comparison at 5 days | ConvGRU against LightGBM (NDBI and edge features) and climatology | NO₂: monthly climatology 0.532 beat ConvGRU 0.515 | No |
| Late Sep – Oct (earlier conversation) | Audit of the Chennai pipeline | Data quality | 11 bugs found. Missing and negative values were written as 0. Sentinel-2 gaps were filled from ±20 days. The S2 crop did not match the target. Only 118 of 438 windows were loaded. The "10 GB" dataset was a 12 × 12 Chennai grid upsampled to 256 × 256, so its "sharp plumes" were interpolation artefacts | Diagnostic |
| Oct (earlier conversation, ADR-001, branch `adr-001-phase1`) | Dual-clock panel test of land **change** → NO₂ change | Dynamic World built-up change, 18 Tamil Nadu sites, 2019–2025 | **Null.** The smallest effect that could be detected was 0.73 % NO₂ per percentage point of built-up gain, against a 0.5 target. Built-up changed only 1–2 pp in 4 years, about the same as label noise. The CO null was well powered; SO₂ was uninformative. The forecast beat climatology only at 5 days (NO₂ +3.6 %, CO +25.8 % on 2025) | Tested land **change**; found it undetectable at this scale |
| 21–25 Oct (Kaggle v8) | **Stage A: Sentinel-2 only, cross-sectional land use** | Do Sentinel-2 features predict the long-term NO₂ map in places the model never saw? | **Yes, partly.** Sentinel-2 R² 0.58–0.67 on hidden blocks. A geography baseline was stronger close to known data, but **at 80 km Sentinel-2 beat it and added +0.163 on top of it** | **Yes, the only real land-use result** |
| 24–26 Oct (Kaggle v9–v11) | DC-Net v2 dual-clock forecaster | Forecasts at 5–120 days with Sentinel-2, prior, gas history and ERA5 | Matched climatology. **The attribution test showed Sentinel-2 unused** | **No** |
| 26 Nov | Review 2 deck | Presented DC-Net (v10 numbers) | Did not show the attribution result or the geography baseline | Misleading by omission |
| 22 Nov – 8 Dec | Baseline study (branch `feat/airq-astra-v9.5`, Anto) | Simple forecasting methods on rebuilt signed gas data | No method beat simple baselines. Sentinel-2 got one limited test. The work drifted to ground stations in France, the UK and the US | **No: regression from the objective** |
| 18 Dec | **Version 12** (this report) | Rebuild of Stage A at native 20 m Sentinel-2 | Written and tested; ready to push | Yes |

**Key distinction learned:**
- **Land change over time** inside a cell (ADR-001) is too small and noisy to detect from Sentinel-5P in 4–6 years.
- **Land use across space** (Stage A) does carry a pollution signature, and that signature can be detected.

The project should claim the spatial signature. Land change should stay a documented null result.

---

## 3. DC-Net: why it failed the objective

The model predicts climatology per pixel, plus damped persistence, plus a network correction that starts at zero. Because the per-pixel climatology already contains the hotspot map, Sentinel-2 had nothing left to explain.

**Evidence from Kaggle v10 and v11** (change in mean R² when one input is destroyed):

| Input destroyed | NO₂ v10 | NO₂ v11 | CO v11 | SO₂ v11 |
|---|---|---|---|---|
| Sentinel-2 imagery | −0.0004 | +0.0001 | −0.0001 | +0.011 |
| Sentinel-2 prior | −0.0008 | +0.0022 | +0.0010 | +0.048 |
| Gas history | −0.039 | −0.021 | +0.004 | +0.047 |
| **Per-pixel climatology** | **−0.335** | **−0.330** | −0.055 | +0.040 |

- DC-Net R² on 2024: NO₂ 0.455, CO 0.758, SO₂ −0.026. Climatology alone scores NO₂ 0.458 and CO 0.766.
- The hotspot maps of DC-Net and climatology both correlate 0.97 with the observed map; the Sentinel-2 prior correlates 0.65–0.69.
- **The v10 attribution result was printed before Review 2 and left out of the deck.** Every Review 2 number comes from v10, which ran before the band-order fix.
- Other problems:
  - Sentinel-2 was at R = 8 (about 600 m), which `Rule.md` forbids.
  - The ablation without Sentinel-2 or the prior (Config B) was never run.
  - The dashboard showed hardcoded scores and could silently display simulated maps.

**Decision: stop DC-Net. Do not patch it.**

---

## 4. The baseline study and why it moved away from the objective

Branch `feat/airq-astra-v9.5`, pushed 8 Dec by Anto. It shares no history with the other branches. Its own documents call it a "v9.5 closure".

**What it did well (keep this):**
- Rebuilt 2019–2024 Sentinel-5P as 438 windows with **signed values kept**, plus validity flags and orbit counts. In 2023, 41.5 % of valid SO₂ cells were negative; earlier pipelines had zeroed them.
- Used a strict evaluation protocol: train on earlier years, test on 2022, 2023 and 2024, then score a frozen test on 96 forecast dates in 2025–26.

**How it moved away from the objective:**
1. **The question changed.** "Does land use explain pollution?" became "which simple forecast is best?". Of the 270 comparisons, all are forecasting comparisons and none is a land-use test.
2. **The winners are climatology and persistence:**
   - NO₂: damped persistence up to 15 days, then climatology.
   - CO: climatology throughout.
   - SO₂: Ridge at 5 days, then climatology.

   On 2025–26 nothing beat damped persistence (all within about 1 %). R² by lead time (5, 10, 15, 30, 60, 120 days):
   - NO₂: 0.496, 0.492, 0.489, 0.484, 0.478, 0.445
   - CO: 0.670, 0.668, 0.675, 0.702, 0.698, 0.614
   - SO₂: not scored at 5 days, then 0.055, 0.047, 0.044, 0.044, 0.047
3. **Sentinel-2 was barely tested:** one limited-area check at 5 days on matched pixels showed no repeatable gain. That says nothing about spatial land-use signatures.
4. **Scope drift:** ground stations in France, the UK, the US and Chennai, about how fresh data must be. This is outside Tamil Nadu satellite land use.
5. **Not reproducible from GitHub:** the 270-row results table, the final config and the dataset manifest are missing; paths point to `C:/Users/...`. In a fresh clone 280 tests pass, 20 fail and 13 error.

In short, the study became a well-controlled forecasting benchmark that confirmed what ADR-001 had already found (short-range skill only, climatology beyond that). It never returned to Sentinel-2 surface reflectance. Its signed-SO₂ data is the one part to carry forward.

---

## 5. Data status

| Item | Status |
|---|---|
| Main archive (Drive `Satellite_Downscaling_Project/data2`, Adarsh) | S5P and S2 from Jan 2019 to 16 Oct 2026, 569 windows; 2025–26 complete |
| **Sentinel-2 resolution in that archive** | **Already about 600 m (0.0054°).** Fine resolution has to be re-read from source |
| Sentinel-2 gaps | 23 windows missing from June to December 2024; December 2024 has none |
| SO₂ sign | Main archive zeroes negatives (2025–26 too). **Naresh's `TNAQ_S5P_SO2` keeps them** (2019–2024, complete) |
| Band order | Fixed in v11 and commit `14c129e`. Every land-use number before 25 Oct used wrong bands |
| TROPOMI NO₂ processor versions | Mixed (v1→v2 switch between 2021 and 2022). Reprocessed PAL data is about 300 GB; not downloaded |
| 2020 lockdown | Mask 25 Mar – 30 Jun 2020 rather than dropping the whole year |
| **Security** | Kaggle keys appear in plain text in public notebook v3–6 (legacy key) and v11 (KGAT token), and one is in GitHub history. **Revoke them all.** |

---

### 5b. Cross-check of the teammate's processed data (Kaggle) against the Google Drive copy (checked 19 Dec 2026)

Samples compared: windows 2019-01-16 and 2023-06-14.
- **Coverage.** Kaggle has Sentinel-5P for 2019–2026 (73 windows a year; 57 in 2026, to 11 Oct). The Drive folder has 2019–2024 only (415 Sentinel-2 files; no 2025–26). Sentinel-2 for 2024 is short by 23 windows in both copies.
- **Sentinel-5P is lossless.** The Drive pipeline's Sentinel-5P archive (438 × 3 × 13 × 13) is an exact crop of the Kaggle 123 × 95 grid around Chennai (Kaggle rows 5–17, columns 83–95). Its values are identical to the float32 bit, so nothing was compressed. That pipeline trained on Chennai only. This project uses the full 123 × 95 Kaggle grid.
- **Sentinel-2 in both copies is already downsampled.** Kaggle is about 600 m (1023 × 780); Drive is about 5 km (123 × 95). The Drive copy is the Kaggle copy resampled, r ≥ 0.99 per band, slopes 0.95–0.99. Both are far coarser than native 10–20 m. That is why versions 12–20 read Sentinel-2 directly at 20 m from Earth Search and do not use these files.
- **The Kaggle README band list is wrong by one band.** Verified to float precision:
  - Band 10 is exactly NDVI from bands 7 and 3.
  - Band 11 is exactly NDBI from bands 8 and 7.
  - Band 12 is exactly −NDBI, a duplicate.
  - So there are 9 reflectance bands, and B1 coastal is absent. From the index formulas the order is most likely B2, B3, B4, B5, B6, B7, B8, B11, B12.
  - The README says "Band 11 = NDVI"; anyone following it reads NDBI instead. Any earlier code that used README band numbers (DC-Net's 600 m Sentinel-2) should be treated as possibly mis-mapped.
- **Not verifiable:** the Kaggle 5-day Sentinel-2 composites are 99.9 % valid even in the monsoon (2023-06-14), which suggests gap-filling. The Earth Engine export recipe was not recovered.

## 6. Kaggle notebook history (antonioroger2/dcnet-dual-clock-training)

| v | scriptVersionId | What happened |
|---|---|---|
| 1–2 | 361547988, 361548381 | Setup failures (the Drive download stopped at 50 files) |
| 3–4 | 361831986, 361836096 | First try at fine Sentinel-2 (R = 32, about 150 m, a 19 GB cache). About 2 h per build; cancelled |
| 5–7 | 361851799, 361860162, 361871141 | Dropped to about 600 m **for compute reasons**. DC-Net v1: NaN losses, dashboard crash |
| **8** | 361884082 | **Stage A land-use run** (see §2) |
| 9–10 | 361904610, 362000387 | DC-Net v2. **v10 is the source of Review 2**, and it includes the attribution test |
| 11 | 362367195 | Band fix. Prior NO₂ R² 0.624 → 0.572; DC-Net almost unchanged |
| **12** | (pending) | Native 20 m Stage A rebuild (§7) |

**v8 detail.** Target: NO₂ mean 2019–2024 over 11,562 cells. R² by hidden-block size:

| Hidden block | LightGBM on S2 | CNN on S2 | Geography | S2 + geography |
|---|---|---|---|---|
| about 20 km | 0.581 | 0.665 | 0.811 | 0.796 |
| about 40 km | 0.619 | 0.596 | 0.799 | 0.801 |
| about 80 km | 0.507 | 0.483 | 0.498 | **0.661** |

---

## 7. Version 12: current work

Folder: `~/Downloads/FYP_Roger2/`. The script is `landuse_v12.py` (written into the notebook `airq_landuse_v12.ipynb` by `%%writefile`). The first draft `landuse_v2.py` is kept for reference.

**Rule held:** no ERA5, weather, gas history, climatology or calendar features anywhere. Columns are known to depend on meteorology more than on land cover. The point of this work is to measure how much of the *spatial* pattern land use explains, not to raise the score with weather.

**Inputs and target**
- Sentinel-2 L2A from Earth Search (public) at **20 m**, SCL cloud mask, per-band median. Two season composites: dry (Jan–Apr 2023) and SW monsoon (Jun–Sep 2023).
- Per-cell features on the Sentinel-5P grid (~5 km):
  - band and index means and standard deviations (B2–B12, NDVI, NDBI, MNDWI, BSI)
  - land-cover fractions and built-up edge density
  - NDVI and NDBI p10, p50 and p90
  - context rings at 1, 3, 5 and 9 cells
  - season-difference (phenology) features: monsoon minus dry for NDVI, NDBI, vegetation and bare fractions
- Target: the 2019–2023 mean column (log NO₂, log CO; SO₂ provisional).

**Terrain control (new)**
- Copernicus DEM 90 m gives elevation mean, standard deviation and max per cell.
- Total columns fall with surface elevation, and Sentinel-2 sees forest on the Western Ghats and Nilgiris. Without a control, Sentinel-2 could score by acting as a proxy for terrain.
- The DEM is a **control, not a land-use input**. The strict headline is **(S2 + geo + DEM) minus (geo + DEM)**: what land use adds once location and terrain are already known.

**Validation**
- Spatial block CV at ~20, 40 and 80 km with a 2-cell buffer.
- Repeated over 3 seeds, each with a random offset of the block grid; results are reported as mean ± sd.
- Leave-one-city-out over 30 km discs.
- Designs compared: mean, geo kNN, geo + DEM, S2 alone, S2 + geo, S2 + geo + DEM.

**Proof it uses land use (new)**
- Grouped permutation importance by feature type (band reflectance, spectral indices, index percentiles, land-cover fractions, season difference) and by spatial scale (local, each ring).
- Label-shuffle null: the same model trained on shuffled targets must score about zero.
- Hotspot percentiles of out-of-fold predictions at known sources: Ennore/North Chennai, Manali, Mettur, Neyveli, Thoothukudi, SIPCOT Cuddalore, Sriperumbudur and Hosur. These coordinates are approximate.
- Error by dominant land-cover class.

**Outputs:** `summary_blocks.csv`, `results_all.csv`, `attribution.csv`, `hotspots.csv`, `error_by_landcover.csv`, `oof_predictions.parquet`, `cell_features.parquet`, `run_args.json`.

**Status:**
- The script and the notebook cell compile.
- Not executed yet. The data lives only on Kaggle, and per project rules nothing heavy runs locally. The first Kaggle run is the real test.
- The DEM asset key (`data` on `cop-dem-glo-90`) and the second-season reads have not been exercised. If the run fails there, it fails early and loudly.

**Success criteria (unchanged, plus one):**
- Sentinel-2 beats or adds to geography at 40 and 80 km.
- It improves on v8 (NO₂ R² 0.62, top-10 % precision 0.45).
- The gain shows up at known sources.
- **New:** the gain survives the terrain control, and the label-shuffle null stays near zero.

---

## 7b. Version 12 results (Kaggle run, version 14)

Outputs: `results_v14/landuse_v12/`. Spatial block CV with a 2-cell buffer, 3 seeds (mean ± sd). Blocks are 22, 44 and 88 km. No weather, ERA5, gas history or calendar features.

**NO₂ (R², mean over seeds)**

| Block | mean | geo kNN | geo + DEM | S2 alone | S2 + geo | S2 + geo + DEM | Gain over geo + DEM |
|---|---|---|---|---|---|---|---|
| 22 km | −0.01 | 0.805 | 0.783 | **0.813** | 0.826 | 0.827 | +0.044 |
| 44 km | −0.03 | 0.756 | 0.734 | **0.774** | 0.787 | 0.787 | +0.053 |
| 88 km | −0.02 | 0.676 | 0.669 | **0.732** | 0.753 | 0.754 | +0.085 |

- Sentinel-2 alone beats both location baselines at every scale, and its lead grows with distance (+0.06 R² at 88 km). Seed sd is small (0.003–0.03).
- Top-10 % hotspot precision at 44 km: 0.62 for S2 alone vs 0.59 for geo kNN. This is up from v8's 0.45.
- Compared with v8, Sentinel-2-only NO₂ went from 0.58 / 0.62 / 0.51 to 0.81 / 0.77 / 0.73. The block sizes are similar but not identical.
- Label-shuffle null: R² −0.03, so there is no leakage in the pipeline.

**CO: mostly terrain, and the control caught it**
- S2 alone scores 0.80 / 0.81 / 0.70, but geo + DEM alone scores 0.92 / 0.92 / 0.88.
- Adding S2 to geo + DEM adds nothing (0.916 → 0.916 at 22 km; 0.884 → 0.880 at 88 km).
- So the apparent CO skill of Sentinel-2 was a terrain proxy. The total CO column falls with surface elevation. This is reported as a negative result: land use does not explain CO here beyond terrain.

**SO₂ (provisional, zero-clamped data):** geography beats Sentinel-2 at every scale (88 km: 0.59 vs 0.43). No land-use claim.

**Leave-one-city-out (NO₂, median over 8 cities):** S2 R² 0.38 and S2 + geo + DEM 0.44, against −0.45 for geo kNN and −0.47 for geo + DEM. Sentinel-2 transfers to an unseen city where location interpolation fails. Results by city:
- Coimbatore 0.77, Trichy 0.70, Hosur 0.89, Madurai 0.52.
- Chennai −0.40: under-predicted by 0.3 log units, because the extreme top of the range is not reachable from other cities.
- Thoothukudi −2.5: a coastal power-plant plume that land cover cannot see.

**Hotspots (NO₂ percentile of the out-of-fold prediction at known sources, 88 km blocks):**
- Sentinel-2 recovers Manali (0.95), Sriperumbudur (0.99), Mettur (0.94) and Hosur (0.93; geo kNN gets 0.59 there).
- It misses Thoothukudi TPS (0.38 against a true 0.99). That is the same failure as in leave-one-city-out: point sources whose land-cover footprint is small.

**Attribution (NO₂, 44 km, grouped permutation, R² drop):**
- Shuffling all Sentinel-2 features removes all skill (drop 1.54).
- By scale, the **~104 km context ring dominates (drop 1.32)**. Local and 16–60 km scales each drop only 0.02–0.05.
- By type, band reflectance dominates (0.69), ahead of indices (0.13), percentiles (0.09) and land-cover fractions (0.08).
- **Caveat:** the model mostly uses the *regional* land-surface pattern (the urban-industrial north-east versus the forested west and south) more than the cell's own land cover. A 104 km ring partly acts as a soft location fingerprint. It still beats explicit location under spatial CV and in transfer to unseen cities, so it is not just coordinates, but it is not purely local land use either.
- Next test: re-run with the r9 ring removed (rings ≤ 60 km only) and report that as the strict "local land use" number.

**Comparison with published work (§8):** S2-only NO₂ R² of 0.73–0.81 under spatial blocks is above the published random-split S2 range (0.45–0.66). The target differs (S5P column, a smoother field than station NO₂), so this is not a like-for-like win. The like-for-like claim is that Sentinel-2 beats location-only baselines under spatial and leave-one-city-out validation.

---

## 7c. Kaggle version 15: data checks, out-of-state test, scenarios

Script `landuse_v15.py`. Outputs in `results_v15/landuse_v15/`. It reuses the version 14 features, so no imagery was re-read.

**Data checks**
- **NO₂ and CO are physically plausible.**
  - Median NO₂ 1.9×10⁻⁵ mol/m²; CO 0.034 mol/m².
  - No negatives.
  - Per-year means are stable, with no visible jump at the 2021–22 processor change.
- **The NO₂ map is reproducible.** The odd-year map predicts the even-year map with R² 0.95, and the first half predicts the second with R² 0.93. That is the ceiling for any model, so 0.81 is plausible, not fake. For CO the figure is 0.90 / 0.65.
- **SO₂ is not usable.**
  - 51 % of values are exactly zero (clamped) and there are no negatives.
  - The 2025–26 median halves against 2019–24, which means a processing change inside the archive.
  - Odd-vs-even reproducibility is only R² 0.49.
  - SO₂ is dropped from all claims.
- **The NO₂ map is very smooth.** Correlation between cells is 0.88 at 20 km, 0.75 at 40 km and 0.5–0.6 at 80 km. That is why location kNN scores 0.69 even on 88 km blocks. Much of any R² here is the smooth regional gradient.
- **Found: about 2,000 sea cells were in the training and test set.**
  - These are coastal cells with Sentinel-2 coverage that are mostly water.
  - They are easy, smooth, low-NO₂ cells and probably inflate the version 14 R².
  - **Fix next:** drop them and re-score.
- Sentinel-2 reflectance is plausible (blue 0.056, NIR 0.23) with almost no missing values.

**Overfitting:** LightGBM fits training cells at R² 0.997 against 0.72–0.81 held out. The model memorises training cells. Only held-out numbers are meaningful, and a simpler or regularised model may transfer better.

**Out of state: train on Tamil Nadu only, test cells at least 20 km away (NO₂)**

| Region (cells) | Location kNN R² | S2 all R² | S2 local (≤38 km) R² | S2 median % error | Location median % error |
|---|---|---|---|---|---|
| Karnataka (1003) | −0.31 | **0.31** | 0.13 | **7.7 %** | 13.8 % |
| Kerala (599) | −0.52 | −0.38 | −0.19 | 11.3 % | 12.2 % |
| Andhra Pradesh (131) | −0.59 | −2.11 | −3.82 | 8.7 % | 5.8 % |
| Sri Lanka (400) | −2.8 | −16.1 | −28.7 | 33 % | 16 % |

- **Karnataka:** Sentinel-2 transfers, beating location, with a typical cell error of about 8 %. It still holds at 50 km or more from Tamil Nadu (R² 0.14 against −8.2).
- **Kerala and Andhra Pradesh:** no model explains the variation inside the state. Typical errors are 9–11 %, but the contrasts within the state are not reproduced.
- **Sri Lanka:** fails. It is a different regime across the sea, with much lower NO₂.
- **Range compression:** the cleanest cells are over-predicted by about 32–42 % and peaks are under-predicted.
  - Bengaluru is predicted at **50 %** of its true value. Its true value is 3.4× the land median, higher than any Tamil Nadu cell except Mettur. Tree models cannot predict beyond the range they were trained on.
  - Kochi is predicted at 52 %.
  - Mysuru (0.91), Chittoor (0.96) and Thiruvananthapuram (0.80) are close.
- **CO:** elevation alone transfers best (Karnataka median error 1.0 %, against 3.6 % for S2). That confirms CO is terrain, not land use.

**Ablations (block CV, NO₂, R² at 22 / 44 / 88 km)**

| Model | R² |
|---|---|
| S2 all | 0.81 / 0.79 / 0.73 |
| S2 local ≤ 38 km | 0.70 / 0.71 / 0.65 |
| S2 cell only | 0.64 / 0.65 / 0.59 |
| kNN on the 104 km ring only | 0.72 / 0.67 / 0.61 |
| Location kNN | 0.78 / 0.75 / 0.69 |

- Strictly local land use explains about 0.65–0.70. The rest comes from the regional context.
- The 104 km ring on its own behaves much like a location fingerprint.

**Land-use growth scenarios (NO₂).** A cell's surface is moved towards a typical built-up cell.
- At 25 % on the cell plus its 16 km ring, the median change is **+2.9 %**: +4.3 % for vegetated cells and +0.5 % for already built-up cells. Moving the cell alone gives +0.8 %.
- Only 72–85 % of cells increase at all.
- The response is small and not consistently in one direction. This matches the earlier null result for land change (ADR-001). **The current model does not support land-use growth projections.**

**Honest summary for the thesis**
- Sentinel-2 explains the long-term NO₂ map inside Tamil Nadu under spatial CV (0.73–0.81, against a data ceiling of 0.95).
- It transfers to unseen Karnataka with about 8 % typical error and beats location there.
- It compresses extremes (Bengaluru at about ½) and fails in Kerala and Sri Lanka.
- CO is terrain; SO₂ data is unusable.
- Scenario sensitivities are small and not validated.

---

## 7d. Kaggle version 16: land-only cells, extrapolating models (final model choice)

Script `landuse_v16.py`, NO₂ only. Outputs are in `results_v16/landuse_v16/`.

**Sea cells removed.** 2,475 of 10,145 cells were sea or outside the admin polygons; 7,666 land cells are kept. The version 14 model, re-scored on land only (R² at 22 / 44 / 88 km):

| Model | R² | Median % error |
|---|---|---|
| S2, version 14 LightGBM | **0.76 / 0.74 / 0.63** | 5.2–6.6 % |
| Location kNN | 0.68 / 0.69 / 0.52 | 6.2–7.6 % |

- The sea cells had inflated version 14 by about 0.05–0.10 R². **These land-only numbers replace the §7b headline.**
- Sentinel-2 still beats location by 0.05–0.11 at every scale.

**Models built to extrapolate did not help.**
- **Ridge** on compact land-use features explains only 0.42 of Tamil Nadu itself.
- **Monotone LightGBM** scores 0.58 / 0.58 / 0.42 in block CV. The **hybrid** (ridge plus a monotone boosted residual) scores 0.59 / 0.59 / 0.47.
- Out of state they are worse than the version 14 model. Kerala ridge has 23 % median error and Andhra Pradesh R² is −18.
- They do not fix Bengaluru: predicted / true is 0.52 for the hybrid against 0.50 for version 14.
- So the peak under-prediction is not a tree-extrapolation artefact. The land-surface signal itself does not reach Bengaluru's level. Missing factors such as traffic, population and activity are not visible in reflectance.

**Ridge dose-response (Tamil Nadu-trained), NO₂ % per doubling of built-up area:** +0.4 % (cell), +3.1 % (16 km), −1.5 % (38 km), +6.9 % (60 km), −5.1 % (104 km). The signs are mixed and the effects small. There is no clean, consistent "more built-up → more NO₂" relationship at the cell scale.

**Final model: version 14 LightGBM on all 330 Sentinel-2 features, land cells only.**
- Spatial block CV: R² 0.76 / 0.74 / 0.63, against 0.68 / 0.69 / 0.52 for location.
- Train on Tamil Nadu, test on Karnataka (at least 20 km away): R² 0.23 and **median error 7.9 %**, against −0.33 and 13.8 % for location. At least 50 km away the median error is 3.6 %.
- Karnataka, Kerala and Andhra Pradesh pooled: R² 0.18, median error 8.6 %, slope of prediction on truth 0.63.
- Bengaluru is predicted at 0.50 of its true value, Mysuru 0.88, Thiruvananthapuram 0.84, Chittoor 0.97.
- Sri Lanka fails (37 % error) for every model, including location.

**Land-use growth scenarios (hybrid model, constrained so built-up can only raise NO₂).** Converting 10 / 25 / 50 % of vegetation to built-up in a cell and its 16 km ring raises predicted NO₂ by a median of **+3.6 / +7.3 / +11.5 %** in vegetated cells (98 % of cells increase), and +0.3 / +1.0 / +2.0 % in cells already built up.
- The direction is enforced by the constraint, not learned.
- The magnitude comes from a model that transfers worse than the final model.
- These are illustrative sensitivities with that caveat, **not validated projections**.

---

## 7e. Kaggle version 17: NO₂ forecasts at 5–120 days from the land-use map

Script `landuse_v17.py`. Outputs are in `results_v17/landuse_v17/`.

**Method.** The forecast is the land-use map × one state-wide seasonal curve, optionally plus the damped state-wide anomaly at the forecast origin.
- No per-pixel history, no ERA5, no weather.
- Targets are the frozen 2025–26 windows: 130 five-day windows at each lead.
- R² is on log NO₂, pooled over cells × windows. All baselines are computed in the same pipeline, so they are directly comparable to each other.
- They are **not** comparable to the baseline study's 0.445–0.496, which was scored differently. On this scoring, per-pixel climatology gives 0.32.

**(a) Tamil Nadu cells (map out-of-fold, 44 km blocks). R² at 5 / 30 / 120 days:**

| Forecast | 5 d | 30 d | 120 d |
|---|---|---|---|
| Land use × season + state anomaly | 0.235 | 0.199 | 0.191 |
| Land use × season | 0.185 | 0.185 | 0.185 |
| Location map × season | 0.151 | 0.151 | 0.151 |
| Tamil Nadu mean × season | 0.005 | 0.005 | 0.005 |
| Land use, Sentinel-2 shuffled | −0.105 | −0.105 | −0.105 |
| Per-pixel climatology (uses pixel history) | 0.318 | 0.318 | 0.318 |
| Per-pixel damped persistence (uses pixel history) | 0.338 | 0.320 | 0.319 |

- Where a pixel's own history exists, land use **does not beat** history-based forecasts (0.19–0.24 against 0.32–0.34). That was expected, and it is reported as a negative result.
- Land use does beat location (0.151) and the flat mean (0.005).
- The shuffle check passes: scrambling Sentinel-2 drops R² from 0.185 to −0.105, so the land-use map is doing real work.

**(b) Unseen regions (map trained on Tamil Nadu only, at least 20 km gap). R² at 5 / 30 / 120 days:**

| Region | Land use + state anomaly | Tamil Nadu mean × season | Location × season | Oracle: own-history climatology |
|---|---|---|---|---|
| Karnataka | **0.235 / 0.219 / 0.228** | 0.150 | 0.049 | 0.394 |
| Karnataka + Kerala + Andhra | **0.207 / 0.187 / 0.192** | 0.160 | 0.063 | 0.384 |
| Andhra Pradesh | 0.207 / 0.181 / 0.178 | 0.169 | 0.176 | 0.183 |
| Kerala | 0.087 / 0.056 / 0.055 | **0.113** | −0.005 | 0.359 |

- Where no history exists, the land-use forecast beats every fair baseline in Karnataka and in the three regions pooled, at every lead.
- Andhra Pradesh is roughly a tie with the flat mean. In Kerala the land-use forecast **loses** to the flat Tamil Nadu mean.
- Median error per window is 22–26 % for land use, against 20–21 % for the oracle.
- The gap to the oracle (0.19 against 0.38 pooled) is what a pixel's own history is worth.
- Skill is flat across leads. The map and the season carry it, and the state anomaly helps only at 5–10 days.
- Spatial correlation per window at 30 days: land use 0.35 against location 0.30 in Karnataka; 0.46 against 0.41 in Tamil Nadu.

**Honest reading:** a land-use forecast is useful where no monitoring history exists (Karnataka: +0.07 R² over the best fair baseline). It cannot replace history where history exists. It does not transfer to Kerala.

---

## 7f. Kaggle version 18: architecture study (gradient boosting vs CNN vs emission–dispersion net)

Script `landuse_v18.py`. Outputs are in `results_v18/landuse_v18/`. Land cells only (7,666), NO₂ 2019–2023, 66 local Sentinel-2 features per cell (both seasons + change). No coordinates, no terrain, no weather. Runtime 243 min. The script crashed on its very last print line (asked for a column `n` that does not exist). All result files had already been written; the line is fixed.

**Models.**
- `lgbm_all`: the v16 LightGBM on per-cell features.
- `cnn`: dilated residual CNN over the feature raster (receptive field ≈ 130 km).
- `edn` (emission–dispersion network): a per-cell MLP predicts a non-negative emission from land use; a learned Gaussian-sum kernel spreads it; output = log(background + spread emission). The kernel is the only spatial mixing, so it is physically interpretable.
- `ens`: plain average of the three (no fitted weights).

**(a) Spatial block CV, R² on log NO₂ (22 / 44 / 88 km blocks):**

| Model | 22 km | 44 km | 88 km | Median error at 44 km |
|---|---|---|---|---|
| Location only (kNN) | 0.681 | 0.686 | 0.559 | 6.4 % |
| **LightGBM** | **0.766** | **0.728** | 0.660 | **5.6 %** |
| CNN | 0.595 | 0.560 | 0.558 | 8.1 % |
| Emission–dispersion | 0.653 | 0.662 | 0.578 | 7.1 % |
| Ensemble | 0.736 | 0.712 | **0.673** | 6.0 % |

- Inside Tamil Nadu, LightGBM stays the best map. The CNN is the weakest and loses to location at every block size.
- The ensemble wins only at the largest blocks (88 km), where extrapolation matters most.

**(b) Shuffle check (44 km):** permuting feature vectors across cells drops the CNN from 0.560 to −2.60 and the emission–dispersion net from 0.662 to −0.20. Both nets learn from land use, not from position.

**(c) Train Tamil Nadu only → unseen neighbours (≥ 20 km gap), R²:**

| Region | Location | LightGBM | CNN | Emission–dispersion | Ensemble |
|---|---|---|---|---|---|
| Karnataka | −0.33 | 0.23 | −0.10 | **0.42** (bias ≈ 0, median error 7.9 %) | 0.38 |
| Kerala | −0.64 | −0.36 | **0.21** | −0.51 | 0.06 |
| Andhra Pradesh (363 cells) | −0.58 | −1.70 | −10.0 | −4.21 | −2.98 |
| Karnataka + Kerala + Andhra | −0.23 | 0.18 | 0.04 | 0.25 | **0.36** |

- The emission–dispersion net nearly doubles LightGBM's Karnataka transfer (0.42 against 0.23) with no mean bias.
- The ensemble doubles the pooled transfer (0.36 against 0.18).
- Andhra Pradesh fails for every model. Its 363 cells have a narrow NO₂ range, so R² is fragile there; median errors are still 6–9 %.

**(d) Towns outside Tamil Nadu, predicted / true:** Bengaluru is still about 0.5× for every model (0.49–0.54). Mysuru, Kolar, Chittoor, Thiruvananthapuram are within ±25 % for the emission–dispersion net and ensemble. Jaffna is over-predicted (1.3–1.4×). No architecture fixes Bengaluru: a megacity is outside the range of Tamil Nadu land use × emission seen in training.

**(e) Learned dispersion kernel:** 50 % of a cell's influence lands within **20 km**, 90 % within **95 km**. This matches published tropospheric NO₂ plume scales (lifetime of a few hours at typical wind speeds, roughly 20–100 km), and it was learned from data with no wind input.

**Choice for the paper.**
- Within-state map: LightGBM (block-CV R² 0.73 at 44 km).
- Transfer to an unmonitored state: emission–dispersion net (Karnataka 0.42) or the ensemble (pooled 0.36).
- Headline architecture: the emission–dispersion net. It is the only model that is both interpretable (an emission map plus a physical spread scale) and the best at transfer. It is not the best inside Tamil Nadu, and that is reported.

---

## 7g. Kaggle version 19: land-use growth → NO₂, with a 2019 → 2023 hindcast

Script `landuse_v19.py`. Outputs are in `results_v19/landuse_v19/` (2019 tile composites in `tiles2019/`, reusable). Runtime 192 min.

**(a) Data check: the 2019 Sentinel-2 does not match the 2023 Sentinel-2. This is a processing problem, not land change.**
- The 2019 scenes mix two processing versions:
  - Dry season: 80 scenes on old baseline 02.11 (no offset) and 64 on reprocessed 05.00 (offset −0.1).
  - Monsoon: 67 old and 40 reprocessed.
- Medians over the same cells, dry season, 2019 vs 2023:

| Feature | 2019 | 2023 |
|---|---|---|
| Red reflectance | 0.118 | 0.082 |
| NDVI | 0.25 | 0.37 |
| Built-up fraction | 0.195 | 0.058 |
| Vegetation fraction | 0.09 | 0.39 |

- Real land cannot lose two-thirds of its built-up area in 4 years. A per-feature median shift cannot repair threshold-based fractions.
- Only 6,843 of 10,145 cells have 2019 coverage in both seasons. 4,941 land cells were evaluated.
- **Consequence:** the measured 2019 → 2023 land-use change is dominated by processing differences. The hindcast and the 2030 projection below cannot validate or reject the growth model.

**(b) The observed NO₂ change itself:** the state-wide median rose +3.5 % (removed before comparing cells). The split-half reliability of the local change is 0.45, so no predictor could exceed a correlation of about 0.67.

**(c) Hindcast: correlation with the observed local NO₂ change (out-of-fold, 44 km blocks):**

| Predictor | All cells | Tamil Nadu | KA + KL + AP |
|---|---|---|---|
| Emission–dispersion net (harmonised) | 0.03 | 0.08 | −0.20 |
| LightGBM (harmonised) | 0.10 | 0.10 | 0.11 |
| Null: land-use change shuffled between cells | 0.01 | 0.01 | −0.05 |
| Built-up gain within 16 km (no model) | 0.08 | 0.09 | −0.02 |
| NO₂ level alone | **0.29** | 0.31 | 0.31 |

- In Tamil Nadu, the land-use predictors are above the null (0.08–0.10 against 0.01) but weak.
- NO₂ level alone is the strongest predictor: already-polluted cells rose relative to their surroundings. That pattern fits either real growth or the Sentinel-5P processor upgrade, and it cannot be separated here.

**(d) Growth stratum: the one clear signal.** The 5 % of cells with the largest measured built-up gain had local NO₂ **+1.6 % ± 0.4 %** relative to their surroundings, against −0.1 % ± 0.1 % elsewhere (about a 4-standard-error difference). The model predicted +0.6 %, the same direction but under-estimated. Because the gain itself is partly a processing artefact, this is supporting evidence only.

**(e) Growth scenarios (emission–dispersion net, all land cells, 5 members). These do not depend on the 2019 data:**
- **One vegetated Tamil Nadu cell** moved 10 / 25 / 50 % of the way to a typical built-up cell: local NO₂ **+0.9 / +2.2 / +4.2 %** (median of 300 cells; interquartile range at 50 %: +2.4 to +6.5 %).
  - 99.7 % of cells rise. Nothing forces a rise, so this response was learned.
  - 56 % of the added NO₂ stays within 20 km.
  - Disagreement between members is about a fifth of the effect.
- **City fringe growth** (10–30 km ring) at 50 %: fringe NO₂ rises by:

| City | Fringe NO₂ rise |
|---|---|
| Salem | +10.3 % |
| Coimbatore | +7.7 % |
| Madurai | +6.4 % (members range from +0.3 to +13.4) |
| Trichy | +4.8 % |
| Mettur | +4.5 % |
| Hosur | +3.1 % |

  - The core rises by 2–6 % and the area 30–60 km out by 0.7–1.5 %.
  - **Chennai (−4.9 %) and Bengaluru (−1.4 %) go down.** Their fringe cells are already more polluting than the "typical built-up" target. The scenario target should be city-specific; this is a known limitation.

**(f) 2030 trend projection: NOT usable.** It continues the 2019 → 2023 land-use change, which is mostly processing artefact. Example: forested Western Ghats cells in Kerala/Coimbatore come out at +55 to +77 %. It is reported here only to record that it was run and rejected.

**What is needed to test change properly (version 20, proposed):**
- Read 2019 and 2023 from one consistently reprocessed archive, Sentinel-2 Collection 1 (`sentinel-2-c1-l2a`, uniform processing baseline). Alternatively, keep only same-baseline scenes.
- Then rerun the hindcast and projection unchanged.

---

## 7h. Kaggle version 20: both years from Collection 1 (same processing)

**Setup.** Same as version 19, but 2019 and 2023 were both read from the uniformly reprocessed Sentinel-2 Collection 1. The processing flags were identical within each year: baseline 05.00 for 2019 and 05.09 for 2023, both with offset −0.1. The 2019 and 2023 features cover 8,068 Sentinel-2 cells; 5,772 cells have both years and valid NO₂. The run took 4.6 h on CPU. The tile summaries are saved in the private dataset.

**Finding 1: the year-to-year mismatch is not a processing problem.** Even with identical processing, the dry-season (Jan–Apr) medians differ sharply:

| Feature | 2019 | 2023 |
|---|---|---|
| Built-up fraction, dry season | 0.178 | 0.055 |
| Built-up fraction, monsoon | 0.234 | 0.091 |
| NDVI, dry season | 0.25 | 0.37 |
| Vegetated fraction, dry season | 0.10 | 0.38 |

Real urban growth cannot remove two-thirds of the built-up area in four years. The likely cause is rainfall: early 2019 followed a weak north-east monsoon, and dry bare soil passes the NDBI/NDVI "built-up" threshold. **Index thresholds on reflectance measure greenness, not urban growth, from one year to the next.** The script flagged this itself: "STILL INCONSISTENT".

**Finding 2: the hindcast therefore has no skill, as expected from finding 1.** The table gives the correlation between observed and predicted local NO₂ change, 2019→2023, out-of-fold:

| Predictor | All cells | Tamil Nadu | Neighbours |
|---|---|---|---|
| EDN | −0.05 | 0.03 | −0.18 |
| LightGBM | 0.00 | 0.05 | −0.10 |
| NULL (changes shuffled between cells) | −0.04 | −0.01 | −0.09 |
| Built-up gain alone | 0.03 | 0.03 | 0.00 |

The ceiling set by the noise in the observed change is about 0.69. A reflectance-index "change" cannot show a land-use signal when the index change is mostly rainfall.

**What still holds (it does not depend on comparing years):**
- **Map skill of the mean NO₂ map:** out-of-fold R² is 0.687 for EDN and 0.723 for LightGBM, in line with version 18.
- **Single-cell scenario**, converting one vegetated cell α of the way to a typical built-up cell:

  | α | Median local NO₂ change | Cells where NO₂ rises | Added NO₂ within 20 km |
  |---|---|---|---|
  | 0.1 | +0.9 % | 100 % | 56 % |
  | 0.25 | +2.4 % | 100 % | 56 % |
  | 0.5 | +4.5 % | 100 % | 56 % |

  This matches version 19 closely (+0.85 / +2.19 / +4.15 %), so the result is stable across the two data reads.
- **Urban-fringe growth scenario** (10–30 km ring, α 0.5), fringe change:

  | City | Fringe NO₂ change |
  |---|---|
  | Madurai | +10.3 % |
  | Salem | +11.6 % |
  | Coimbatore | +8.6 % |
  | Tiruchirappalli | +5.8 % |
  | Thoothukudi | +4.7 % |
  | Chennai | −4.3 % (the "typical" built-up target is cleaner than Chennai's industrial fringe) |

**Design consequence (version 21).** The year-varying input must be a land-cover product that is made to be stable across seasons and years, not a threshold on raw indices. Version 21 uses the Impact Observatory / Esri 10 m Annual Land Use Land Cover V2 (`io-lulc-annual-v02`, Microsoft Planetary Computer, 2017–2023). It is a deep model trained to label land-cover classes from a full year of Sentinel-2 images, which suppresses season and rainfall effects. Sentinel-2 reflectance stays in the model as a time-invariant spatial input.

## 7i. Kaggle version 21: annual land-cover trend 2019–2023 → NO₂ trend

**Inputs.** For each year 2019–2023: class fractions per 5 km cell (water, trees, flooded vegetation, crops, built area, bare ground, rangeland), sampled at 80 m from the 10 m maps. NO₂ is the yearly mean, made local by removing the ~104 km box mean; this cancels COVID 2020–21, each year's meteorology and processor upgrades. Then an OLS trend per cell.

**Models.** Both are trained on the multi-year mean and evaluated out-of-fold with 44 km blocks:
- **A:** EDN on land cover only.
- **B:** EDN on land cover plus time-invariant Sentinel-2 features.

LightGBM is fitted on the same inputs. The predicted NO₂ of a year uses that year's land cover.

**Checks.**
- Map skill.
- NULL with land-cover changes swapped between cells.
- Built-area trend alone; NO₂ level alone.
- Block-bootstrap 95 % intervals; split-half ceiling.
- Built-area stability, i.e. how often built area reverses.
- Growth stratum; named sites.
- Projection to 2030 only for cells with a statistically clear built-area trend.

**Engineering.** Land-cover tiles are read 4 at a time; 4 parallel training processes on CPU (one per GPU with mixed precision on a GPU session). Each year's table is saved as soon as it is made and cached for reuse. The run stops within minutes if the reader fails a sanity check (central Chennai must read as built-up).

**Results (run of 19–20 Dec 2026, 1 h 45 min on CPU; 7,653 cells).**

*The land cover behaves like real growth.*
- Mean built area rose steadily: 12.3, 12.8, 13.1, 13.6 and 14.6 % for 2019–2023. Version 20's index-based reading had shown a fall from 18 % to 5.5 %.
- Between consecutive years, 20–37 % of cells gained more than 1 pp of built area, and only 2–8 % lost that much.
- The 2022→2023 step is larger (37 % of cells gaining), possibly a product-version effect. Version 22 checks robustness without 2023.

*Map skill of the mean NO₂ map* (out-of-fold R², 44 km blocks):

| Inputs | LightGBM | EDN |
|---|---|---|
| Annual land cover + Sentinel-2 | **0.766** | 0.669 |
| Land cover alone | 0.695 | 0.389 |
| Version 18, Sentinel-2 only (reference) | 0.728 | 0.662 |

Land cover + Sentinel-2 gives the best LightGBM map yet.

*First positive observational link between land-use growth and the NO₂ trend.* The observed local trend has a split-half ceiling of about 0.70. Correlation with it, with 95 % block-bootstrap intervals:

| Predictor | All cells | Neighbouring states |
|---|---|---|
| Built-area trend within 16 km (model-free) | 0.150 (0.08–0.23) | 0.251 (0.11–0.38) |
| Built-area trend in the cell | 0.109 (0.06–0.16) | — |
| EDN on land cover alone | 0.086 (0.03–0.14) | 0.145 (0.04–0.26) |
| NULL (land-cover changes swapped between cells) | −0.045 | −0.04 |

- The built-area correlation stays positive after controlling for the NO₂ level: partial r = 0.135.
- *Growth stratum:* the top 5 % of cells by built-area trend (≥ 1.84 pp/yr) show a local NO₂ trend of **+0.41 %/yr (SE 0.08)**, against −0.02 %/yr elsewhere, a difference of about 5 standard errors.

*Limitation.*
- Models trained on the mean map (space-for-time) carry only part of the trend signal. Adding static Sentinel-2 features removes it (EDN B r ≈ 0), because static features dominate a level model.
- The 2030 projection from these models is therefore conservative: +0.55 % mean in Tamil Nadu, +1.0 % in growth cells, about +4 % around Coimbatore.

**Version 22** learns the trend directly (longitudinal model, out-of-fold); see §7j.

## 7j. Kaggle version 22: longitudinal land-cover model of the local NO₂ trend

**Target.** Each cell's local NO₂ trend.

**Inputs.** Land cover only: the trend and mean of each class, in the cell and in 16–104 km rings. Static Sentinel-2 features are added as an optional variant.

**Models, all out-of-fold over 44 km blocks with 3 block grids:**
- Ridge on built-area trend.
- Ridge on all class trends.
- LightGBM (main model).
- LightGBM + Sentinel-2.
- NULL with trends swapped between cells.

**Other analyses.**
- Transfer test: trained on Tamil Nadu, tested on the neighbouring states with a 20 km gap.
- Robustness: NO₂ trend over 2019–2025, and a 2019–2022 window that drops the 2023 map.
- Dose–response by decile; effect size in % NO₂ per pp of built area, with bootstrap intervals.
- Projection to 2030.

**Results (5 min on CPU, 7,653 cells).** Out-of-fold correlation with the observed local NO₂ trend, 2019–2023 (ceiling about 0.70):

| Predictor | All cells | Neighbouring states |
|---|---|---|
| Ridge on built-area trend | 0.110 | 0.198 |
| LightGBM: trends + class means | 0.173 | 0.308 |
| LightGBM + Sentinel-2 | 0.245 | 0.315 |
| NULL (trends swapped between cells) | 0.142 | 0.258 |
| Built-area trend within 16 km (model-free) | 0.150 | 0.251 |

With the 2019–2025 NO₂ trend the LightGBM model reaches 0.271 over all cells and 0.447 in the neighbouring states.

**How to read this.**
- The NULL scores nearly as well as the real model. So the flexible model's skill comes mostly from **static** land cover, i.e. where NO₂ tends to rise, not from **growth**.
- Trained on Tamil Nadu only, the flexible model does not transfer to the neighbouring states (r ≤ 0).

**What is robust and specific to growth is the simple dose–response.**
- **Effect size:** each pp/yr of built-area growth within 16 km goes with:

  | NO₂ window | Local NO₂ trend per pp/yr of growth | 95 % CI |
  |---|---|---|
  | 2019–2023 | +0.54 %/yr | 0.26–0.80 |
  | 2019–2025 | +0.34 %/yr | 0.18–0.49 |
  | 2019–2022 (no 2023 map) | +0.33 %/yr | 0.05–0.61 |

- **Dose–response:** across deciles of built-area growth, the local NO₂ trend rises monotonically from −0.47 to +0.30 %/yr (2019–2023).
- The version 22 projection from the flexible model is therefore not used: it is driven by static patterns, giving e.g. Bengaluru −13 % and Mettur +21 %.

## 7k. Kaggle version 23: the growth effect with controls, placebos and spatial reach

The growth coefficient is tested under four nested sets of controls:
- **C0:** none.
- **C1:** NO₂ level.
- **C2:** C1 + static land cover in the cell and rings.
- **C3:** C2 + 20 principal components of Sentinel-2.

Further checks:
- **Placebo exposures:** water, tree, crop and rangeland trends.
- **Spatial reach:** cell, 5–16, 16–38, 38–60 and 60–104 km annuli entered jointly.
- **Paired block bootstrap** of the flexible model against its NULL.
- **Projection to 2030** from the controlled effect, with intervals.

**Results (10 min on CPU, 7,653 cells; 44 km block bootstrap, 1,000 reps).** Effect = % per year of local NO₂ trend per pp/yr of built-area growth within 16 km.

All cells:

| Controls | NO₂ 2019–2023 | NO₂ 2019–2025 | NO₂ 2019–2022 |
|---|---|---|---|
| C0 none | 0.54 (0.27–0.79) | 0.34 (0.18–0.48) | 0.33 (0.06–0.60) |
| C1 + NO₂ level | 0.38 (0.10–0.63) | 0.34 (0.19–0.49) | 0.21 (−0.06–0.47) |
| C2 + static land cover | **0.45 (0.22–0.62)** | **0.34 (0.20–0.44)** | 0.26 (−0.02–0.46) |
| C3 + Sentinel-2 | 0.40 (0.20–0.57) | 0.30 (0.17–0.41) | 0.21 (−0.03–0.39) |

- **Robust to confounders.** In the two longer windows the effect stays positive with intervals above zero under every set of controls; it shrinks by at most a third from C0 to C3. The 2019–2022 window, with one map fewer, points the same way but is marginal: its intervals just reach zero.
- **By region.**
  - In the neighbouring states the 2019–2025 effect stays significant under all controls: 0.22–0.53.
  - Within Tamil Nadu alone the effect is positive but not significant once controlled: 0.08–0.17. Most likely, Tamil Nadu's NO₂ trend is shaped by large point sources (Mettur, Neyveli, Thoothukudi and Ennore power plants), which land cover cannot see.
- **Placebos pass** (C2):

  | Growth in | Effect | 95 % CI |
  |---|---|---|
  | Built area | **0.34–0.45** | above zero |
  | Water | 0.03 to 0.15 | includes zero |
  | Crops | −0.05 to −0.02 | includes zero |
  | Rangeland | 0.03 to 0.09 | includes zero in two of three windows |
  | Trees | −0.09 to −0.05 | slightly negative (greening, a plausible small decrease) |

  Only built-area growth raises NO₂.
- **Spatial reach.** With the annuli entered jointly, the effect sits in the **5–16 km ring**: 0.30–0.39, intervals above zero. The cell itself shows about 0.02–0.04, and the outer rings are not significant. NO₂ is a near-field pollutant: the increase from a growing area spreads over the surrounding ~15 km (traffic and plume dilution). This is consistent with the version 18 learned kernel (half of the weight within about 20 km).
- **Machine-learning check.** A flexible LightGBM adds no growth signal beyond static land cover: the gap to the NULL is +0.03, CI −0.02 to 0.08. **The publishable growth result is therefore the transparent controlled regression, not a black box.**
- **Projection to 2030** (2023 built-area trends continued, controlled effect 0.34 with its interval):

  | Area | Local NO₂ change to 2030 | 95 % CI |
  |---|---|---|
  | Tamil Nadu (mean) | +1.2 % | 0.7–1.6 |
  | Karnataka | +1.6 % | |
  | Andhra Pradesh | +1.8 % | |
  | Hosur | +3.7 % | 2.1–4.9 |
  | Coimbatore | +3.4 % | |
  | Mysuru | +2.4 % | |
  | Madurai | +2.4 % | |
  | Tiruchirappalli | +2.3 % | |
  | Bengaluru | +1.8 % | |
  | Chennai | +0.7 % | slow growth, already built |

  These are **growth-attributable** changes relative to the surrounding region; they do not include fleet, fuel or emission-standard changes.

### Headline findings of the land-use study (versions 18–23)
1. **Mapping NO₂ from land use:** the out-of-fold R² of the mean map is 0.766 with LightGBM on annual land cover plus Sentinel-2, at 44 km blocks; the best previous result was 0.728.
2. **Growth → NO₂, observed over time:** each pp/yr of built-area growth within 16 km raises the local NO₂ trend by about 0.3–0.45 %/yr. This holds against NO₂ level, static land cover and Sentinel-2 controls, with monotone dose–response, placebo land-cover classes showing no effect, and a near-field reach (5–16 km).
3. **Scenarios** (versions 19/20): converting one green cell halfway to built-up adds about 4.5 % local NO₂, with 56 % of the added NO₂ within 20 km.
4. **Limits:**
   - Reflectance-index change is rainfall-dominated and unusable year to year (version 20).
   - Flexible models do not learn growth beyond static land cover (versions 22–23).
   - Within Tamil Nadu alone the controlled growth effect is not significant, plausibly because of point-source NO₂.

## 7l. Kaggle version 24: a network that learns growth (trained on land-use change)

**Design.** The emission–dispersion network is trained on the panel of years: one shared network maps each year's land cover to that year's NO₂. The loss has two terms, each normalised by its target variance:
- **Level:** the multi-year mean map.
- **Change:** within-cell year-to-year deviations of *local* predicted NO₂ against *local* observed NO₂.

Within-cell deviations remove everything static, so the change term can only be fitted through land-cover change.

**Run.** 84 networks on 2 × T4 GPUs (2 processes per GPU, fp16 emission MLP): 6 min of training, 15 min of GPU session in total. Every network's training was logged: median 401 epochs run, best epoch median 300, early stopping on spatially held-out validation blocks. The networks really trained.

**Results.** Local NO₂ trend 2019–2023, out-of-fold over 44 km blocks:

| Model | r (95 % CI) | Learned growth effect (observed 0.54) | Map R² |
|---|---|---|---|
| A: land cover only, λ = 1 | 0.115 (0.05–0.18) | 0.47 | 0.44 |
| B: + Sentinel-2, λ = 1 | 0.106 (0.04–0.17) | 0.29 | 0.68 |
| **B, λ = 3** | **0.140 (0.08–0.20)** | 0.27 | 0.65 |
| B, level loss only (space-for-time) | −0.022 | 0.13 | 0.67 |
| NULL (changes swapped), λ = 1 | 0.064 | 0.26 | 0.67 |

- **The change-trained networks clearly beat space-for-time.** Paired gaps are +0.13 to +0.16, with intervals above zero.
- **They also beat the NULL:** B λ = 3 by +0.076 (CI 0.03–0.13); B λ = 1 by +0.042 (0.004–0.08).
- The land-cover-only network's learned growth effect, 0.47, is close to the observed 0.54.
- The learned dispersion kernel puts 50 % of the weight within 19 km and 90 % within 95 km, the same as version 18.
- **Caveats:**
  - The NULL used λ = 1 while the best model used λ = 3. Version 26 matches them.
  - Transfer from Tamil Nadu to the neighbours is weak (0.07, about the same as the NULL).
- **2030 projection** (B λ = 3, growth cells):

  | Area | Local NO₂ change to 2030 |
  |---|---|
  | Tamil Nadu (mean) | +0.6 % |
  | Tamil Nadu growth cells | +1.05 % |
  | Coimbatore | +2.8 % |
  | Hosur | +2.0 % |
  | Madurai | +1.8 % |

  These are close to the controlled-regression projection (version 23: Tamil Nadu +1.2 %, Coimbatore +3.4 %, Hosur +3.7 %).

**Version 25** (power-plant controls) and **version 26** (matched NULLs, λ 3/10, optional monotone prior, 8 members, 2 block grids) follow.

## 7m. Kaggle version 25: is the weak Tamil Nadu result caused by power plants?

**Setup.** 49 thermal plants from the WRI Global Power Plant Database, 20 of them ≥ 500 MW. Cells within 30 km of a big plant: 262, which is 5.5 % of Tamil Nadu cells and 0 % of neighbouring-state cells.

**Plant zones behave differently.** Their local NO₂ trend is strongly upward, while elsewhere it is flat:

| NO₂ window | Plant zones | Elsewhere |
|---|---|---|
| 2019–2023 | +0.73 %/yr (SE 0.18) | −0.03 %/yr |
| 2019–2022 | +0.80 %/yr | −0.01 %/yr |
| 2019–2025 | +0.28 %/yr | −0.01 %/yr |

Point sources clearly drive NO₂ change there, independently of land cover.

**The growth effect with plant controls** (C4 = static land cover + plant exposure at 10/25/50 km):
- **All cells:** 0.43 (0.21–0.61) for 2019–2023 and 0.34 (0.20–0.44) for 2019–2025. Essentially unchanged by the control, so it is robust.
- **Tamil Nadu, excluding the 30 km plant zones** (C2): 0.21 (−0.03–0.50, one-sided p 0.05) for 2019–2023, up from 0.17. For 2019–2025 it is 0.10 (−0.09–0.29).
- **Conclusion: power plants explain part, not all,** of the weak within-Tamil-Nadu estimate. The effect within Tamil Nadu is positive in every specification but imprecise. The pooled and neighbouring-state estimates are significant.

## 7n. Kaggle version 26: growth network with matched controls

**Setup.** 2 × T4, 576 networks trained out-of-fold in 47 min: 7 designs × 5 folds × 8 members × 2 block grids, plus transfer. Every growth model has a NULL with the **same** loss weight, trained on land-cover changes swapped between cells and scored on real inputs. Median 386 epochs run, best epoch 285 (early stopping on held-out blocks).

**Local NO₂ trend 2019–2023, out-of-fold (Pearson r, 95 % block-bootstrap CI):**

| Model | All cells | Tamil Nadu | Neighbours | Implied growth effect | Map R² |
|---|---|---|---|---|---|
| B_l10 (land cover + S2, change weight 10) | **0.154** (0.10–0.21) | 0.119 | **0.227** | 0.25 | 0.56 |
| B_l3 | 0.147 (0.09–0.20) | 0.123 | 0.192 | 0.29 | 0.65 |
| B_l3_mono (monotone built prior) | 0.145 | 0.127 | 0.180 | 0.27 | 0.64 |
| A_l3 (land cover only) | 0.126 | 0.106 | 0.172 | 0.45 | 0.43 |
| NULL_B_l10 / NULL_B_l3 | 0.075 / 0.075 | 0.062 | 0.11–0.13 | — | 0.59–0.66 |

Observed growth effect (same regression on the observed trend): 0.535.

**Matched gaps over the NULL (paired block bootstrap):** B_l10 +0.079 (0.039–0.122, p < 0.001); B_l3 +0.072 (0.035–0.113); B_l3_mono +0.070 (0.029–0.114); A_l3 +0.051 (−0.004–0.110, p 0.04). **The monotone prior adds nothing** (−0.002, CI −0.012–0.007), so the network already learns that more built area means more emission.

**What this settles:** with the NULL trained exactly the same way, the growth network's advantage stays clear and is not an artefact of the loss weight. The network learns about half the observed growth effect (0.25–0.29 of 0.535). The land-cover-only network learns almost all of it (0.45) but fits the map worse.

**Still weak:** transfer from Tamil Nadu only to the neighbours (B_l3 0.055 vs NULL 0.068). Tamil Nadu alone does not carry enough clean growth signal (see §7m: power-plant zones). Version 27 removes plant zones from the change loss and adds a trend target.

**Projection to 2030 (B_l10, growth cells continue):** Tamil Nadu +0.53 % mean (+0.93 % in growth cells). Coimbatore +1.8 %, Madurai +1.5 %, Trichy +1.3 %, Hosur +1.2 %, Mysuru +1.1 %, Chennai −0.2 %. Learned dispersion: 50 % within 20 km, 90 % within 97 km.

## 7o. Kaggle version 27: power-plant zones out of the change loss, and a trend target

**Setup.**
- Cells within 30 km of thermal plants ≥ 500 MW (WRI database, fixed in advance; 262 cells, 261 in Tamil Nadu) are removed from the **change** term of the loss (`_pm`). They are kept in the level term.
- **Trend designs** fit each cell's 2019–2023 local NO₂ trend directly, instead of yearly deviations.
- Every design has a matched NULL.
- 512 networks in 29 min on 2 × T4.

**Local NO₂ trend, out-of-fold r (95 % CI):**

| Model | All | Beyond plant zones | Tamil Nadu beyond plants | Neighbours | Map R² |
|---|---|---|---|---|---|
| **B_trend_pm** | **0.166** (0.11–0.22) | **0.191** (0.14–0.25) | 0.135 | **0.274** (0.17–0.37) | 0.50 |
| B_l10_pm | 0.135 | 0.163 | 0.130 | 0.217 | 0.57 |
| B_l10 (as v26) | 0.152 | 0.164 | 0.133 | 0.226 | 0.56 |
| A_trend_pm (land cover only) | 0.126 | 0.153 | 0.119 | 0.188 | 0.28 |
| NULL_B_trend_pm | 0.086 | 0.080 | 0.043 | 0.155 | 0.54 |
| NULL_B_l10_pm | 0.063 | 0.060 | 0.033 | 0.128 | 0.60 |

**Gaps over the matched NULL (paired block bootstrap):**

| Model | All cells | Beyond plant zones |
|---|---|---|
| B_trend_pm | +0.080 (0.027–0.135) | **+0.111** (0.059–0.165) |
| B_l10_pm | +0.072 (0.023–0.119) | +0.102 (0.062–0.143) |
| A_trend_pm | +0.040 (n.s.) | +0.073 (0.014–0.130) |

Trend target vs deviation target: +0.031 (−0.004–0.065, p 0.03).

Masking the plant zones does not change the cross-validated score on its own (B_l10_pm vs B_l10: −0.001 beyond plants).

**Transfer, trained on Tamil Nadu beyond plant zones only, tested on Karnataka/Kerala/Andhra (20 km gap):**

| Model | r | 95 % CI | NULL |
|---|---|---|---|
| **B_trend_pm** | **0.191** | 0.025–0.321 | 0.022 |
| B_l10_pm | 0.134 | — | 0.047 |

In v26 transfer failed (0.055 vs 0.068). **The first time a network trained only on Tamil Nadu predicts where NO₂ rises in other states better than its control.** The test-side slope (observed on predicted) is 1.18, so the scale is right too.

**Interpretation.**
- Removing point-source cells and fitting the trend directly gives the network a cleaner growth signal.
- The model-implied growth effect is 0.29 (observed 0.535).
- The cost is a weaker static map (R² 0.50 vs 0.56–0.65), which is the expected trade-off of a change-weighted model.

**Projection to 2030 (B_trend_pm):**
- Tamil Nadu +1.6 % mean, +2.6 % in growth cells.
- Madurai +4.9 %, Trichy +2.9 %, Coimbatore +2.5 %, Hosur +2.2 %, Chennai +0.7 %.
- Member SD 0.4–1.0 pp.
- Kernel: 50 % within 18 km.

**Next (v28):** check the transfer gain:
- paired transfer gap;
- reverse direction (neighbours → Tamil Nadu);
- more members;
- trend weight 3 (to recover map skill).

## 7p. Kaggle version 28: the transfer result is robust

**Setup.**
- 448 networks, 23 min on 2 × T4.
- Trend designs with power-plant zones removed from the change loss, at change weight 10 and 3. Each has a matched NULL.
- Transfer in both directions, each with 16 members in two independent seed sets.
- Paired block-bootstrap gaps.

**Cross-validated local NO₂ trend (r, 95 % CI) and map skill:**

| Model | All cells | Beyond plant zones | Neighbours | Gap vs matched NULL (beyond plants) | Map R² |
|---|---|---|---|---|---|
| B_trend_pm (weight 10) | 0.163 (0.10–0.22) | 0.183 | 0.263 | +0.115 (0.062–0.174) | 0.51 |
| **B_trend3_pm (weight 3)** | 0.152 (0.10–0.21) | 0.176 | 0.248 | +0.104 (0.055–0.148) | **0.61** |
| NULLs | 0.075–0.079 | 0.067–0.072 | 0.14–0.15 | — | 0.54–0.63 |

Weight 10 vs weight 3: +0.011 (−0.011–0.032), not significant.

**Weight 3 is the recommended final model:** the same growth skill, and the static map is close to the space-for-time network.

**Transfer between regions** (20 km gap; Tamil Nadu plant zones excluded; r):

| Direction | Model | Seeds A | Seeds B | All 16 | Matched NULL | Paired gap (95 % CI) |
|---|---|---|---|---|---|---|
| Tamil Nadu → neighbours | B_trend_pm | 0.191 | 0.175 | 0.185 | 0.022 | **+0.163 (0.082–0.245)** |
| Tamil Nadu → neighbours | B_trend3_pm | 0.199 | 0.177 | 0.188 | 0.012 | **+0.177 (0.106–0.247)** |
| neighbours → Tamil Nadu | B_trend_pm | 0.145 | 0.146 | 0.147 | −0.060 | **+0.207 (0.064–0.332)** |
| neighbours → Tamil Nadu | B_trend3_pm | 0.122 | 0.132 | 0.128 | −0.065 | **+0.193 (0.061–0.310)** |

Observed-on-predicted slope in transfer: 0.9–1.2 (correct scale).

**Conclusion.** The change-trained network learns a land-use → NO₂-change relation that carries across states in both directions:
- Independent seed sets agree to within 0.02.
- The NULLs, which see the same static inputs and the same loss, do not transfer at all.
- The v27 rerun reproduced exactly (identical seeds → identical projection), so the pipeline is deterministic.

This is the central result for the paper: **a network learns land-use growth → NO₂ change, out of region, without weather or NO₂ history as inputs.**

## 7q. Kaggle version 29: final growth model, 2030 projection, maps

**Final model: B_trend3_pm.** This is an emission-dispersion network:
- **Inputs:** annual land cover plus static Sentinel-2.
- **Loss:** level + 3 × local-trend loss, with power-plant zones left out of the change term.
- **Ensemble:** 16 members trained on all cells. Median 438 epochs run, best epoch 338. About 2 min on 2 × T4.
- **In-sample fit:** map R² 0.72, trend r 0.34. The out-of-fold values (v28) are the ones to quote: 0.61 and 0.152.
- **Learned dispersion:** 50 % within 18 km, 90 % within 94 km.
- **Saved outputs:** weights (`results_v29/landuse_v29/weights/`), grids (`grid_*.npy`) and `maps.png`.

**Projection to 2030.** Only growth cells change (a significant built-area trend, > 0.5 pp/yr). Everything else is held at 2023. The range in brackets is the 5–95 % spread across the 16 members.

| Region | Mean change, trend scenario | In growth cells | Fast-growth scenario (2 × trend), growth cells |
|---|---|---|---|
| Tamil Nadu | +1.2 % (0.7–1.6) | +2.0 % | +3.3 % |
| Karnataka | +1.3 % (0.8–1.8) | +1.8 % | +2.5 % |
| Kerala | +2.0 % (1.3–2.5) | +5.5 % | +9.5 % |
| Andhra Pradesh | +1.1 % (0.4–1.9) | +1.5 % | +2.2 % |

| City (15 km) | Built-area growth (pp/yr) | NO₂ change by 2030 | Member 5–95 % | Fast scenario |
|---|---|---|---|---|
| Madurai | 1.08 | **+3.6 %** | 1.4–4.6 | +6.5 % |
| Coimbatore | 1.41 | **+3.0 %** | 1.5–4.0 | +5.1 % |
| Hosur | 1.52 | +2.5 % | 1.2–3.8 | +4.1 % |
| Tiruchirappalli | 1.05 | +2.5 % | 1.8–3.0 | +3.8 % |
| Mysuru | 1.14 | +2.0 % | 1.5–2.4 | +3.6 % |
| Bengaluru | 0.30 | +0.7 % | −0.3–1.7 | +0.9 % |
| Chennai | 0.19 | +0.4 % | −0.2–0.8 | +0.2 % |
| Salem / Thoothukudi | 0.6–0.7 | −0.5 / −1.1 % | — | — |

**Reading the maps.**
- **Learned emission field:** it recovers the known sources without being told where they are: Chennai, Bengaluru, Coimbatore, Madurai, Trichy, Salem, Thoothukudi and the highway corridors.
- **Projected increases:** they follow the built-up fringe of the fast-growing mid-size cities, Madurai–Trichy and Coimbatore.
- **Mature metros** (Chennai, Bengaluru) grow little in new built area, so their projected change is small.

**Caveat to check (v30).** The single largest projected increase is in the Western Ghats hills on the Tamil Nadu–Kerala border (~76.6° E, 9.6° N). It comes from an io-lulc built-area trend above 3 pp/yr. That is implausibly fast for that terrain and may be a classification artefact, and that patch also has the largest member spread. Until it is cross-checked against a second land-cover product, the Kerala growth-cell figure (+5.5 %) should not be quoted. The Tamil Nadu city results do not depend on it.

## 7r. Kaggle version 30: checking the land-cover input against ESA WorldCover

**Why.** Every growth result rests on one land-cover product (io-lulc). Its biggest "growth" patch, in the Western Ghats, looked implausible. Version 30 compares it with an independent product, ESA WorldCover 10 m (2020, 2021), on the same 5 km grid. CPU only, about 2 min.

**Built-up level agreement** (r per cell, 2021):

| Region | r | io-lulc mean built | WorldCover mean built |
|---|---|---|---|
| Karnataka | 0.95 | 11.5 % | 5.2 % |
| Andhra Pradesh | 0.87 | 6.8 % | 1.8 % |
| Tamil Nadu | 0.85 | 11.8 % | 4.3 % |
| Kerala | 0.46 | 25.9 % | 2.0 % |
| Western Ghats box | 0.55 | 34.5 % | 1.4 % |

io-lulc maps whole settlements, while WorldCover maps building pixels, so io-lulc reads about 3 × higher. The two rank cells the same way in Tamil Nadu, Karnataka and Andhra.

**Change 2020 → 2021:** no agreement (r ≈ 0). ESA states the 2020 and 2021 maps use different algorithms, so their difference is not a change product. This test is uninformative rather than negative.

**The Western Ghats patch is an artefact.**
- io-lulc: 35 % built, with +9.95 pp built and −9.79 pp trees between 2019 and 2023.
- WorldCover: 96 % trees and 1 % built.
- So io-lulc has relabelled forest or plantation as built-up.

**Calibrated conflict mask (for v31).** A conflict cell meets both conditions:
- io-lulc built > 5 %;
- WorldCover built is more than 2 SD below what the io-lulc level predicts (log–log fit, SD 0.91).

Result: **524 cells (5.4 %)**, 75 % forest in WorldCover. io-lulc shows them "growing" twice as fast as other cells (3.7 vs 1.9 pp, 2019–2023). The mask uses the two land-cover products only, never NO₂.

**First, too strict rule (not used).** It flagged growth cells where WorldCover built < ½ io-lulc built: 90 % of growth cells. It ignored the 3 × definitional difference. With it, projected Tamil Nadu change to 2030 fell from +1.17 % to +0.16 %, and only Coimbatore (+1.2 %) and Madurai (+0.8 %) kept a clear signal. This is a lower bound, not an estimate.

**Reproducibility.** The saved v29 weights, loaded on CPU, reproduce the v29 projection to the second decimal.

**Consequence.** The growth network and projection must be re-checked with conflict cells out of the change loss and their growth switched off (v31). The v28 results to compare against are in §7p; seeds are identical.

## 7s. Kaggle version 31: results hold with the land-cover artefact removed

**Setup.** Same as v28: same designs, seeds, folds and transfer. The only change is that the 524 io-lulc/WorldCover conflict cells (§7r) are removed from the change loss and from the transfer training masks. 408 of them are evaluated cells. The final 16-member ensemble was retrained the same way, and the projection switches off the conflict cells' growth (137 growth cells affected). GPU: about 40 min.

**Final model B_trend3_pm, v28 → v31:**

| Measure | v28 | v31 (conflicts removed) |
|---|---|---|
| Local-trend r, all cells | 0.152 | 0.146 (0.10–0.19) |
| r beyond plant zones | 0.176 | 0.168 |
| r beyond plants and conflicts | — | 0.147 |
| Gap vs matched NULL (beyond plants and conflicts) | +0.104 (beyond plants) | **+0.094 (0.052–0.138)** |
| Transfer TN → neighbours, gap vs NULL | +0.177 | **+0.166 (0.096–0.236)** |
| Transfer neighbours → TN, gap vs NULL | +0.193 | **+0.157 (0.054–0.244)** |
| Map R² (out of fold) | 0.61 | 0.61 |

**Conclusion.** Every growth result survives removing the land-cover artefact, with changes within about 0.01–0.04 (inside the CIs). **The network's growth skill does not come from misclassified forest.**

**Final projection to 2030 (trend scenario, v31 final ensemble; member 5–95 %):**

| Region | Mean | In growth cells | Fast-growth scenario (growth cells) |
|---|---|---|---|
| Tamil Nadu | **+1.19 % (0.85–1.59)** | +2.12 % | +3.45 % |
| Karnataka | +1.42 % (0.95–1.90) | +1.91 % | +2.61 % |
| Kerala | +0.60 % (0.42–0.76) | +1.75 % | +3.29 % |
| Andhra Pradesh | +1.16 % (0.32–1.95) | +1.57 % | +2.32 % |

Kerala fell from +2.03 % to +0.60 %: its v29 figure was the artefact.

| City | NO₂ change by 2030 | Member 5–95 % | Fast scenario |
|---|---|---|---|
| Madurai | **+3.8 %** | 1.9–5.2 | +6.7 % |
| Coimbatore | **+3.0 %** | 1.8–3.9 | +5.1 % |
| Hosur | +2.6 % | 1.4–3.7 | +4.3 % |
| Tiruchirappalli | +2.5 % | 2.0–3.0 | +3.9 % |
| Mysuru | +2.0 % | 1.5–2.4 | +3.6 % |
| Bengaluru | +0.8 % | 0.0–1.7 | +1.1 % |
| Chennai | +0.4 % | −0.1–0.9 | +0.3 % |

**These are the numbers to quote.** Maps: `results_v31/landuse_v31/final/maps.png` (copy at `figures_final_maps_v31.png`).

The Madurai–Trichy belt has the largest member spread (up to about 2 pp). Its projection is the least certain, though all members agree on the sign.

## 7t. Kaggle version 32: forward-in-time test (train 2019–2021, predict the 2022–2023 change)

**Setup.**
- Networks are trained on land cover and NO₂ of 2019–2021 only.
- They are then given the unseen 2022–2023 land cover and must predict the local NO₂ change: mean 2022–23 minus mean 2019–21.
- Two settings: held-out years only, and held-out years plus held-out 44 km blocks.
- Every design has a matched NULL. Plant zones and land-cover conflict cells are out of the change loss.
- 384 networks, 13 min on 2 × T4.

**Forward change, r (95 % CI), all cells:**

| Predictor | r | Partial r given past trend and level |
|---|---|---|
| **Built-up change within 16 km (raw land-cover change)** | **0.154 (0.080–0.226)** | 0.149 |
| B_trend3_pm network, years only | 0.085 (0.029–0.149) | 0.071 |
| B_trend3_pm network, years and blocks | 0.074 (0.026–0.126) | 0.062 |
| Matched NULLs | 0.043–0.053 | ~0.04 |
| NO₂'s own past trend 2019–21, extrapolated | 0.056 (n.s.) | ≈ 0 |

**Network vs matched NULL:**
- All cells: +0.031 (0.000–0.062, p 0.025).
- Beyond plants and conflicts: +0.037 (0.007–0.067).
- Neighbours: +0.045 (−0.004–0.101).
- Within Tamil Nadu: not significant.

**What it means.**
1. **Land-use change genuinely forecasts future NO₂ change, out of time.** Built-up change predicts the 2022–23 local NO₂ change (r 0.15; 0.25 in the neighbouring states). NO₂'s own past trend does not (partial r ≈ 0): the land-use signal is not persistence.
2. **The network trained on only three years captures about half of that signal**: weaker than the simple land-cover-change predictor, though still above its NULL. Three years give the trend term little to learn from. The trained-on-five-years network is tested against real future years (2024–25) in v34.
3. **For the forecast claim**, report the land-cover-change predictor (transparent, out-of-time validated) alongside the network, not the network alone.

## 7u. Kaggle version 34: real future check (2024–2025 NO₂, never used) — the network forecast fails

**Setup (CPU, 11 min).**
- **Network:** the v31 final ensemble (trained on 2019–2023), fed land cover extrapolated along each cell's 2019–2023 trend (as the 2030 projection does). It predicts the local NO₂ change from 2022–23 to 2024–25.
- **Compared with:**
  - a simple built-up-change predictor, slope fitted on 2019–23;
  - NO₂ persistence (each cell's 2019–23 local trend continued);
  - placebos with land-cover trends permuted between cells.
- All 7,653 cells have NO₂ in 2024 and 2025.

**Results (r with the observed 2024–25 change; 95 % CI):**

| Forecast | All | Tamil Nadu | Neighbours | Partial r given persistence |
|---|---|---|---|---|
| Network (v31 final) | **−0.114** (−0.16 to −0.07) | −0.133 | −0.102 | 0.007 (all) / −0.04 (TN) / 0.08 (nb) |
| Simple built-up change | −0.007 (−0.07 to 0.05) | −0.033 | 0.015 | **0.069** (all) / 0.01 (TN) / **0.12** (nb) |
| NO₂ persistence | **−0.457** | −0.492 | −0.437 | — |

Growth cells changed by −0.18 % against +0.12 % for other cells in 2024–25. The network predicted +0.22 % against −0.13 %.

**Interpretation (honest).**
1. **Local NO₂ trends strongly mean-revert.** Where local NO₂ rose in 2019–23 it fell back in 2024–25 (r −0.46). A large part of any 4–5-year local trend is transient: retrieval noise, one-off events, the COVID dip and rebound.
2. **The network trained on 2019–23 trends partly learned those transients.** Its forecast correlates 0.26 with the past trend, so it inherits the reversal (r −0.11). Beyond persistence it has no forward skill (partial r ≈ 0).
3. **Land use still carries a small forward signal beyond mean reversion.** The simple built-up predictor has partial r **+0.07** overall and **+0.12** in the neighbouring states, but ≈ 0 within Tamil Nadu. This matches v32 (r 0.15 for 2022–23).
4. **Consequence for the paper.**
   - The cross-sectional growth evidence stands: matched-NULL gaps, cross-state transfer, the v23/v25 regressions including the 2019–25 window (0.34, CI 0.20–0.44).
   - The 2030 projection from the 2019–23-trained network is **not validated as a forecast** and must be presented as a scenario.
   - A 2-year horizon is very short: land cover barely changes in 2 years, so the test has little land-use signal to work with.

**Next (v35).** Retrain the growth network on the **full 2019–2025 NO₂ record** (7-year trend target with land cover 2019–23), so transients average out instead of being learned. Then re-test with spatial CV, transfer and a matched NULL, and compare with the 2019–25 regression effect (0.34).

## 7v. Kaggle version 33: map gaps filled

**Cause of the blank patches.** The blank patches (coast east of Neyveli to Puducherry, west of Hosur, Palakkad) were cells whose season-0 Sentinel-2 composite has almost no clear pixels: 11–14 % of those cells, against 94–100 % in season 1. The cell filter required every composite to be complete. NO₂ and io-lulc land cover are complete there.

**Fix.** Version 33 keeps those cells. Their Sentinel-2 features are set to 0, and the existing coverage channel (0) tells the network Sentinel-2 is absent, so it relies on land cover there. Evaluated cells: 7,653 → **8,787** (+1,134). Everything else as v31.

**Results (B_trend3_pm, 2019–2023 local trend, out of fold):**

| Scope | r (95 % CI) | Gap vs matched NULL |
|---|---|---|
| All 8,787 cells | 0.124 (0.06–0.19) | +0.081 (0.028–0.129) |
| Beyond plants and conflicts | 0.149 (0.10–0.20) | +0.081 (0.034–0.127) |
| Neighbouring states | 0.284 (0.17–0.38) | — |
| **Newly added cells only (1,134)** | 0.021 (−0.15–0.21) | (NULL −0.049) |

- **Map R²:** 0.55 on all cells (0.61 in v31 on the cells with full Sentinel-2).
- **Transfer gaps vs NULL:** Tamil Nadu → neighbours +0.160 (0.056–0.281); neighbours → Tamil Nadu +0.124 (0.034–0.215).

**Reading it.**
- The growth evidence holds with the larger cell set.
- **In the newly added cells the network has no measurable trend skill.** Without Sentinel-2 it relies on land cover alone, and the 1,134 cells give a wide CI. Their map values are a land-cover-only estimate and should be flagged as lower confidence in figures.
- The filled area includes Neyveli. Neyveli is a lignite power-station complex, a point source that land cover cannot see. It shows as a strong learned emission spot and a +2–3 %/yr observed local trend.

**Projection to 2030** (final ensemble, conflicts' growth off):

| Region | Mean | 5–95 % |
|---|---|---|
| Tamil Nadu | +1.34 % | 0.84–1.84 |
| Karnataka | +1.63 % | — |
| Kerala | +0.86 % | — |

Scenario only; see §7u. Maps: `figures_final_maps_v33_filled.png`.

## 7w. Kaggle version 35: growth network trained on the full 2019–2025 record

**Setup.** As v33 (8,787 cells), but the trend target and the score are each cell's local NO₂ trend over all seven years 2019–2025, and the level target is the 2019–25 mean. Inputs are land cover 2019–2023. Purpose: stop the network learning transients that reverse (§7u). A check confirms the 7-year target reaches training.

**Results (B_trend3_pm; 7-year local trend, out of fold):**

| Scope | r (95 % CI) | Matched NULL |
|---|---|---|
| All | 0.114 (0.03–0.19) | 0.065 |
| **Tamil Nadu** | **−0.013** (−0.09–0.06) | −0.033 |
| **Karnataka + Kerala + Andhra** | **0.319** (0.19–0.42) | 0.214 |
| Beyond plants | 0.157 | 0.104 |

- **Gaps vs matched NULL:** all cells +0.049 (−0.002–0.094, p 0.03); beyond plants and conflicts +0.029 (n.s.).
- **Transfer gaps:** Tamil Nadu → neighbours +0.073 (−0.006–0.164); neighbours → Tamil Nadu −0.023 (fails).
- **Map R²:** 0.51.
- **Observed growth effect over 2019–25:** 0.358 %/yr per pp/yr, consistent with the v23/v25 regression (0.34).

**What it means.**
- Over the full seven-year record, the land-use growth → NO₂-trend link is **clear in Karnataka, Kerala and Andhra but not detectable within Tamil Nadu**.
- The stronger Tamil Nadu results of v28–v33 (2019–23 target) were partly the transient component that reverses in 2024–25 (§7u).
- This agrees with the regressions:
  - Tamil Nadu-only 2019–25 effect 0.10 (−0.09–0.29), §7m;
  - pooled and neighbouring-state effects significant.
- Leading hypothesis: Tamil Nadu's NO₂ change is dominated by large thermal plants whose influence extends beyond the 30 km mask. v36 tests it by giving the network plant-exposure inputs.

## 7x. Kaggle version 36: thermal power-plant exposure as network inputs

**Setup.**
- Same as v35 (7-year target, 8,787 cells), plus three plant-exposure input channels, log1p(Σ capacity · e^(−d/s)) for s = 10, 25, 50 km, from the WRI Global Power Plant Database: 49 thermal plants, 25.9 GW.
- Each plant was meant to count from its commissioning year. In practice the database lists **no capacity added between 2019 and 2023**, so the channels are static: they say where plants are, not how their output changed.
- Designs B_trend3_pm (no plants) and BP_trend3_pm (with plants), each with a matched NULL.

**Results (7-year local trend, out of fold):**

| Model | All | Tamil Nadu | Neighbours | Map R² |
|---|---|---|---|---|
| B_trend3_pm (no plants) | 0.113 | 0.007 | 0.294 | 0.51 |
| **BP_trend3_pm (with plants)** | 0.098 | 0.022 | 0.259 | **0.67** |

- **Gaps:**
  - BP vs its NULL: +0.050 (0.003–0.098).
  - BP vs B, beyond plant zones: −0.029 (−0.052 to −0.008).
  - Transfer TN → neighbours, BP vs B: −0.089.

**Conclusions.**
1. **Static plant locations do not recover a Tamil Nadu growth signal.** The hypothesis cannot be tested properly with this database: plant *output* changes (annual generation, units commissioned or retired after 2019) would be needed, and the database has none after 2019. → Future work: Central Electricity Authority unit-wise generation data.
2. **For the current-state map, plant exposure is a large, legitimate gain: R² 0.51 → 0.67** on spatially held-out cells (7-year mean level). A static emission-inventory input belongs in the nowcast model.
3. **The growth conclusion is now settled across v21–v36.**
   - Land-use growth raises local NO₂, with an effect of about 0.34–0.36 %/yr per pp/yr of built-up growth within 16 km (2019–25), robust to controls and placebos.
   - The change-trained network learns it beyond matched NULLs and transfers Tamil Nadu → neighbours.
   - The signal is concentrated in Karnataka, Kerala and Andhra; within Tamil Nadu it is not detectable over 2019–25.
   - Two-year-ahead forecasting is dominated by mean reversion; land-use change adds a small signal beyond it (partial r 0.07, 0.12 in the neighbours).

## 7y. Kaggle version 37 (CPU): NO₂ forecast with an explicit land-use growth term

**Goal.** Forecast where local NO₂ will change; a nowcast is redundant since Sentinel-5P exists. Inputs are anything known at the forecast origin t: local NO₂ history (current state, deviation from own mean, past trend, level, regional background), land-cover levels and rates, and thermal-plant exposure. No weather or reanalysis.

**Model.** forecast = g(W) + β·U.
- **U:** local built-up growth within 16 km over the horizon, extrapolated from the cell's past rate.
- **β:** estimated by double ML (Robinson partialling, LightGBM nuisances cross-fitted on 44 km blocks), so the land-use effect is net of NO₂ history, plants and space-for-time levels. It is neither penalised away nor imposed.

**Target and tests.** Target: local log-NO₂ change, mean(t+1..t+h) − mean(t−1, t). Strictly forward tests (training targets end no later than the test origin); "time" = all cells, "time+space" = also held-out 44 km blocks.

**Forecast skill** (MSE skill vs "no change", all cells):

| Horizon / origin → target | Past-trend persistence | NO₂ history only | W (history + plants + levels) | **Hybrid g(W) + β·U** |
|---|---|---|---|---|
| 1 y, 2022 → 2023 (time) | −0.58 | 0.04 | 0.094 | 0.092 |
| 1 y, 2023 → 2024 (time+space) | −0.53 | 0.08 | 0.102 | 0.105 |
| 1 y, 2024 → 2025 (time+space) | −0.31 | 0.13 | 0.150 | 0.152 |
| 2 y, 2023 → 2024–25 (time+space) | −1.13 | 0.10 | 0.120 | **0.127** |

- Continuing past trends is badly wrong (mean reversion, as v34 found).
- Learned NO₂ dynamics give a modest forecast skill of 0.10–0.16 from origins 2023–24 (≈0 from 2022 on held-out blocks; see the correction in §7aa), which plants and land-cover levels improve.

**Land-use effect β** (% local NO₂ per pp of built-up growth within 16 km, net of everything else):

| Model / training data | β (95 % CI) | Matched NULL β |
|---|---|---|
| **Final model, origins 2021–2023, 2-year horizon** | **0.24 (0.02–0.43)** | — |
| 1-year horizon, origins 2021–23 | 0.33 (0.06–0.61) | 0.06 |
| — Karnataka + Kerala + Andhra | 0.46 (−0.02–0.89) | — |
| — Tamil Nadu | 0.20 (−0.14–0.55) | — |

**Contribution to forecast accuracy** (hybrid minus W model, paired block bootstrap):
- 2-year horizon, time+space: MSE gain significant (p 0.016); in the neighbouring states also vs the NULL (p 0.002).
- 1-year horizons: mixed. Positive vs the NULL in the neighbours for 2025 (p 0.002), negative in the all-cells time-only test for 2025.
- The land-use part of the 2026–27 forecast is small: p95 ≈ 0.3–0.6 %, against 3–4 % for the whole forecast.

**Reading it.**
1. **Land use is not zero.** After removing NO₂ history, plants and space-for-time levels, built-up growth still raises local NO₂ (β 0.24–0.33 % per pp; neighbouring states 0.46–0.60), in line with the 0.34 regression estimate (v25).
2. Over 1–2 years its share of the forecast is small, because built-up area changes slowly while NO₂ fluctuates. It contributes measurably at the 2-year horizon and in the neighbouring states.
3. It accumulates. At ~1 pp/yr built growth (Hosur, Coimbatore, Madurai) the land-use term adds ≈0.15–0.25 %/yr; see §7ab for what this gives by 2030 and how uncertain it is.

**2026–27 forecast map:** `figures_forecast_2026_27_v37.png`.
- Mettur +5.7 % and Thoothukudi +2.5 % come from NO₂ dynamics around the plants.
- The land-use part is largest at Coimbatore (+0.26 %), Hosur (+0.24 %) and Neyveli (+0.23 %).

## 7z. Kaggle version 38 (CPU): conflict growth removed, forecasts scored at 5, 15 and 25 km

**Setup.** As v37, but built-up growth in io-lulc/WorldCover conflict cells (e.g. the false Western Ghats growth) contributes nothing to the land-use term. Skill is also scored after averaging target and forecasts over 3×3 and 5×5 cells (~15 and ~25 km). All tests below are time+space: forward in time, and on held-out 44 km blocks.

**Land-use effect β** (final model, origins 2021–23, 2-year horizon): **0.255 % NO₂ per pp built-up growth (95 % 0.03–0.50)**.
- 1-year horizon, origins 2021–23: 0.36 (0.07–0.68).
- Neighbouring states: 0.55 (0.08–1.07). Tamil Nadu: 0.24 (−0.15–0.61).
- Matched NULL β ≈ 0.04–0.08.

**Does the land-use term improve the forecast?** Hybrid vs the same model without land-use growth; MSE reduction in % of that model's MSE, p = share of bootstrap draws ≤ 0.

| Forecast | 5 km cells | ~15 km | ~25 km |
|---|---|---|---|
| **2-year, 2023 → 2024–25, all** | **+0.86 % (p 0.006)** | **+1.82 % (p < 0.001)** | **+2.39 % (p < 0.001)** |
| — vs matched NULL | +0.82 % (p 0.026) | +1.27 % (p 0.008) | +1.56 % (p 0.018) |
| — Tamil Nadu | +0.69 % (p 0.04) | +1.58 % (p 0.004) | +2.19 % (p < 0.001) |
| — neighbouring states | +0.89 % (p 0.06) | +1.98 % (p 0.01) | +2.48 % (p 0.01) |
| 1-year, 2022 → 2023 | +0.21 % (n.s.) | +0.35 % (n.s.) | +0.47 % (n.s.) |
| 1-year, 2023 → 2024 | −0.38 % (n.s.) | −0.68 % | −0.69 % |
| 1-year, 2024 → 2025 | −0.08 % (n.s.) | −0.10 % | −0.04 % |

**Reading it.**
- Land use does not help a 1-year forecast: year-to-year NO₂ swings swamp a slow signal.
- **At the 2-year horizon it helps significantly, also beyond a matched NULL, in Tamil Nadu as well. The gain grows with spatial scale (0.9 % → 1.8 % → 2.4 %)**, as expected for a slow, spatially coherent effect whose noise averages out.
- Caveat: this rests on one 2-year test origin. v39 adds earlier land cover (2017–18) to test more origins and a 3-year horizon.

**2026–27 forecast** (`figures_forecast_2026_27_v38.png`): land-use part largest at Coimbatore (+0.29 %), Hosur (+0.26 %), Neyveli (+0.25 %); Ghats artefact removed.

## 7aa. Kaggle version 39 (CPU): more forward tests — the 2-year land-use gain does not replicate robustly

**Setup.** v38 plus io-lulc 2017–2018, so land-cover rates use up to 7 years and origins start in 2020.
- 2-year tests now from origins 2022 (→ 2023–24) and 2023 (→ 2024–25).
- A 3-year forward test is impossible because NO₂ starts in 2019.

**Hybrid minus the same model without land-use growth** (time+space, MSE reduction %, p in brackets):

| Forecast | 5 km | ~15 km | ~25 km | vs matched NULL (5 km) |
|---|---|---|---|---|
| 2-year, 2023 → 2024–25 | +0.33 (0.23) | +0.09 (0.40) | −0.19 (0.59) | **+1.03 (0.006)** |
| 2-year, 2022 → 2023–24 | −0.03 (0.52) | −0.12 | −0.63 | −0.91 (0.98) |
| 1-year, 2024 → 2025 | +0.12 (0.31); Tamil Nadu +0.42 (0.06) | +0.24 | +0.40 | +0.17 (0.29) |
| 1-year, 2023 → 2024 | −0.62 (0.99) | −1.23 | −1.75 | −0.51 |
| 1-year, 2022 → 2023 | −0.47 (0.89) | −1.12 | −1.81 | +0.29 |

**Land-use effect β** (double ML):
- Every estimate is positive: 0.12–0.41 % per pp.
- Final model (origins 2020–23, 2-year horizon): **0.36 (95 % −0.08–0.66)**.
- 1-year horizon, origins 2020–23: 0.39 (−0.06–0.70).
- Matched NULL β: 0.005–0.05.

**Reading it (honest).**
1. v38's significant 2-year gain (+0.9 / +1.8 / +2.4 %) **does not hold up**. With the longer land-cover history and one more training origin it shrinks to +0.3 % (n.s.), and the second 2-year origin shows none.
   - Its sign and size depend on which land-cover years define the growth rate and which origins are trained on: a fragile result, not to be claimed.
2. **The sign of the land-use effect is more consistent than its forecast value, but it is likely rather than settled:**
   - All 16 pooled estimates in v37–v39 are positive (0.12–0.39 % per pp; NULLs −0.04 to 0.08), but they share most of their data, only 4 have a CI above zero, and none of v39's do.
   - By region: neighbouring states 0.24–0.71, Tamil Nadu −0.01 to 0.41 (two slightly negative, none significant).
   - *Correction, 21 Dec 2026: an earlier text said "positive in every one of 17 estimates". That was wrong.*
   - It agrees with the independent trend regression (0.34, v25) and v35's growth network.
   - Individual CIs are wide once NO₂ history is controlled (often including 0).
3. **Forecast skill comes from NO₂ dynamics** (mean reversion, current state, background) plus static plant and land-cover levels: 11–18 % MSE reduction from origins 2023 and 2024.
   - From origin 2022 on held-out blocks it is only +2 % at 1 year and **−12 % (worse than no change)** at 2 years. *Correction, 21 Dec 2026: this was left out before.*
   - Over 1–2 years, land-use growth adds nothing reliably detectable, because built-up area changes by ~1 pp/yr while local NO₂ varies by several % per year.
4. **Appropriate claim for the paper:**
   - "Land-use growth has a positive, consistent effect on local NO₂ (≈0.3 % per pp of built-up growth within 16 km), visible over multi-year trends and robust to placebo and transfer tests.
   - It is too slow to improve 1–2-year forecasts beyond NO₂'s own dynamics.
   - No 2030 figure is claimed (§7ab)."

## 7ab. What the 2030 number is, and how far to trust it (21 Dec 2026)

It is the extra NO₂ in 2030 relative to 2023 **if built-up area keeps growing along each cell's past trend and nothing else changes**. Two methods give different sizes:

| Town | Network (v31 / v33 / v35) | Measured effect β × growth (v39; 95 % range) |
|---|---|---|
| Hosur | +2.6 / +3.5 / +3.7 % | +1.5 % (−0.3 to +2.8) |
| Coimbatore | +3.0 / +3.6 / +3.5 % | +1.3 % (−0.3 to +2.4) |
| Madurai | +3.8 / +3.7 / +2.8 % | +1.1 % (−0.2 to +2.0) |
| Neyveli | — / −0.5 / +1.3 % | +1.7 % (−0.4 to +3.2) |
| Tamil Nadu mean | +1.2 / +1.3 / +1.2 % | not defined (β measures local excess only) |

- **It is not a validated forecast.** The projection method failed its only real check: r −0.11 against observed 2024–25 changes (§7u).
- The β range includes zero, and the spread between network members understates the true uncertainty.
- It leaves out vehicle standards, power-plant changes, traffic and weather, any of which could outweigh 1–4 % over seven years.
- **Do not cite these numbers** as a result, finding or forecast. They are model output on an assumed input (built-up trends continued in a straight line to 2030) and are kept here only as a record. The project's forecast goal is the 5–120 day forecast (v40).

## 7ac. Kaggle version 40 (CPU): NO₂ forecasts at 5–120 days with land use as the base layer

**Model** (`landuse_v40.py`, tests in `test_landuse_v40.py`). No weather or ERA5.
1. **Base:** each cell's seasonal climatology, shrunk towards the one land use predicts for it (Sentinel-2, io-lulc, power plants; out of fold on 44 km blocks).
2. **State layer:** recent NO₂ anomalies (cell; 15, 25 and 100 km; state-wide), 30/90/365-day means, CO, SO₂, season, land cover and built-up growth. A linear model and a LightGBM, weighted by their skill on left-out years.

Strictly forward: each origin year uses only earlier years. 8,787 cells; log NO₂. The baseline to beat is seasonal climatology + damped last anomaly.

**Final test, origins in 2025–26, 5 km cells:**

| Target | Days | Climatology R² | Baseline R² | **v40 R²** | Error cut vs baseline (95 % CI) | Median error |
|---|---|---|---|---|---|---|
| Mean of next d days | 5 | 0.378 | 0.399 | **0.440** | **6.8 % (3.8–10.5)** | 19.5 % |
| | 15 | 0.510 | 0.522 | **0.562** | **8.5 % (4.1–14.1)** | 15.3 % |
| | 30 | 0.646 | 0.656 | **0.698** | **12.1 % (5.5–19.0)** | 12.8 % |
| | 60 | 0.738 | 0.745 | 0.776 | 12.1 % (−0.6–23.5) | 11.5 % |
| | 120 | 0.791 | 0.796 | 0.815 | 9.3 % (−4.7–20.6) | 10.1 % |
| Single 5-day map d days ahead | 15 | 0.379 | 0.384 | **0.411** | **4.3 % (1.4–7.5)** | 20.4 % |
| | 30 | 0.376 | 0.381 | **0.398** | **2.7 % (0.4–5.3)** | 21.0 % |
| | 60 | 0.364 | 0.365 | 0.382 | 2.6 % (0.0–5.7) | 21.7 % |
| | 120 | 0.344 | 0.345 | 0.358 | 2.0 % (−0.8–5.2) | 22.5 % |

- **Development years 2023–24 agree up to 30 days** (means +4.7 % and +7.4 % at 15 and 30 days; 5-day map +4.1 %; all CIs above 0). At 60–120 days the gain is not significant in either period.
- Tamil Nadu alone, 2025–26: R² 0.405 / 0.545 / 0.680 / 0.753 / 0.792 (5-day map, then 15–120-day means); error cut +7.1 / +9.8 / +14.4 % at 5 / 15 / 30 days, CIs above 0.
- **Read the high R² with care.** Most of it is knowing which places and seasons are high: climatology alone gives 0.79 at 120 days. The model's own contribution is the error cut.
- 2025–26 had been used by v17 and the baseline study, so it is not a pristine test set.

**What land use adds** (error cut):

| Comparison | Result |
|---|---|
| Full model vs same model without land use, 2025–26 | −0.0 to +0.8 %; no CI above 0 |
| — same, 2023–24 | −10.2 to +1.5 %; mostly slightly **worse** |
| Neighbouring states, 30–120-day means, 2025–26 | +1.1 to +2.6 % (CIs above 0), not repeated in 2023–24 |
| Built-up growth input | no reliable effect |
| **Base layer, cells with no NO₂ history** | **28 % less error** than no land use (location only: 8 %; shuffled: −1 %). **Includes power-plant exposure**, so not land use alone |
| Base layer, one year of history | 2.6 % less error (location only: 1.5 %) |

- Land use **plus power-plant exposure** predicts 79 % of the variance of the cells' mean seasonal level on held-out blocks. Six years of a cell's own NO₂ already contain that information, so **with full history land use adds nothing reliable to the forecast**.
- Its measurable value is where NO₂ history is missing. That test covers the base layer only, not the full 5–120 day forecast. Sentinel-5P covers every cell here, so it shows what the model has learned rather than an operational need.

**Latest forecast** (origin 11 Oct 2026): `results/results_v40/landuse_v40/latest_forecast.png`. Its outcome is not yet observed.

## 7ad. Kaggle version 41 (CPU): changing surface reflectance, forecast ranges and a ceiling test

**Question.** Do 5-day Sentinel-2 indexes (NDVI, NDRE, NDMI, NDBI, MNDWI, BSI, NBR, NBR2, albedo; departures from each cell's own season) improve the v40 forecast?

**Leak audit first** (`s2_dynamic.py`). 12–65 % of valid pixels, by month, exactly repeat another date. The direction of filling is unknown, so all repeated pixels were dropped (73 % of cell-windows remain). `S2_lag` uses only images at least 30 days old; `S2_shuf` uses last year's as a control.

**Answer: no.** Error cut against v40 (`FULL`), all cells, 5 km, 95 % CI:

| Mean of next | 2023–24, S2_now | 2025–26, S2_now | 2025–26, last year's S2 (control) |
|---|---|---|---|
| 5 days | −0.4 (−2.5 to 1.1) | −1.1 (−2.8 to 0.6) | 0.0 |
| 15 days | −2.3 (−6.9 to 1.7) | −3.9 (−7.7 to 0.1) | −0.3 |
| 30 days | −3.8 (−8.3 to 0.7) | **−8.0 (−14.3 to −1.1)** | +1.6 |
| 60 days | +2.9 (−2.4 to 8.8) | −7.1 (−14.7 to 1.2) | +1.7 |
| 120 days | +11.0 (−2.3 to 21.5) | −6.0 (−30.9 to 18.7) | +1.2 |

- No gain in 2023–24 is significant, so by the rule set beforehand **v40 stays the model**. In 2025–26 the added indexes made most forecasts slightly worse, and real recent images did no better than last year's.
- This concerns *changes* in the surface. The static land map is a separate result (§7b) and is unaffected.

**Forecast ranges are trustworthy.** 2025–26 coverage of the v40 model: the 80 % range holds 80–84 % of outcomes and the 95 % range 96–97 %. Weak spot: 120-day means in 2023–24 (69 % and 90 %).

**Where the remaining error is** (2025–26 R² if part of the future were known perfectly; not achievable forecasts):

| | v40 | + area-wide swing known | + 100 km pattern known | + 25 km pattern known |
|---|---|---|---|---|
| 5-day map | 0.440 | 0.509 | 0.583 | 0.699 |
| 30-day mean | 0.698 | 0.756 | 0.795 | 0.848 |
| 120-day mean | 0.815 | 0.894 | 0.914 | 0.940 |

Even with the future 25 km pattern known exactly, a 5-day map would reach only about 0.70; the rest is finer detail and retrieval noise.

## 8. Comparison with published work

**Why the numbers are not directly comparable.** Most published Sentinel-2 air-quality work:
- predicts **ground-station** NO₂, not the Sentinel-5P column;
- usually feeds Sentinel-5P in as an input;
- reports **random** train/test splits.

v12 predicts the column from Sentinel-2 alone, with Sentinel-5P only as the label, under spatial block CV. That is a stricter test. Ploton et al. (2020) showed that random CV on spatially autocorrelated data can report good skill where spatial validation shows almost none. Wadoux et al. (2022) argue the opposite case, that spatial CV can be too pessimistic; both views should be cited.

| Study | Target | Inputs | Split | Reported skill |
|---|---|---|---|---|
| Scheibenreif et al. 2022 (arXiv 2108.13902) | EEA station NO₂ | S2 (± S5P), pretrained CNN | random 60/20/20 | S2 only R² 0.45 ± 0.03 (0.25 without pretraining); S2 + S5P R² 0.54 ± 0.04 |
| Rowley & Karakuş 2023, AQNet (RSE; arXiv 2211.00780) | station NO₂, O₃, PM | S2 + S5P + altitude, population, station type | random 2:1:1 | NO₂ R² 0.55–0.66; metadata-only baseline 0.65; ~20 % overestimate out of distribution (Great Britain and Ireland) |
| González Avilés et al. 2025 (arXiv 2504.17039) | station NO₂ | S2 + S5P | Europe test / US transfer | R² 0.46–0.49 in Europe; −1.42 to 0.28 when transferred to the US West Coast |
| Larkin et al. 2017 (ES&T) | global annual NO₂, land-use regression | satellite NO₂, roads, land use | CV | R² 0.54 global, 0.42–0.67 by region |
| Larkin et al. 2023 (Front. Environ. Sci.) | global NO₂ LUR | as above | CV | R² 0.47 / 0.59 / 0.63 (daily / monthly / annual) |
| Tehran Landsat NO₂ (ISPRS Annals 2026) | NO₂ | Landsat reflectance | random CV | R² 0.21–0.26, weaker under spatial CV |
| **AirQ-CV v8 (this project)** | **S5P NO₂ column, TN** | **S2 only** | **spatial blocks 20/40/80 km** | **R² 0.58 / 0.62 / 0.51 (LightGBM)** |

**What this supports saying:**
- Under a stricter split, v8 Sentinel-2-only skill is in the same range as published *random-split* Sentinel-2 results (0.45–0.66). It does not beat them in absolute terms.
- The published lesson repeats in our own numbers: location and metadata baselines are strong (AQNet's metadata-only 0.65; our geography kNN at 0.80 at 20–40 km). The honest claim is about what Sentinel-2 *adds* beyond location, and at 80 km, where interpolating location breaks down (v8: geo 0.50, S2 + geo 0.66).
- Transfer to unseen regions is the weak point across the literature (−1.42 to 0.28 in the US test; AQNet's out-of-distribution bias). Leave-one-city-out in v12 is our version of that test and should be reported even if it is poor.
- No published Tamil Nadu study predicts Sentinel-5P columns from Sentinel-2. Existing TN work describes TROPOMI hotspots at thermal plants (an IEEE paper, read by title only; Greenpeace NO₂ hotspot reports, which are not peer-reviewed). The v12 hotspot check ties into that.

**What not to claim:**
- Not "better than the state of the art": different targets and splits.
- Not a forecast: v12 is a spatial mean map.
- Not that land use causes the column: meteorology, transport and terrain shape it. The terrain control and the attribution test only bound how much of the spatial pattern land use explains.

**Sources:**
- arxiv.org/abs/2108.13902
- arxiv.org/abs/2211.00780
- arxiv.org/html/2504.17039v1
- pmc.ncbi.nlm.nih.gov/articles/PMC5565206 (Larkin 2017)
- doi.org/10.3389/fenvs.2023.1125979 (Larkin 2023)
- ntrs.nasa.gov/citations/20210016998 (Ploton 2020, Nat. Commun. 11:4540)
- ISPRS Annals X-4-W8-2025-751-2026 (Tehran)
- Wadoux et al. 2022 (Ecological Modelling), for the counterpoint

---

## 9. Next steps

1. **Revoke the leaked Kaggle keys, then push v12** (`kaggle kernels push -p ~/Downloads/FYP_Roger2`). Consider setting `is_private: true` in `kernel-metadata.json` first. Read `summary_blocks.csv` and `attribution.csv` against the §7 criteria.
2. **Fix the data:**
   - Upload Naresh's signed SO₂ as a Kaggle dataset.
   - Re-download the 23 missing Sentinel-2 windows from 2024.
   - Export signed SO₂ for 2025–26.
3. **Add:**
   - more years of Sentinel-2 composites (the monsoon composite is done in v12)
   - a frozen pretrained Sentinel-2 encoder (SSL4EO-S12 or Prithvi) on 10 m patches, combined with LightGBM
4. **Prove it uses land use:**
   - done in v12: permutation importance by feature group and scale, label-shuffle null, error by land-cover class, hotspot check, terrain control
   - still to do: Grad-CAM once a CNN or pretrained encoder is added
5. **Forecast layer last:** the Sentinel-2 map × one state-wide seasonal curve, plus a small correction from recent gas. No per-pixel climatology. Then rerun attribution: scrambling Sentinel-2 must clearly hurt.
6. **Thesis framing:**
   - Main result: the spatial land-use signature from Sentinel-2 (v8 → v12).
   - Documented null result: land change (ADR-001).
   - Supporting result: short-range forecast skill only.
   - Lesson: DC-Net shows why per-pixel climatology hides land use.
7. **Review 3 deck:** rebuild it around §8.6. Drop the "Astra" name, the French side study and the forecasting-first framing.
8. **Housekeeping:**
   - Revoke the leaked keys.
   - Make the dashboard compute its scores and refuse to show simulated maps.
   - Commit `PROJECT_RULES.md` to all branches, with no co-author line.

# RULE.md: how AirQ learns gas from Sentinel-2

**Goal.** Give the model Sentinel-2 (S2) bands from a place it has never seen, including another country. It should forecast NO₂, SO₂ and CO there 5–120 days ahead, and flag pollution that is too high for the land around it (something like Neyveli or Tuticorin). It learns from all S2 bands, their combinations and how the gases relate to them. Sentinel-5P (S5P) is the teacher during training only, not an input afterwards.

**"Land use" here means the full S2 spectrum**: all 13 bands, not RGB, land classes or a few chosen indexes.

Each rule is marked **[physics]** (published), **[measured]** (our own results) or **[design]** (our choice, still to be tested).

---

## 1. What S2 can and cannot see

| Gas | Direct signal in S2? | Rule |
|---|---|---|
| NO₂ | **Yes, weak.** It absorbs blue light: strongest in B1 (443 nm), weaker in B2 (490 nm), close to nothing in red | Use B1 and B2 for direct detection, strong plumes only |
| SO₂ | No useful signal. It absorbs in the ultraviolet, below S2's range (S2 has **no** UV band) | Never claim S2 sees it. Added from another satellite: MODIS emissivity at 8.6 µm, a band where SO₂ absorbs. Proven for volcanoes, not for power plants |
| CO | No useful direct signal. Its lines are too weak and narrow for S2's wide bands | Use the **indirect** link through haze and smoke (section 7b), and call it indirect |

- **R1 [physics].** NO₂ makes B1 and B2 **darker**. It is a dip, not a peak.
- **R2 [physics].** A strong power-plant plume (0.002 mol/m²) removes up to about 9 % of B1 light. Published detection limit: about 500 kg NOx per hour, over bright, even ground.
- **R3 [estimate].** Ordinary regional NO₂ here (20–40 µmol/m²) changes B1 by only about 0.1–0.2 %. Soil, crops and haze change it far more. So the direct signal cannot map everyday city pollution; land use has to do that.

## 2. How to extract the direct signal

- **R4 [physics].** Use **Level-1C** (top of atmosphere). Level-2A is atmospherically corrected, which can distort the gas signal. Our current dataset is corrected, 5-day composites without B1, so it cannot be used for this.
- **R5 [physics].** Use single dates, never composites. Plumes move with the wind.
- **R6 [physics].** Never read a gas from one image alone. Compare it with plume-free images of the same place:

  `dip = −log( B1_today / B1_reference )`, then `NO₂ column ≈ dip / (absorption × light path)`

  Reference: same season, most similar red band, wind at least 60° different.
- **R7 [design].** Remove whatever green, red and SWIR also show. NO₂ barely affects those bands; soil, crops and haze do.
- **R8 [physics].** Reject cloud, smoke, steam and water. Aerosol can hide or imitate the dip.
- **R9 [design].** Wind may be used to *verify* a plume. It is not an input to the AirQ forecast.

## 3. What the model learns

**NO₂ = background + everyday emissions + point sources + short-term swings**

| Part | Input | Learns |
|---|---|---|
| **A. Surface** | L2A bands, indexes, surroundings up to ~100 km, season | "Land like this usually has this much NO₂" |
| **B. Direct gas** | L1C B1/B2 dip against reference images | "There is gas in this image" |
| **C. Mismatch** | B, or S5P where available, minus A | "Far more than this land explains": point-source flag |
| **D. Forecast** | A + C + season + recent S5P NO₂ when available | NO₂ over the next 5–120 days, with a range |

- **R10 [measured].** Part A works: S2 alone explains R² 0.81 / 0.77 / 0.73 of the mean NO₂ map in hidden areas of 22 / 44 / 88 km. Location alone gives 0.81 / 0.76 / 0.68.
- **R11 [design].** Part C is how the model "knows" a Neyveli without being told. The land predicts X, the gas shows much more than X, and the excess is compact. It outputs a **probability of a large point source**, trained on a global power-plant list.
- **R12.** It may say "large point source". It may not say "coal plant": steelworks, refineries and cement works can look the same in NO₂.
- **R13 [design].** Keep A and B as separate branches, and report each one alone. Otherwise the model can recognise a *city* and we would wrongly say it "sees gas".
- **R14 [design].** Never give the model latitude, longitude, country or place name. They let it memorise the map.

## 4. What S2 alone can forecast

- **R15.** S2 alone can give the **normal level for that place and season**, plus a direct reading of strong plumes on clear days.
- **R16 [measured].** S2 alone should not be claimed to forecast next week's rise or fall. In v40 the gain over the seasonal average came from **recent NO₂**, reliable to about 30 days and unproven at 60–120.
- **R17.** So report two modes, never mixed: **S2-only** (any place) and **S2 + recent S5P** (better forecast). S5P is free and global, so the second mode also works abroad.
- **R18.** Every forecast carries an 80 % and a 95 % range, checked on unseen dates.

## 5. Making it work in another country

- **R19.** A model trained only on Tamil Nadu and its neighbours has **no right to claim** it works abroad. It has never seen deserts, snow, or other building and fuel types.
- **R20 [design].** Train on many regions that differ in climate, wealth and fuel, including places with and without large plants.
- **R21 [design].** Test by **leaving out whole countries**, then report every country, the bad ones too.
- **R22 [design].** When a new place looks unlike the training data, widen the range or say "not sure".

## 6. Proof required before any claim

| Claim | Must pass |
|---|---|
| "S2 sees the gas" | Dip is downwind, not upwind; stronger in B1 than B2; absent at sites without a plant; disappears with shuffled wind; code first finds a published plume |
| "Land use matters" | Beats location alone in hidden areas; shuffled land use removes the gain |
| "It forecasts" | Beats seasonal average + recent NO₂ on later dates |
| "It generalises" | Beats simple baselines in left-out countries |
| "It spots plants" | Finds plants missing from training, with false alarms reported |

- **R23.** No future images: check for gap-filled pixels. In our 5-day dataset 12–65 % of pixels, depending on the month, exactly repeat another date.
- **R24.** Choose the model on 2023–24 only. Report 2025–26 as it comes out.
- **R25.** Failed tests are reported.

## 7. Evidence so far: direct gas test at Neyveli

`s2_no2_plume.py`: raw L1C images, wind-aligned average over many days. "Dip" = light lost downwind of the plant compared with crosswind (95 % CI).

| Site | Scenes | B1 dip | B2 dip | B1 − B2 |
|---|---|---|---|---|
| **Riyadh PP9** (published plume) | 178 | **+1.13 %** (0.99 to 1.27) | +0.53 % (0.47 to 0.60) | **+0.60 %** (0.52 to 0.68) |
| Riyadh, no plant | 91 | +0.05 % (−0.02 to 0.14) | +0.01 % | +0.04 % (−0.01 to 0.09) |
| **Neyveli** | 57 | **−0.91 %** (−1.28 to −0.54) | −0.97 % (−1.26 to −0.68) | +0.06 % (−0.14 to 0.24) |
| Tamil Nadu, no plant B | 16 | +0.12 % (−0.32 to 0.56) | +0.17 % | −0.05 % (−0.34 to 0.22) |

- **The method works.** At Riyadh the dip is downwind, about twice as strong in B1 as in B2 (as NO₂ should be), absent without a plant and gone with shuffled wind.
- **No NO₂ dip was found at Neyveli.** The air downwind gets *brighter*, equally in B1 and B2. The dip also does not follow S5P NO₂ (Spearman −0.02, 54 scenes).
- **Likely reason, not proven:** haze or ash from the plant scatters light and hides the NO₂. The brightening appears in all four wind directions, so a fixed ground pattern is unlikely. This does not mean Neyveli emits little NO₂.
- **Weak spots:** only one Tamil Nadu control had enough scenes (16; two others had 2 each). The Cuddalore plant gave none, because too many pixels were masked. B1 − B2 was calculated after seeing the result.

**Rules that follow**
- **R26 [reopened].** The simple one-band dip fails under haze, so do not use it alone in India. The direct branch **stays in the project**: a method that fits NO₂ and haze together is being tested at 14 Indian, 3 South African and 2 Saudi plants, each with a matched no-plant site (`s2_no2_plume2.py`).
- **R26a [design].** Fit NO₂ and haze together. NO₂ removes a fraction of the light, mostly in B1; haze adds light smoothly across B1–B4. On made-up images this recovers NO₂ even when the plume looks brighter overall.
- **R26b [design].** Add a known plume to the real images and check how much of it comes back. This gives each site its own detection limit.
- **R27 [measured].** Require B1 dip > B2 dip before calling anything NO₂. Equal change in both bands means haze, not gas.
- **R28 [design].** Test the *brightening* as a plume clue at other coal plants before using it. It would indicate a smoky plant, not a gas amount.
- **R29 [design].** Keep the direct-gas branch for bright, dry regions such as Riyadh, when training goes beyond India.

## 7b. Evidence so far: do the bands carry the gas of that day?

`s2_bands13_learn.py`: all 13 bands and all their pair ratios against same-day S5P gas, Tamil Nadu region. 1.57 million cell-days on 1,021 days, tested on hidden 88 km blocks in hidden years. "Wrong day" gives the model the same cell on another date, so it knows the land but not that day's air. The pass rule was fixed before the run.

**Predicting how far a gas is from normal for that cell (R²)**

| Gas | That day's bands | Wrong day | Gain from the right day (95 % CI) | Loss without blue bands | That day beats wrong day? |
|---|---|---|---|---|---|
| CO | **0.130** | −0.094 | +0.224 (0.160 to 0.280) | 0.161 | **Yes** |
| NO₂ | −0.026 | −0.071 | +0.045 (0.019 to 0.076) | 0.029 | Yes, but R² is below 0, so not usable alone |
| SO₂ | −0.019 | −0.012 | −0.007 (−0.013 to 0.000) | 0.005 | **No** |

- **CO is readable from S2, indirectly.** On high-CO days the raw blue band (B1) gets **brighter** (+3.0 % per typical CO swing) and the water-vapour band (B9) changes too. That fits haze and smoke arriving with CO, plus dry air. It is not light absorbed by CO.
- **NO₂ is not seen directly.** Real NO₂ would make B1 darker. After removing what the red and infrared bands show, B1 gets slightly brighter (+0.30 %, 0.13 to 0.45). The expected darkening for ordinary NO₂ swings is only 0.04 %, too small to separate from haze.
- **SO₂ fails.** The 8.6 µm band adds +0.0075 R² to the SO₂ level (0.0046 to 0.0105), but R² stays below 0. For daily changes its gain is not proven.
- **All 13 bands beat the old 6** for the gas level of unseen areas: +0.22 R² for NO₂, +0.035 for CO and +0.010 for SO₂. Single-day NO₂ and SO₂ stay near R² 0 either way.

**Rules that follow**
- **R30 [measured].** Use all 13 bands, never the old 6.
- **R31 [measured].** Every claim that S2 "reads" a gas must beat the wrong-day test.
- **R32 [measured].** Describe the daily link as haze and smoke travelling with the gas, not as gas absorbing light, except in strong plumes like Riyadh.
- **R33 [design].** For SO₂ the realistic target is the *source* (a plant that emits it), not the daily amount.

## 8. Build order

1. ~~Direct-gas test at Neyveli.~~ First method works at Riyadh, not at Neyveli. Second method, with haze separated, is running.
2. ~~All 13 bands against three gases in Tamil Nadu.~~ Done, section 7b.
3. ~~Collect other regions.~~ Done: 499 places in about 138 countries, up to 10 dates each.
4. One deep model (`spectral_net.py`) for three gases, 0–120 days and plant finding, tested on left-out countries. Running.
5. Final model, frozen, with one report of everything that passed and failed.

**Source for the direct method:** Varon et al. 2024, *Quantifying NOx point sources with Landsat and Sentinel-2 satellite observations of NO₂ plumes*, PNAS, [doi:10.1073/pnas.2317077121](https://doi.org/10.1073/pnas.2317077121). Main text read; its supplement was not.

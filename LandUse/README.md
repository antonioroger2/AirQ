# Land use → NO₂ (Sentinel-2 / io-lulc → Sentinel-5P), Tamil Nadu and neighbouring states

Main line of the project: how land-use growth relates to local tropospheric NO₂, and how it enters forecasts and 2030 scenarios.

- `REPORT.md`: full write-up of every version (§7 onward per Kaggle version, §8 literature comparison).
- `scripts/landuse_vNN.py`: one script per version; later versions import earlier ones, so keep them together.
- `notebooks/`: the Kaggle notebooks that ran them (GPU kernel); `notebooks/cpu/`: the CPU kernel (v34, v37–v39).
- `results/results_vNN/`: small outputs (CSV / JSON / PNG) downloaded from each run; large arrays, weights and caches are not tracked.
- `figures/`: final maps (v31/v33 2030 scenario maps, v37/v38 2026–27 forecast maps).

Data are not in the repository (see `docs/dataset.md`); runs are on Kaggle. No weather or reanalysis (ERA5) inputs are used anywhere.

## Current conclusions (v39, corrected 21 Dec 2026)
- **Land-use effect:** built-up growth probably raises local NO₂, by ≈0.3 % per percentage point within 16 km. All 16 pooled double-ML estimates are positive (0.12–0.39), but they overlap heavily, only 4 have a CI above zero, and it is not significant within Tamil Nadu.
- **1–2-year forecasts:** error is 11–18 % lower than "no change" from origins 2023–24, but from 2022 only +2 % at 1 year and −12 % (worse) at 2 years on held-out areas. Land-use growth does not reliably improve them.
- **2030 maps are what-if scenarios, not forecasts:** roughly +1 to +4 % in the fastest-growing towns depending on the method; the method failed its one real check (v34).
- **Next:** v40, NO₂ forecasts at 5–120 days with land use as the base layer.

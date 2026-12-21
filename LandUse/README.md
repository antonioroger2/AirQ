# Land use → NO₂ (Sentinel-2 / io-lulc → Sentinel-5P), Tamil Nadu and neighbouring states

Main line of the project: how land-use growth relates to local tropospheric NO₂, and how it enters forecasts and 2030 scenarios.

- `REPORT.md`: full write-up of every version (§7 onward per Kaggle version, §8 literature comparison).
- `scripts/landuse_vNN.py`: one script per version; later versions import earlier ones, so keep them together.
- `notebooks/`: the Kaggle notebooks that ran them (GPU kernel); `notebooks/cpu/`: the CPU kernel (v34, v37–v39).
- `results/results_vNN/`: small outputs (CSV / JSON / PNG) downloaded from each run; large arrays, weights and caches are not tracked.
- `figures/`: final maps (v31/v33 2030 scenario maps, v37/v38 2026–27 forecast maps).

Data are not in the repository (see `docs/dataset.md`); runs are on Kaggle. No weather or reanalysis (ERA5) inputs are used anywhere.

## Current conclusions (v39)
- Built-up growth has a positive, consistent effect on local NO₂: ≈0.3 % per percentage point of built-up growth within 16 km. It is positive in all 17 double-ML estimates, matched NULLs ≈ 0, and agrees with the trend regression (0.34).
- 1–2-year NO₂ forecasts get their skill (10–16 % MSE reduction vs no change) from NO₂'s own dynamics, plus static plant and land-cover levels. Land-use growth does not reliably improve them; v38's 2-year gain did not replicate in v39.
- Land-use growth matters for multi-year scenarios: ≈ +1–2 % local NO₂ by 2030 in the fastest-growing towns. The 2030 maps are scenarios, not validated forecasts (v34).

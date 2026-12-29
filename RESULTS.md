# Final results

R² of 1 is perfect, 0 is no better than always answering the average. Scores are for whole cells of 5.5 km on places that were never in training, at least 150 km from any training place.

## Model 1, and whole unseen countries

Model 1 reads Sentinel-2 (all bands, 30 m detail, the place's own past images), the date and the sun's position. **No S5P and no MODIS as input.** Trained on 2,016 places, tested on 499 places. "Mix" = half networks, half LightGBM. Full output: `results/score1.txt`, code: `model/score.py`.

**R² over all test places, days ahead**

| | 0 | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|---|
| Mix, NO₂ | 0.458 | 0.544 | 0.537 | 0.533 | 0.518 | 0.503 |
| Mix, CO | 0.718 | 0.690 | 0.677 | 0.657 | 0.634 | 0.594 |
| Mix, SO₂ | 0.154 | 0.170 | 0.188 | 0.179 | 0.175 | 0.176 |
| Networks alone, NO₂ | 0.459 | 0.547 | 0.540 | 0.537 | 0.522 | 0.506 |
| Networks alone, CO | 0.700 | 0.670 | 0.656 | 0.635 | 0.607 | 0.561 |
| Networks alone, SO₂ | 0.134 | 0.148 | 0.167 | 0.161 | 0.154 | 0.148 |
| Without sun position (small networks), NO₂ | 0.448 | 0.534 | 0.525 | 0.519 | 0.496 | 0.478 |
| Without sun position (small networks), CO | 0.665 | 0.640 | 0.625 | 0.600 | 0.560 | 0.492 |
| Without sun position (small networks), SO₂ | 0.115 | 0.126 | 0.142 | 0.124 | 0.101 | 0.083 |

**Whole countries never seen (networks alone, nearest training place over 250 km)**

| | 0 | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|---|
| All, NO₂ | 0.372 | 0.428 | 0.423 | 0.416 | 0.398 | 0.388 |
| All, CO | 0.616 | 0.567 | 0.551 | 0.524 | 0.494 | 0.426 |
| All, SO₂ | 0.066 | 0.072 | 0.084 | 0.078 | 0.075 | 0.091 |
| India, NO₂ | 0.167 | 0.107 | 0.101 | 0.103 | 0.085 | 0.072 |
| India, CO | 0.527 | 0.381 | 0.339 | 0.338 | 0.416 | 0.501 |
| India, SO₂ | -0.229 | -0.241 | -0.253 | -0.219 | -0.162 | -0.098 |
| Tamil Nadu, NO₂ | -0.192 | -0.579 | -0.572 | -0.529 | -0.460 | -0.257 |
| Tamil Nadu, CO | 0.305 | 0.107 | 0.117 | 0.106 | 0.284 | 0.249 |
| Tamil Nadu, SO₂ | 0.016 | 0.017 | 0.022 | 0.020 | 0.032 | 0.020 |

**The same places with other places of the country in training (mix)**

| | 0 | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|---|
| India, NO₂ | 0.385 | 0.442 | 0.437 | 0.434 | 0.418 | 0.414 |
| India, CO | 0.646 | 0.562 | 0.548 | 0.538 | 0.579 | 0.612 |
| India, SO₂ | 0.137 | 0.150 | 0.162 | 0.174 | 0.213 | 0.229 |
| Tamil Nadu, NO₂ | 0.198 | 0.124 | 0.141 | 0.098 | 0.081 | 0.073 |
| Tamil Nadu, CO | 0.446 | 0.287 | 0.345 | 0.317 | 0.428 | 0.381 |
| Tamil Nadu, SO₂ | 0.020 | 0.025 | 0.034 | 0.036 | 0.053 | 0.058 |

**Each place judged alone, 30 days**

| | Median R² | Places above 0 | R² of place averages |
|---|---|---|---|
| Mix, NO₂ | −0.101 | 39 % | 0.728 |
| Mix, CO | +0.114 | 67 % | 0.891 |
| Mix, SO₂ | −0.011 | 46 % | 0.337 |
| Unseen countries, NO₂ | −0.250 | 28 % | 0.584 |
| Unseen countries, CO | +0.003 | 51 % | 0.741 |
| Unseen countries, SO₂ | −0.035 | 38 % | 0.072 |

**What this shows**
- The model tells polluted places from clean ones well (place averages). Inside one typical place it does not follow the ups and downs of NO₂ better than that place's own average, which is not known for a new place.
- Hiding whole countries costs about 0.12 for NO₂ and 0.10 to 0.14 for CO against hiding random places. India as an unseen country is weak for NO₂ (0.10 at 30 days).
- Sun position adds 0.008 to 0.022 for NO₂, 0.028 to 0.061 for CO, 0.019 to 0.063 for SO₂ (small networks).
- Images of another place bring R² below zero, so the images carry the result. Blue bands of another date lower NO₂ only from 0.537 to 0.531 at 30 days, so there is **no evidence that the model reads NO₂'s own absorption**.
- The same 499 places were used to choose inputs during the project, so the scores may be slightly favourable.

## Model 2: Sentinel-2 plus S5P up to today

A **separate** model. Same networks and data as Model 1, plus today's S5P and the mean of the last 30 days. Answers start tomorrow. In training S5P was hidden in 15 % of the images. Networks only (10 networks averaged, no LightGBM half). Same 499 never-seen places. **It needs S5P at use time, so it is not the answer to the main goal; Model 1 is.** Full output: `results/score2.txt`.

**R² over all test places, days ahead**

| | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|
| NO₂, Model 2 | 0.778 | 0.750 | 0.722 | 0.675 | 0.634 |
| NO₂, Model 1 (mix) | 0.544 | 0.537 | 0.533 | 0.518 | 0.503 |
| NO₂, No model: last 30 days of S5P carried forward | 0.771 | 0.726 | 0.666 | 0.548 | 0.410 |
| CO, Model 2 | 0.797 | 0.759 | 0.710 | 0.658 | 0.606 |
| CO, Model 1 (mix) | 0.690 | 0.677 | 0.657 | 0.634 | 0.594 |
| CO, No model: last 30 days of S5P carried forward | 0.756 | 0.682 | 0.551 | 0.311 | -0.014 |
| SO₂, Model 2 | 0.344 | 0.374 | 0.332 | 0.281 | 0.230 |
| SO₂, Model 1 (mix) | 0.164 | 0.184 | 0.179 | 0.175 | 0.176 |
| SO₂, No model: last 30 days of S5P carried forward | -0.065 | -0.135 | -0.312 | -0.541 | -0.771 |

**India (48 places)**

| | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|
| NO₂, Model 2 | 0.730 | 0.690 | 0.644 | 0.577 | 0.523 |
| NO₂, Model 1 (mix) | 0.442 | 0.437 | 0.434 | 0.418 | 0.414 |
| NO₂, No model: last 30 days of S5P carried forward | 0.742 | 0.696 | 0.625 | 0.495 | 0.244 |
| CO, Model 2 | 0.680 | 0.635 | 0.575 | 0.574 | 0.593 |
| CO, Model 1 (mix) | 0.562 | 0.548 | 0.538 | 0.579 | 0.612 |
| CO, No model: last 30 days of S5P carried forward | 0.624 | 0.547 | 0.408 | 0.149 | -0.392 |
| SO₂, Model 2 | 0.503 | 0.549 | 0.502 | 0.461 | 0.379 |
| SO₂, Model 1 (mix) | 0.148 | 0.163 | 0.174 | 0.213 | 0.229 |
| SO₂, No model: last 30 days of S5P carried forward | 0.391 | 0.401 | 0.274 | -0.002 | -0.833 |

**Tamil Nadu (15 places)**

| | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|
| NO₂, Model 2 | 0.506 | 0.432 | 0.333 | 0.219 | 0.129 |
| NO₂, Model 1 (mix) | 0.124 | 0.141 | 0.098 | 0.081 | 0.073 |
| NO₂, No model: last 30 days of S5P carried forward | 0.518 | 0.416 | 0.296 | 0.065 | -0.327 |
| CO, Model 2 | 0.527 | 0.493 | 0.342 | 0.369 | 0.271 |
| CO, Model 1 (mix) | 0.287 | 0.345 | 0.317 | 0.428 | 0.381 |
| CO, No model: last 30 days of S5P carried forward | 0.458 | 0.397 | 0.166 | -0.343 | -1.746 |
| SO₂, Model 2 | 0.219 | 0.273 | 0.220 | 0.106 | 0.005 |
| SO₂, Model 1 (mix) | 0.019 | 0.029 | 0.036 | 0.053 | 0.058 |
| SO₂, No model: last 30 days of S5P carried forward | -0.138 | -0.202 | -0.338 | -0.695 | -1.045 |

**Median place, each place judged alone**

| | 5 days | 30 days | 120 days |
|---|---|---|---|
| NO₂, Model 2 | +0.301 | +0.158 | +0.014 |
| NO₂, Model 1 (mix) | -0.090 | -0.101 | -0.091 |
| NO₂, No model: last 30 days of S5P carried forward | +0.263 | +0.027 | -0.397 |
| CO, Model 2 | +0.448 | +0.237 | +0.112 |
| CO, Model 1 (mix) | +0.151 | +0.114 | +0.115 |
| CO, No model: last 30 days of S5P carried forward | +0.368 | -0.053 | -0.672 |
| SO₂, Model 2 | +0.066 | +0.034 | -0.012 |
| SO₂, Model 1 (mix) | -0.002 | -0.011 | -0.007 |
| SO₂, No model: last 30 days of S5P carried forward | -0.542 | -0.887 | -1.238 |

**What this shows**
- Model 2 beats Model 1 for every gas at 5, 30 and 120 days (95 % ranges above zero). The gain shrinks with time: CO at 120 days only +0.011.
- **Most of Model 2's short-range NO₂ score is S5P's own memory.** At 5 days, simply carrying S5P forward gives 0.771 against 0.779 on the same cells (+0.008, range +0.003 to +0.014). The model earns its place later: +0.059 at 30 days and +0.233 at 120 days for NO₂; +0.160 and +0.625 for CO.
- With S5P hidden, Model 2 still scores NO₂ 0.528 and CO 0.618 at 30 days, close to Model 1's networks (0.537 and 0.635). It did keep learning from Sentinel-2.
- With pictures of another place it falls from 0.722 to 0.502 (NO₂) and 0.710 to 0.440 (CO), so it does use the pictures.
- Not tested: Model 2 on whole unseen countries.
- SO₂ at 5 and 15 days is judged here on answers that start tomorrow, so Model 1's SO₂ differs slightly from the Model 1 table.

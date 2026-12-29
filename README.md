# AirQ: forecasting NO₂, SO₂ and CO from Sentinel-2 images

Give the model Sentinel-2 images of a place it has never seen. It forecasts NO₂, SO₂ and CO on a 20 × 20 grid of 5.5 km cells, from the image day up to 120 days ahead. Sentinel-5P (S5P) is the teacher during training.

This branch holds only the code of the two final models, the code that collected their data, and the final scores.

| | Reads | Use |
|---|---|---|
| **Model 1** (main result) | Sentinel-2 bands, the place's own older images, sun height and day length | any place, no gas measurement needed |
| **Model 2** (separate) | the same, plus S5P up to today | places where today's S5P is available |

Neither model receives weather, coordinates, country, land-use maps or power-plant lists. Latitude only enters through the sun numbers.

## Results

R² on 499 places never seen in training, days ahead:

| | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---|---|---|
| Model 1, NO₂ | 0.544 | 0.537 | 0.533 | 0.518 | 0.503 |
| Model 1, CO | 0.690 | 0.677 | 0.657 | 0.634 | 0.594 |
| Model 1, SO₂ | 0.170 | 0.188 | 0.179 | 0.175 | 0.176 |
| Model 2, NO₂ | 0.778 | 0.750 | 0.722 | 0.675 | 0.634 |
| Model 2, CO | 0.797 | 0.759 | 0.710 | 0.658 | 0.606 |
| Model 2, SO₂ | 0.344 | 0.374 | 0.332 | 0.281 | 0.230 |

Read [RESULTS.md](RESULTS.md) before quoting these numbers: it has unseen countries, India and Tamil Nadu, and the limits.

## Folders

| | |
|---|---|
| `jobs.py` | the list of all Kaggle jobs, what each one needs, and the command to start them |
| `model/common.py` | paths, label scale, sun numbers, held-out places |
| `model/prepare.py` | what each place normally looks like (its older images) |
| `model/s5_inputs.py` | the extra S5P inputs of Model 2 |
| `model/network.py` | the network |
| `model/data.py` | reads batches and turns them into network inputs |
| `model/train.py` | training and testing on two GPUs |
| `model/simple.py` | the LightGBM half of Model 1 |
| `model/score.py` | all final scores |
| `collect/` | data collection, only needed to rebuild the data from nothing |
| `places/` | the 499 test places with their groups, and the extra training places |
| `results/scores.txt` | full output of the final scoring |
| `tests/` | run everything on a small made-up data set |

## Start here

```bash
pip install -r requirements.txt
```

```bash
python3 -m pytest -q
```

```bash
python3 jobs.py list
```

Training loads about 19 GB of data, so everything real runs on Kaggle. The tests need no data and take about a minute.

## Reproduce the models

1. **Access.** The Kaggle data and jobs are private. Ask the owner of this repository to add your Kaggle account to the dataset `airq-world-series` and the job `airq-series-more-data`. For Model 2 also `airq-series-more-labels-0` to `-9`.
2. **Your Kaggle account.** Set up the Kaggle command line with your own key (never put it in this repository), then:

   ```bash
   export KAGGLE_USERNAME=your-kaggle-name
   ```

3. **Start the jobs in this order.** Wait until a step is finished before the next one. Jobs in one step can run at the same time.

   | Step | Jobs | Runs on |
   |---|---|---|
   | 1 | `final-so2`, `final-prepare` | CPU |
   | 2 | `final-s5-inputs` (Model 2 only), `final-simple` | CPU |
   | 3 | `final-model1`, `final-countries`, `final-model2` | two T4 GPUs |
   | 4 | `final-score` | CPU |

   ```bash
   python3 jobs.py push final-so2
   ```

   Kaggle runs at most two GPU jobs at once and gives 30 GPU hours a week. All three GPU jobs together need about 10.

An interrupted GPU job saves after every pass. On its Kaggle page, add its own output as an input and run it again to continue.

**Only want to score or use the trained networks?** Ask for access to the jobs `airq-worldnet-final-model1`, `-countries`, `-model2`, `-simple` and `-s5-inputs`, then set `export AIRQ_MODEL_OWNER=antonioroger2` and start `final-score`. Files named `world_m1_*_all.pt` and `world_m2_*_all.pt` are the networks trained on all 2,016 places: use these for new places. They have no test score of their own.

The code in this branch was run on the real data on 29 December 2026: the prepared files and every score came out the same as in the original project. The GPU training itself was compared on made-up data, where it gives identical numbers; it was not repeated on the real data. GPU training is not exactly repeatable, so a new run will differ slightly.

## Rebuild the data from nothing

Only if the prepared data is lost. All sources are public and need no login. Start the collection jobs in the order `python3 jobs.py list` shows, always after the jobs they need. Two steps are done by hand or differ:

- When `series-data` is finished, save its output as a Kaggle dataset named `airq-world-series`.
- `series-more-data` needs `final-so2`, so run that first.

The packed files also contain MODIS emissivity. An earlier model used it; the final models never read it. Sentinel-5P files get reprocessed from time to time, so rebuilt data can differ slightly.

## Rules for changing the models

- Judge every change on the held-out places (`places/held_out_random.csv`). `model/common.py` stops if the draw changes.
- A new input that is not Sentinel-2 belongs in a separate model, with scores before and after.
- S5P is a label. Only Model 2 may read it.
- Do not claim that the model sees NO₂'s own absorption: the test for it was negative (see RESULTS.md).

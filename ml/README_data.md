# Data

## Source and licence

| | |
|---|---|
| Source | [tibzsecondaire/velib-data](https://github.com/tibzsecondaire/velib-data): the Vélib' Métropole GBFS feeds, saved as one Parquet file per UTC day |
| Origin | Vélib' Métropole open data (`station_status`, `station_information`) |
| Licence | Open Database License (ODbL) 1.0. We credit the source and share any derived database under the same licence |
| Snapshot we use | Files `2026-10-05.parquet` to `2026-10-24.parquet`, downloaded on 2026-12-02. The SHA-256 of every raw file is recorded in each version's `meta.json` |
| Why these days | The archive has 80 to 96 filled 15-minute slots per day until 25 October. After that it thins out (about 60 per day, then about 48), so later days are not used |

## From raw snapshots to a dataset

`python -m ml.build_dataset <version>` does the following, the same way every time:

1. Keep reports from stations that are installed and renting, with at least one bike or one free dock.
2. Snap each station to a 15-minute grid: the last report inside each slot.
3. The target is the same station's bike count in the slot exactly 60 minutes later. Rows without that later slot are dropped.
4. Split by Paris local day into training and hold-out.

Each version is a folder with `train.parquet`, `eval.parquet` and `meta.json`.

| Column | Type | Meaning |
|---|---|---|
| `station_id` | int64 | Vélib' station identifier |
| `ts` | timestamp, UTC | Start of the 15-minute slot |
| `bikes` | int32 | Bikes available (mechanical + electric) |
| `docks` | int32 | Free docks |
| `target` | int32 | Bikes available 60 minutes after `ts` |

Features are not stored in the dataset. They are computed inside the model (`ml/model.py`), so training and serving use the same code.

## Split design

Time matters, so the split is chronological and never random.

- The **hold-out** is the last two days of each version. It is never used for fitting or tuning.
- Training rows whose target falls inside the hold-out are dropped, so the last training target is strictly before the first hold-out row.
- The station profile (what usually happens at this station at this hour) is learned from training rows only.
- When a new version arrives, the current champion and the new candidate are scored on the **same** hold-out rows of that version. The champion was trained on an earlier version, so it has not seen them.

## Versions

| | v1 | v2 |
|---|---|---|
| Description | School term. First usable dataset, for the baseline | Adds 17 to 23 October, the first week of the Toussaint school holidays |
| Training days | 6 to 14 October 2026 | 6 to 21 October 2026 |
| Hold-out days | 15 and 16 October (Thursday, Friday) | 22 and 23 October (Thursday, Friday) |
| Training rows | 1,226,545 | 1,998,727 |
| Hold-out rows | 235,638 | 188,199 |
| Stations | 1,504 | 1,506 |
| Git tag | `data-v1` | `data-v2` |
| DVC hash (`data/<version>.dvc`) | `ea32670e499ee7b9899c21c4a3b6e9ca.dir` | `1a7f2940ffff5f5d74ee9b5160a99400.dir` |
| Raw files | `2026-10-05` to `2026-10-17` | `2026-10-05` to `2026-10-24` |

**What changes between v1 and v2.** v2 adds one week of observations (772,182 more training rows), and that week is a school holiday. The first nine training days are identical to v1; the hold-out moves from 15 and 16 October to 22 and 23 October. Commuter stations behave differently on holidays, so a model trained on term weeks only is expected to do worse on the v2 hold-out than a model that has seen holiday days. That is the documented reason to retrain.

**A known limit.** Both hold-outs are weekdays. On weekend days the model is about as good as the "no change" forecast and not better. See `README_experiments.md`.

## Data contract

`python -m ml.contract data/<version>` must pass before any training. It checks:

- the five columns exist with the expected types, and no value is missing;
- `bikes`, `docks` and `target` are between 0 and 150, and no row has zero bikes and zero docks;
- no duplicate `(station_id, ts)`, and every timestamp is on the 15-minute grid;
- at least 1,000 stations, 100,000 training rows and 20,000 hold-out rows;
- every row is inside the days declared in `meta.json`, and row counts match it;
- training ends before the hold-out starts, target times included.

The first build of v1 failed this contract: 142 rows came from stations reporting no bikes and no docks at all. The build now drops them (step 1 above).

## Storage and reproduction

Datasets are tracked with DVC. Git holds only the pointers (`data/v1.dvc`). The files live in Azure Blob Storage: account `velibdvc15199`, container `dvc`, prefix `dvcstore`.

```bash
pip install -r ml/requirements-data.txt
dvc remote modify --local azure sas_token "<SAS token>"   # stays in .dvc/config.local, never committed
git checkout data-v1
dvc pull data/v1.dvc
python -m ml.contract data/v1
```

To rebuild a version from the raw archive instead of pulling it: `python -m ml.build_dataset v1`.

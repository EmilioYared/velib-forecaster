# Vélib' Forecaster

Predicts how many bikes a Paris Vélib' station will have in 60 minutes. The app shows the MLflow model version that served each prediction.

## Branch flow

```
feature/*  ──PR (reviewed)──▶  dev  ──PR──▶  staging  ──PR──▶  main
```

| Branch | Purpose | How changes get in |
|---|---|---|
| `main` | Production. Every merge deploys online. | PR from `staging` only |
| `staging` | Release candidate, validated in a staging container. | PR from `dev` only |
| `dev` | Integration of finished features. | Reviewed PR from `feature/*` |
| `feature/<short-name>` | One task, short-lived. Branched from `dev`, deleted after merge. | Direct commits |

Rules:

1. Never commit directly to `main`, `staging` or `dev`. They are protected and need passing CI checks.
2. Start every task from an up-to-date `dev`:
   ```bash
   git switch dev && git pull
   git switch -c feature/<short-name>
   ```
3. Push and open a PR into `dev`. Another teammate reviews and approves it.
4. Keep feature branches small and merge them within a few days.

The full working agreement is in [CONTRIBUTING.md](CONTRIBUTING.md). The team is listed in [TEAM.md](TEAM.md).

## Workflow triggers

To be filled in as workflows are added.

| Workflow | Trigger | What it does |
|---|---|---|
| CI (`ci.yml`) | PR to `dev`, `staging`, `main` | Lint (`ruff`) and tests (`pytest`). Docker build and container smoke test are added with the app |
| Collect (`collect.yml`) | Every 15 minutes (cron) and `workflow_dispatch` | Fetch the live Vélib' feeds, validate them, store one snapshot in Azure Blob Storage, report the day's coverage |
| Staging | Push to `staging` | Start and test the release candidate container |
| Deploy | Push to `main` | Deploy commit-tagged image, wait for readiness, live smoke test |
| CT | `workflow_dispatch` with dataset version | Validate data, evaluate champion, retrain, promote or retain |
| Rollback | `workflow_dispatch` with model version | Move `champion` to a previous version and verify |

## Collector

The collector saves one snapshot of all stations every 15 minutes to `raw/YYYY/MM/DD/HHMM.json.gz` (UTC) in Azure Blob Storage. It validates the feed before it writes: a stale, too small or mostly malformed feed is refused and nothing is uploaded.

Scheduled workflows run from the default branch (`dev`). GitHub can delay or skip scheduled runs, so the coverage report shows how many of the 96 daily slots were filled.

Settings, all from the environment:

| Variable | Purpose |
|---|---|
| `AZURE_STORAGE_ACCOUNT` | Storage account name |
| `AZURE_STORAGE_CONTAINER` | Container name |
| `AZURE_STORAGE_SAS_TOKEN` | Container SAS token (secret) |
| `GBFS_BASE_URL` | Optional. Overrides the feed location |

```bash
pip install -r requirements-dev.txt
pytest                                           # tests, no network needed
python -m collector.collect                      # store one snapshot
python -m collector.coverage --date 2026-12-01   # coverage of one UTC day
```

## Layout

- `app/`: web app and inference service
- `ml/`: training, evaluation, promotion rules, data and experiment READMEs
- `collector/`: scheduled Vélib' snapshot collector
- `tests/`: automated tests
- `.github/workflows/`: GitHub Actions

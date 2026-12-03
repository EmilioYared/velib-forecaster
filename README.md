# Vélib' Forecaster

**Live: https://velib-forecaster.onrender.com** ([docs](https://velib-forecaster.onrender.com/docs), [model info](https://velib-forecaster.onrender.com/model-info)). The free plan sleeps when idle, so the first request can take up to a minute.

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
| CI (`ci.yml`) | PR to `dev`, `staging`, `main` | Four required jobs: **Lint** (`ruff`), **Types** (`mypy`), **Tests** (`pytest`, coverage at least 85%), **Docker build and smoke test** (build the image, scan it for critical vulnerabilities that have a fix (Trivy), start it with a test model, wait for `/ready`, make a real prediction and check the model version) |
| Collect (`collect.yml`) | `workflow_dispatch`, started every 15 minutes by an Azure timer (`infra/collect-trigger.json`). The cron line is a backup | Fetch the live Vélib' feeds, validate them, store one snapshot in Azure Blob Storage, report the day's coverage |
| Staging (`staging.yml`) | Push to `staging` | Build the image once, start it against the real registry with the staging model, smoke test it, check the reload endpoint, run the browser tests of the web page (Playwright) and a load test with a latency gate (Locust, 95th percentile under 800 ms with no failed request), then publish it to GHCR tagged with the commit SHA |
| Deploy (`deploy.yml`) | Push to `main` | Reuse the image validated in staging, deploy it to Render, wait for readiness, smoke test the live URL with a real prediction and the expected model version, roll back to the previous image if that fails. A manual run with `rollback_drill` forces that failure to exercise the rollback |
| Continuous training (`ct.yml`) | `workflow_dispatch` with a dataset version and a model name | Pull the dataset from Azure, validate the contract, score the champion on the hold-out, apply the retraining rule, train a candidate, compare on the same rows, promote or retain. Publishes `decision.json`. After a promotion on the production model it asks the live app to reload and verifies the new version with a live prediction; if that fails it restores the previous champion |
| DORA metrics (`dora.yml`) | After every deploy, weekly, and `workflow_dispatch` | Compute deployment frequency, lead time for changes, change failure rate and time to restore from the deploy history, and publish them in the run summary |
| Rollback (`rollback.yml`) | `workflow_dispatch` with a model version, a model name and a reason | Move `champion` back to a previously approved version, ask the live app to reload, verify the version with a live prediction. Refused, with nothing changed, for a version that does not exist or was never approved |

## The app

A web page and an API that predict the number of bikes at a station 60 minutes ahead. The page at `/` lets you search a station or click it on a map, forecast from its live state or from a what-if, and see which model version answered and how the model is doing against the real counts.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Prediction for one station. Send only `station_id` to use the station's live state, or add `bikes` and `docks` for a what-if. A what-if may also set `ts` (ISO time with offset) to ask about another moment |
| `GET /` | The web page |
| `GET /stations` | Stations the serving model knows, with name, position and size |
| `GET /model-info` | Name, version, alias, run id and dataset version of the loaded model |
| `GET /ready` | 200 only when the approved model is loaded and has made a test prediction, otherwise 503 with the reason |
| `GET /health` | 200 while the process is alive, with the build revision that is running |
| `POST /admin/reload` | Load the current champion and switch to it only if it can predict. Needs the `X-Admin-Token` header. Used by the training and rollback workflows |
| `GET /accuracy` | Live accuracy: the serving model's error on the latest real data, next to the error of the no-change forecast on the same stations |
| `GET /metrics` | Prometheus metrics: requests, latency, predictions by trend and model version, model version served, drift per feature, live accuracy |
| `GET /docs` | Interactive API documentation |

The model comes from the MLflow Model Registry: the app resolves the `champion` alias to a concrete version at start-up and loads that version. If the registry is unreachable the app stays up, answers 503 on `/ready`, and retries.

Sample input and output:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json"      -d '{"station_id": 1001, "bikes": 4, "docks": 16}'
```

```json
{"station_id": 1001, "current_bikes": 4, "capacity": 20, "predicted_bikes": 6.0,
 "horizon_minutes": 60, "predicted_for": "2026-12-01T17:35:55Z", "input_source": "request",
 "model": {"name": "velib-forecaster", "version": "test-1"}}
```

Every response carries an `X-Request-ID` header. Send your own to follow a request through the logs.

Errors: 422 for a malformed or out-of-range body, 404 for a station the model does not know, 409 when the station is not reporting in the live feed, 503 when the model is not ready or the live feed is down.

Settings, all from the environment (see `.env.example`):

| Variable | Purpose |
|---|---|
| `MODEL_SOURCE` | `registry` (default) or `local` |
| `MLFLOW_TRACKING_URI` | Registry address. Required for `registry` |
| `MODEL_NAME`, `MODEL_ALIAS` | Registered model and alias. Defaults: `velib-forecaster`, `champion` |
| `MODEL_PATH` | Model directory. Required for `local` |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Registry credentials (secret) |
| `ADMIN_TOKEN` | Shared secret for `/admin/reload` (secret). The endpoint is disabled when unset |
| `APP_REVISION` | Build revision shown by `/health`. Set in the image |
| `LOG_LEVEL` | Level of the JSON logs written to standard output. Default `INFO` |
| `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_CONTAINER`, `AZURE_STORAGE_SAS_TOKEN` | Read-only access to the collector's snapshots, for live accuracy (the token is a secret). Live accuracy is off when unset |
| `ACCURACY_INTERVAL_SECONDS` | How often live accuracy is recomputed. Default 600 |
| `FAULT_INJECTION` | Alert drills only. Lets a request ask for a failure. Default off, never set in production |

Run it locally with the synthetic test model:

```bash
pip install -r requirements-dev.txt
python -m scripts.make_test_model build/test-model
MODEL_SOURCE=local MODEL_PATH=build/test-model uvicorn app.main:create_app --factory
```

### Docker

The image holds only the serving code and its dependencies. The model is fetched from the registry at start-up, so the same image serves any approved version.

```bash
python -m scripts.make_test_model build/test-model
cp .env.example .env
docker compose up --build
python scripts/smoke_test.py http://localhost:8000 --station 1001 --expect-version test-1
```

## Monitoring

`docker compose up --build -d` starts the API with Prometheus and Grafana.

| | |
|---|---|
| Prometheus | http://localhost:9090/targets. Scrapes the local API every 5 seconds and the production service every 30 seconds |
| Grafana | http://localhost:3000 (admin / admin). Dashboard **Vélib' Forecaster API** in the folder Velib, with a **Service** selector for local or production |
| Dashboard panels | Model version served, API up, requests per second, share of 5xx, 95th percentile latency, predictions per class, drift per feature with the 0.20 line, predictions by model version, live accuracy against the no-change forecast |
| Alerts, by email | **API down** (1 minute), **High error rate** (more than 5% of `/predict` in 5xx over 2 minutes), **Data drift** (a feature at or above 0.20 for 2 minutes: investigate, do not retrain automatically), **Live accuracy degraded** (the model worse than no change by more than 0.3 bikes for 1 hour) |

Everything is provisioned from files in `monitoring/`: the data source, the dashboard (`monitoring/dashboard.json`), the alert rules and the email contact point. Mail settings come from `.env` (`SMTP_*`, `ALERT_EMAIL`).

Exercise it with recorded rows:

```bash
python scripts/replay.py --file data/v2/train.parquet --shuffle             # normal traffic
python scripts/replay.py --file data/v2/train.parquet --shuffle --shift 0.2 # stations emptied: drift
python scripts/replay.py --file data/v2/train.parquet --limit 300 --rate 5 --broken  # 5xx
```

**Shadow mode.** When the registry has a `challenger` alias, the app loads that version next to the champion. The challenger scores the same requests and the same live snapshots, its answers are logged and measured, and they are never returned to a user. That shows how a candidate would behave on real traffic before it is trusted with it.

```bash
python -m ml.challenger set 1 --model-name velib-forecaster     # then reload the app
python -m ml.challenger clear --model-name velib-forecaster
```

**Live accuracy.** The truth for a 60-minute forecast arrives 60 minutes later. Every 10 minutes the app takes the collector's snapshot from an hour ago, predicts all stations with the serving model, and compares with the newest snapshot. The result is the model's error on real data, next to the no-change error on the same stations. It does not depend on user traffic.

What to do when an alert arrives is in [RUNBOOK.md](RUNBOOK.md).

## Collector

The collector saves one snapshot of all stations every 15 minutes to `raw/YYYY/MM/DD/HHMM.json.gz` (UTC) in Azure Blob Storage. It validates the feed before it writes: a stale, too small or mostly malformed feed is refused and nothing is uploaded.

**Why the schedule lives in Azure.** GitHub treats scheduled workflows as best effort. In the first 26 hours it started this one once instead of about a hundred times, and re-registering the schedule under the repository owner changed nothing. The work still runs in GitHub Actions; only the clock moved. An Azure Logic App calls the workflow's manual trigger every 15 minutes with a token that can start workflows in this repository and nothing else. The coverage report shows how many of the 96 daily slots were filled.

```bash
az deployment group create -g velib-forecaster-rg --name collect-trigger    --template-file infra/collect-trigger.json --parameters githubToken=<token>
```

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

Deployment details, the twelve factors and how to reproduce a deployment are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Layout

- `app/`: web app and inference service
- `ml/`: model, dataset builds, data contract, training, promotion rules. Data is documented in [ml/README_data.md](ml/README_data.md), the metric, gates and runs in [ml/README_experiments.md](ml/README_experiments.md)
- `data/`: DVC pointers to the dataset versions stored in Azure
- `collector/`: scheduled Vélib' snapshot collector
- `infra/`: Azure resources as code (collector timer)
- `monitoring/`: Prometheus configuration, Grafana dashboard, alert rules
- `e2e/`: browser tests of the web page and the load test, run against the staging container
- `scripts/`: test model builder, smoke test, traffic replay, deploy and refresh helpers, DORA metrics
- `tests/`: automated tests
- `.github/workflows/`: GitHub Actions

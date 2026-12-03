# Deployment

Production URL: **https://velib-forecaster.onrender.com** (Render, free plan, Frankfurt). It is also the `APP_URL` repository variable and the `production` environment on the repository page.

Sample input:

```bash
curl -X POST https://velib-forecaster.onrender.com/predict -H "Content-Type: application/json" \
     -d '{"station_id": 213688169}'                               # live state of the station
curl -X POST https://velib-forecaster.onrender.com/predict -H "Content-Type: application/json" \
     -d '{"station_id": 213688169, "bikes": 5, "docks": 15}'    # what-if
curl https://velib-forecaster.onrender.com/model-info             # loaded model version
```

The free plan stops the container after about 15 minutes without traffic. The next request starts it again, which takes up to a minute while the model is fetched from the registry.

## Which branch triggers what

| Event | Workflow | What runs | Result |
|---|---|---|---|
| Pull request into `dev`, `staging` or `main` | `ci.yml` | Lint, type checks, tests with coverage, image build, container smoke test with a test model | Four required checks. A failing PR cannot merge |
| Push to `staging` (a merged promotion PR) | `staging.yml` | Build the image once, start it against the real registry with the **staging** model, smoke test, test the reload endpoint, browser tests, load test with a latency gate, push the image | A validated image in GHCR tagged with the commit SHA and the tree hash |
| Push to `main` (a merged promotion PR) | `deploy.yml` | Select the validated image, deploy it to Render, wait for readiness, smoke test the live URL, roll back on failure | Production updated with no manual step |
| Manual, `ct.yml` | Continuous training | Fetch a dataset version, validate, evaluate the champion, train, compare, promote or retain, then reload the live app and verify | A decision, and a new champion serving live when the gates pass |
| Manual, `rollback.yml` | Rollback | Move `champion` to an approved version, reload the live app, verify | The previous model serving live |
| Every 15 minutes, `collect.yml` | Collector | Store one validated snapshot of the live feed | Data for live accuracy |

## How an image is identified

- Every image is tagged with the **commit SHA** that produced it: `ghcr.io/emilioyared/velib-forecaster:<sha>`.
- It also carries `tree-<hash>`, the Git tree hash of the source. A promotion PR creates a new merge commit on `main`, but the source tree is identical to the one validated on `staging`, so the tree hash is the same. `deploy.yml` finds the staging image by that tag and gives it the `main` commit SHA without rebuilding. The bytes that were tested are the bytes that run.
- The tree hash is baked into the image as `APP_REVISION` and returned by `GET /health`, so a deploy job can wait until the new build is the one answering.

## The production deploy, step by step

1. Select `tree-<hash>` from GHCR and tag it with the `main` commit SHA. If no validated image exists for this tree, build it.
2. Read `/health` on the live site to remember the revision serving now.
3. Resolve the `champion` alias in the registry to a concrete version number.
4. Ask Render to deploy the image and wait until Render reports it live.
5. Smoke test the live URL: wait for the new revision, wait for `/ready`, make a real prediction, check that `/ready`, `/model-info` and the prediction all report the champion version, and that invalid input gets 422.
6. If step 5 fails, deploy the previous revision's image again, verify it, and fail the run.

## Rollback drill

The automatic rollback only runs when a deploy fails, which should be rare. To prove it works, run the Deploy workflow by hand on `main` with `rollback_drill` ticked. It redeploys the current image, makes the live check expect a model version that does not exist, and lets the rollback step deploy the previous revision's image again and verify it. Production serves the same build throughout. The run ends red on purpose, and counts as a failed deploy in the DORA metrics.

Drill of 3 December 2026, [run 47181800532](https://github.com/EmilioYared/velib-forecaster/actions/runs/47181800532): the image was deployed and went live, the live check failed as forced (`serving the expected version drill-forced-failure (got 2)`), the rollback step deployed `tree-d3e8d4f6…` again and verified it, and the site kept answering with model version 2.

## Reproducing a deployment by hand

```bash
export RENDER_API_KEY=... RENDER_SERVICE_ID=...
python scripts/render_deploy.py ghcr.io/emilioyared/velib-forecaster:<sha>
python scripts/smoke_test.py "$APP_URL" --station 213688169 \
       --expect-revision <tree hash> --expect-version <champion version>
```

Any earlier image can be deployed the same way, which is also the manual rollback of the application.

## Model changes: refresh, verify, roll back

The image does not contain a model. The app resolves `champion` at start-up and again on `POST /admin/reload`.

- **After a promotion or a rollback**, the workflow calls `/admin/reload` with the admin token (`scripts/refresh_model.py`), then makes a live prediction and checks the version it reports (`scripts/smoke_test.py`).
- **If that verification fails after a promotion**, the training workflow moves `champion` back to the previous version, reloads again, and fails the run. A promotion that cannot be served does not stay in place.
- **If the new model cannot be loaded or cannot predict**, the reload answers 502 with the reason and the app keeps serving the previous model. `/ready` stays 200 with the previous version, so users are not affected. The workflow sees the version did not change and fails.
- **If the app does not become ready at all after a model change** (for example after a restart with a broken champion), `/ready` answers 503 with the reason while `/health` stays 200, so the platform keeps the process alive and it retries every 30 seconds. The fix is to move the alias back to the previous approved version with the rollback workflow; the next retry or a reload then loads it. No redeploy is needed.

Rollback by hand, when GitHub Actions is not available:

```bash
export MLFLOW_TRACKING_URI=... MLFLOW_TRACKING_USERNAME=... MLFLOW_TRACKING_PASSWORD=...
python -m ml.rollback <version> --model-name velib-forecaster --reason "why"
ADMIN_TOKEN=... python scripts/refresh_model.py https://velib-forecaster.onrender.com --expect-version <version>
```

## The twelve factors

| # | Factor | How this project implements it |
|---|---|---|
| 1 | Codebase | One Git repository. The same commit flows `dev` → `staging` → `main` and is deployed to every environment |
| 2 | Dependencies | Pinned in `app/requirements.txt`, `ml/requirements.txt` and `collector/requirements.txt`. The image installs them into its own virtual environment and relies on nothing from the host |
| 3 | Config | Everything that differs between environments is an environment variable, read once by typed settings (`app/settings.py`). A missing required value stops start-up. `.env.example` documents them; `.env` is never committed |
| 4 | Backing services | The model registry (DagsHub), the dataset store (Azure Blob) and the live feed are attached by URL and credentials. Staging and production differ only by `MODEL_NAME` |
| 5 | Build, release, run | **Build**: one image per source tree, in `staging.yml`. **Release**: that image plus the environment configured in Render. **Run**: the container. The image is never rebuilt between staging and production |
| 6 | Processes | One stateless process. The loaded model is a cache of what the registry holds and is rebuilt at start-up. Nothing is written to the local disk |
| 7 | Port binding | The app is self-contained: uvicorn binds to `$PORT`, supplied by the platform. No external web server |
| 8 | Concurrency | Scale out by running more containers. Each one resolves the champion by itself. Limit: `/admin/reload` reaches one instance, so with several instances a restart or one call per instance is needed |
| 9 | Disposability | Starts in seconds and reports ready only after a test prediction. uvicorn runs as PID 1 through `exec`, so `SIGTERM` stops it cleanly. A restart at any time is safe |
| 10 | Dev/prod parity | The same image runs in CI, staging and production. CI uses a small synthetic model through the same loading code; staging uses the real registry with a separate model name |
| 11 | Logs | Written to stdout and stderr only. Render and `docker logs` collect them. The app does not manage log files |
| 12 | Admin processes | One-off tasks run as commands from the same codebase and environment: `python -m ml.build_dataset`, `python -m ml.contract`, `python -m ml.pipeline`, and the reload endpoint |

**Limited relevance.** Factor 8: the service runs as a single instance on a free plan, so concurrency is by design rather than in use. Factor 12: there are no database migrations, so admin processes are limited to data and model tasks.

## Secrets and settings

| Name | Where | Used by |
|---|---|---|
| `DAGSHUB_TOKEN` | GitHub secret, Render environment | Registry access |
| `AZURE_STORAGE_SAS_TOKEN` | GitHub secret | Dataset pull, collector |
| `RENDER_API_KEY` | GitHub secret | Deploy |
| `ADMIN_TOKEN` | GitHub secret, Render environment | Model reload |
| `MLFLOW_TRACKING_URI`, `DAGSHUB_USERNAME`, `MODEL_NAME`, `APP_URL`, `RENDER_SERVICE_ID`, `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_CONTAINER` | GitHub variables | Workflows |

Nothing secret is in the repository or in the image.

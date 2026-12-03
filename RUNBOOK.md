# Runbook

What to do when an alert arrives. One section per alert. Alerts are defined in `monitoring/grafana/provisioning/alerting/rules.yml` and sent by email.

## Where to look first

| What | Where |
|---|---|
| Dashboard | Grafana → Velib → "Vélib' Forecaster API" (http://localhost:3000). The **Service** selector switches between the local API and production |
| Which model is serving | Dashboard panel "Model version served", or `GET /model-info` |
| Logs, local | `docker compose logs app --no-log-prefix` |
| Logs, production | Render dashboard → velib-forecaster → Logs |
| Targets | Prometheus → Status → Targets (http://localhost:9090/targets) |

Every log line is one JSON object, and every line of a request carries its `request_id`. The examples use `jq`; `fromjson?` skips the lines that are not JSON (uvicorn's and MLflow's own).

```bash
LOGS="docker compose logs app --no-log-prefix"

# Only errors
$LOGS | jq -R -c 'fromjson? | select(.level == "error")'

# Every line of one request, from its id
$LOGS | jq -R -c --arg id "<request id>" 'fromjson? | select(.request_id == $id)'

# Predictions per model version
$LOGS | jq -R -r 'fromjson? | select(.event == "prediction_made") | .model_version' | sort | uniq -c

# When did the model change?
$LOGS | jq -R -c 'fromjson? | select(.event == "model_loaded" or .event == "model_load_failed")'
```

---

## API down

**What it means.** Prometheus could not scrape the API for 1 minute. No prediction is being served.

**Severity.** Critical. Act now.

**Check.**
1. `curl <app url>/health`. No answer means the process is gone. An answer means only the scrape is failing: check the Targets page.
2. `docker compose ps` locally, or the service's Events on Render. Did it restart, crash, or fail to deploy?
3. The last log lines before it stopped. A `model_load_failed` line means the app is up but cannot reach the registry; that is not this alert, `/health` still answers.

**Fix.**
- Crashed locally: `docker compose up -d app`.
- A deploy broke production: `deploy.yml` rolls back by itself when its live check fails. If it did not, deploy the previous image by hand (see `DEPLOYMENT.md`, "Reproducing a deployment by hand").
- On the free plan the hosted service sleeps after 15 minutes without traffic. While Prometheus scrapes it, it stays awake.

**Resolved when** the target is UP again. The resolved email can take a few minutes.

---

## High error rate

**What it means.** More than 5% of `/predict` requests ended with a 5xx status over the last 2 minutes. Users are getting errors. 4xx answers (bad input, unknown station) do not count.

**Severity.** Critical.

**Check.**
1. Dashboard panel "Requests per second" by status: is it 500 or 503?
2. The errors themselves: `$LOGS | jq -R -c 'fromjson? | select(.level == "error")'`. Take one `request_id` and read all its lines.
3. **503** on requests without `bikes` and `docks`: the live Vélib' feed is unreachable. What-if requests still work.
4. **503** everywhere with "model not ready": the model is not loaded. See `/ready` for the reason.
5. **500** with `unhandled_error`: a bug or a bad model. Did it start right after a deploy or a model change? Compare with the `model_loaded` lines and the "Model version served" panel.

**Fix.**
- Started after a model change: run the **Rollback** workflow to the previous approved version. It reloads the app and verifies it.
- Started after a deploy: deploy the previous image.
- Live feed outage: nothing to fix on our side. The alert resolves when the feed returns.

**Drill.** Locally, `python scripts/replay.py --file data/v2/train.parquet --limit 300 --rate 5 --broken`. It needs `FAULT_INJECTION=true`, which the local compose file sets and production never does.

---

## Data drift

**What it means.** For at least 2 minutes, the last 500 predictions had inputs distributed differently from the champion's training data on at least one feature (PSI at or above 0.20). The email names the feature.

**Severity.** Warning. **Investigate. Do not retrain automatically.** Drift says the inputs changed. It does not say the model is wrong, and it does not say new training data would be better.

**Check.**
1. Which features? Dashboard panel "Drift per feature".
   - `bikes`, `docks`, `fill` high but `capacity` and `st_fill` normal: the stations are the usual ones, their state is unusual (a strike, an event, a rebalancing problem, weather).
   - `capacity` or `st_fill` high: the requests are for an unusual set of stations. Often one user or a test hammering a few stations, not a change in the world.
   - `st_flow` high: unusual hours or days for the traffic received.
2. Is it real traffic? 500 predictions is a small window. A single client repeating one request fills it.
3. Is the feed sane? Compare with the collector's latest snapshot.
4. Did the model change? A reload resets the window and switches the reference to the new model's training data.

**Then decide.**
- A test or a single client: nothing to do. The alert resolves when normal traffic returns.
- A real, lasting change in how stations behave: build a new dataset version that includes the new period and run the **Continuous training** workflow. The gates decide whether the retrained model is better. That is a human decision to start, never an automatic one.
- A broken input (the feed sending zeros, for example): fix or wait for the source. Retraining on broken data would make things worse.

**Drill.** `python scripts/replay.py --file data/v2/train.parquet --shuffle --shift 0.2` empties the stations to 20%. Follow it with normal traffic (`--shuffle` alone) to resolve.

---

## After any incident

- Note what happened, when, which `request_id` or run shows it, and what fixed it.
- If a model version was the cause, leave it registered but do not promote it again without a fix.
- If the alert was noise, change the rule rather than learning to ignore it.

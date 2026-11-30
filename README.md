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
| Staging | Push to `staging` | Start and test the release candidate container |
| Deploy | Push to `main` | Deploy commit-tagged image, wait for readiness, live smoke test |
| CT | `workflow_dispatch` with dataset version | Validate data, evaluate champion, retrain, promote or retain |
| Rollback | `workflow_dispatch` with model version | Move `champion` to a previous version and verify |

## Layout

- `app/`: web app and inference service
- `ml/`: training, evaluation, promotion rules, data and experiment READMEs
- `collector/`: scheduled Vélib' snapshot collector
- `tests/`: automated tests
- `.github/workflows/`: GitHub Actions

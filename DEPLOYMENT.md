# Azure evaluation deployment

## Package and server

The deployment entry point is `src.cloud:create_app()` using Gunicorn, one worker and four threads. Keep a single instance because the evaluation workspace uses SQLite and shared review state. This is an authenticated evaluation service, not a multi-school production service. Use synthetic records for the hosted demonstration.

The deployment archive contains source, UI, the trusted selected-model artifact and two aggregate result tables. Never upload survey rows, local SQLite files or credentials. Model training is separate; deployment does not refit the model.

## Azure App Service settings

- Subscription: Azure for Students; retain spending protection and do not upgrade to pay-as-you-go.
- Publish: Code. Runtime: Python 3.11. OS: Linux.
- Plan: Basic B1, single instance. Confirm the portal's regional price before creation; this consumes student credit.
- Enable HTTPS Only.
- Startup command: `gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 120 "src.cloud:create_app()"`.
- Environment variables: `ELIMU_USERNAME=emile`; `ELIMU_PASSWORD` set privately to a random secret of at least 20 characters; `ELIMU_DATABASE=/home/elimusentry/dashboard.sqlite3`; `SCM_DO_BUILD_DURING_DEPLOYMENT=true`; `OMP_NUM_THREADS=1`; `OPENBLAS_NUM_THREADS=1`.
- Deploy the clean ZIP with Azure CLI `az webapp deploy --resource-group rg-elimusentry --name APP_NAME --src-path ElimuSentry.zip --type zip` after configuring the settings. The ZIP's root requirements.txt is the cloud requirements file.

The service refuses to start without a sufficiently long password. Health endpoint `/healthz` is public; all app routes require credentials. Share credentials privately with evaluators, never in the report or repository. HTTPS is required for Basic authentication. The review token separately protects mutations against cross-site requests.

## Docker verification

Build locally: `docker build -t elimusentry:evaluation .`. Supply `ELIMU_PASSWORD` privately at runtime, expose container port 8000, and mount persistent storage at `/home/elimusentry`. The image uses an allowlist and excludes survey records and review databases. Docker verification and the Azure code deployment are separate deployment paths; do not claim Azure runs this custom image.

## Verification required after deployment

Confirm HTTPS redirection, anonymous rejection, health, authenticated UI, real selected-model scoring of synthetic inputs, schema rejection, review persistence after restart and CSV export. Measure warm latency (sample size, request type, median/p95), startup behavior and Azure price/cost separately. Do not describe estimates as billed costs or local timing as cloud timing. Record the actual URL, deployment commit and results only after verification.

The Docker build and local tests alone do not establish Azure deployment completion. Independent validation and additional follow-up outcomes remain research requirements.

Build the current ZIP with `python -m src.package_deployment`. The output is `deployment/ElimuSentry.zip` under the project root. The allowed region verified for this subscription is South Africa North; select a plan in that region. Local verification of an enhanced ZIP does not mean the running Azure site has been updated.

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

## Verified live service (28 November 2026)

Endpoint: https://elimusentry-emile-g4gpeherephabefh.southafricanorth-01.azurewebsites.net/ . Azure Linux Python 3.11, South Africa North, one Basic B1 instance. Code ZIP deployment is separate from the locally verified Docker image. No custom Docker image is claimed to run on Azure.

Deployment `1249c567-6948-48bc-9519-0b28b9be55b0` (tag `4dcacf1c`) succeeded, using code commit `4dcacf1c38b8e21ffb85b050f0b155f01629d9fb`. Package SHA-256: `6c009c7d61f47184b1992be37622e04142b5e1558011567518a8e11778bb8d4a`. Worker boot is logged at 14:17:48 UTC on 28 November 2026; final health, the 25 MB interface, unchanged headline results and the persisted fictional review note were checked after startup. A subsequent receipt-only commit does not change deployed code or the package. Source fingerprints and the earlier upload-release identity are retained in the evidence JSON.

- Public health: HTTP 200, model loaded. Seven protected routes reject anonymous requests with HTTP 401. Plain HTTP redirects to HTTPS with HTTP 301.
- Five authenticated browser scoring runs: 60 fictional children, 12 review places each. Median 1.60 s; nearest-rank p95 1.71 s. Measurement starts before the confirmation click and ends when the overview is visible; it includes browser automation, network, input validation, model scoring, database persistence and rendering. It is not isolated model compute, concurrent load capacity or a service-level guarantee.
- Twenty sequential warm health GETs from the user's Windows workstation: median 102.1 ms, nearest-rank p95 106.3 ms, after a warm-up request. Network time is included; inference is excluded.
- Portal-triggered restart confirmed successful; a healthy response was observed 33.1 s after requesting it. This is an observed readiness upper bound, not exact outage duration or isolated cold-start latency. A labelled note and Reviewed status on a fictional child persisted after restart.
- Review CSV and processing JSON downloaded and parsed successfully. CSV contains 60 fictional rows and the saved note. Processing JSON records quality/provenance without child records. Private downloaded files and notes are not committed.
- The live interface advertises 25 MB per input file or selected ZIP member; an 8 MB CSV reached mapping with all 8,000 rows. The 10,000-row, age, schema and archive-expansion safeguards remain enforced.

### Hosting cost basis

Microsoft's public Retail Prices API query uses `armRegionName eq 'southafricanorth' and serviceName eq 'Azure App Service' and skuName eq 'B1' and priceType eq 'Consumption'`; choose **Azure App Service Basic Plan - Linux**, not the Windows entry. On 28 November 2026 it returned USD **0.0243 per hour**, or **17.739 for 730 hours**. This is an illustrative regional retail estimate, not actual billed usage or a guaranteed student-offer rate. Additional services, taxes and bandwidth are excluded. Student credits pay eligible consumption; B1 is not a permanently free tier. Do not upgrade the subscription or add paid services for this evaluation.

Sources: https://prices.azure.com/api/retail/prices and https://learn.microsoft.com/azure/app-service/overview-manage-costs . Keep the Azure portal's subscription-specific cost view authoritative for actual usage. Raw timing samples, checks and limitations are stored in `phase2_implementation/evaluation_validation.json`.

### Repeat the public checks

Run `python -m src.cloud_verification --samples 20 --output data/processed/cloud_probe.json` from the repository root. It sends no credentials and does not create or alter cohorts. It checks health, warm client latency, anonymous rejection and HTTPS redirection. Its standard-library HTTP transport establishes connections differently from the recorded requests.Session measurement, so fresh timing samples can differ. Scoring, review persistence and download checks require a separate authenticated fictional-data walkthrough; never put a password in a command line or commit it.

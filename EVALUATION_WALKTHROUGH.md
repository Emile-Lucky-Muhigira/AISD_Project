# Technical evaluation walkthrough

## Scope and status

The selected compact logistic model is a retrospective research result. The authenticated Azure evaluation endpoint is live; see `DEPLOYMENT.md` and the current cloud evidence in `phase2_implementation/evaluation_validation.json`. The local dashboard supports review and does not establish operational effectiveness. No field pilot or dropout-prevention benefit has been demonstrated.

## Start the local demonstration

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.dashboard
```

Open http://127.0.0.1:8765. Use `--port 8766` if the first port is occupied. Keep the model artifact local and trusted. If absent, obtain the source survey data as described in README and run `python -m src.phase3_readiness` in the full research environment. Data and fitted joblib artifacts are not published in Git.

1. Use **Explore demo**, or upload `examples/synthetic_children.csv` with the **2009/10 price basis**. These are fictional children; no real outcomes exist for them.
2. Confirm 60 children and 12 priority alerts. The fixed rule is floor(0.20 × cohort size), with deterministic tie handling.
3. Filter the review queue, search a child ID and open its explanation. Point out missing values and that contribution direction is relative to the fitted baseline, not a cause of dropout.
4. Save a review status and note. Reload, reopen the saved cohort and verify persistence.
5. Export the filtered view and open the CSV. The download uses a normal attachment response and spreadsheet-formula escaping.
6. Upload a copy with a duplicate identity, an invalid age, an outcome column or an undeclared money basis. Show the rejection. A blank age is rejected because eligibility cannot be established; other missing predictors use development-fitted medians.
7. Open **Model results** and distinguish retrospective evaluation scores from the fictional demo cohort.
8. If demonstrating deletion, create a disposable synthetic cohort first. Deletion removes that local cohort and its review notes permanently; it is not a model operation.

## Rubric evidence to open

- **Data hygiene:** `phase1_strategy/Phase1_Strategy_Report.pdf`, `phase1_strategy/B1_missingness_tests.csv`, `phase2_implementation/missingness_diagnostics.json`, `src/missingness_diagnostics.py`, and figures 1.1, 2.1, 3.1, 3.2, 3.3 and 5.1. Little's test covers a fixed quantitative subset only, uses normal-model EM and an n/(n−1) covariance correction; raw/log sensitivities are exploratory because of skew, clustering and small missingness patterns. No test proves MAR or MNAR. Reference: Little (1988), doi:10.1080/01621459.1988.10478722; Li (2013), doi:10.1177/1536867X1301300407.
- **Split integrity:** `src/evaluation_split.py`, `src/validation_readiness.py`, `src/phase3_readiness.py`, and `tests/test_phase3_readiness.py`. Demonstrate district and household disjointness, fold-local imputation/scaling and outcome exclusion from scoring. IDs determine exclusion/ties, not model features. File hashes detect changes; they are not proof of statistical independence. A purge window is not a generic substitute for the survey transition and entity exclusions.
- **Model evaluation:** `selected_model_metrics.csv`, `selected_model_comparators.csv`, `selected_model_capacity.csv`, `selected_model_calibration_groups.csv` and `selected_model_probability_summary.csv` in `phase2_implementation`. Alternatives in the new audit share the same 1,049 development records and fold definitions. They are descriptive comparators, not a new selection search.
- **Errors and robustness:** `selected_model_subgroups.csv`, `selected_model_stress.csv`, `figures/fig_selected_model_audit.png`, and prior regional/attrition experiments. Subgroups inherit global alerts. Small groups have explicit flags and suppressed bootstrap intervals. Do not independently allocate 20% within a subgroup and present it as the global policy.
- **Reproducibility:** `README.md`, `requirements.txt`, `requirements-dashboard.txt`, dated execution records, tests, source fingerprints, synthetic CSV and launcher. Historical comprehensive notebook execution and selected-model execution are separate. Do not say every notebook/search was freshly rerun.
- **Deployment:** live authenticated Azure Linux B1 evaluation app; Docker verified separately. Open the live URL from README; demonstrate fictional scoring, schema checks, exports and saved reviews. Timing, restart persistence and regional cost estimates are recorded in `phase2_implementation/evaluation_validation.json`. Basic authentication and the review token serve different purposes. All authenticated users share one workspace; this is not institutional multi-user isolation.

## Questions and concise answers

**What is one row?** One child aged 8–13, enrolled at the starting survey, with a classified later schooling outcome. Unknown follow-up and basic-education completion are handled separately.

**What are the results?** Primary cohort: 731 children, 76 observed dropouts, 146 alerts, 30 TP, 116 FP, 46 FN and 539 TN. Precision 20.55%, recall 39.47%, F1 27.03%, AP 0.214. These remain the selected-model results.

**Why 20%?** It is a research workload assumption, not a measured staffing limit, probability cutoff or training split. Capacity scenarios expose the false-alert/detection trade-off. Real costs per review and missed dropout require stakeholder input; no financial benefit has been established.

**Did attendance prove extra value?** No. In the matched development-fit audit, the fixed background-only ablation catches the same number of primary dropouts at this budget. Compare AP and calibration too; do not infer causality, equivalence or benefit from a single point estimate.

**Is this an untouched test?** No. Final compact-model choice used retrospective temporal comparisons. Reserved districts were excluded from fitting but had been explored. This is selection optimism, even though transformations and coefficients did not use temporal labels.

**Can three waves provide 2,200+ training rows and an independent third-wave test?** Pooling both existing labelled transitions gives 2,702 rows / 333 dropout events but consumes the existing Wave 3 labels. Repeated children/households also mean rows are not independent children. A pooled fit needs Wave 4 or independent external outcomes for confirmation.

**What does calibration show?** Primary scores occupy a narrow interval and their mean exceeds observed prevalence. Rank-group calibration is descriptive and uncertain; a low coarse-bin error does not establish accurate individual probabilities. No new calibrator is fitted on the later cohort.

**What remains unresolved?** Independent evaluation; enough independent events for informative comparisons; unobserved attrition; validated calibration and support effectiveness. More than 1,000 explored fits cannot be undone by a new random split.

## Reproduce the aggregate audit

```powershell
.\.venv\Scripts\python.exe -m src.validation_readiness
.\.venv\Scripts\python.exe -m src.selected_model_audit
```

This audit loads the frozen selected model and fits declared alternatives on development only. It writes aggregate evidence and plots, not child-level scores. It does not change the selected artifact or use temporal scores to choose a replacement.

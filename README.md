# ElimuSentry: An Interpretable Early-Warning System for School Dropout

**Author:** Emile Lucky Muhigira (emuhigir@andrew.cmu.edu), Carnegie Mellon University Africa
**Course:** 04-652 Artificial Intelligence System Design

**Selected model:** 14-input regularized logistic regression without region identifiers or explicit missingness flags. On the retrospective household-disjoint primary cohort: precision **20.55%**, recall **39.47%**, F1 **27.03%**, AP **0.214** at 146 alerts. Final specification choice uses temporal comparisons; independent confirmation is still needed.

## Live evaluation

[Open ElimuSentry](https://elimusentry-emile-g4gpeherephabefh.southafricanorth-01.azurewebsites.net/) (credentials shared privately). The app uses the saved Ghana model; uploading data does not retrain it. Files up to 25 MB and 10,000 records are supported, subject to schema, age and compatibility checks.

On 28 November 2026, 20 sequential warm health requests measured 102.1 ms median / 106.3 ms p95. Five browser scoring workflows for 60 fictional children measured 1.60 s median / 1.71 s nearest-rank p95, including automation, network, validation, scoring, persistence and rendering. This small sequential sample is not a load test or isolated inference timing. A portal-confirmed restart preserved a fictional review note; healthy response was observed 33.1 s after the request, an upper-bound observation rather than an exact cold-start measurement.

Microsoft's regional retail API lists South Africa North Linux B1 at USD 0.0243/hour (about USD 17.74 for 730 hours), as checked on 28 November 2026. This is an estimate, not an invoice; student credit is consumed and ancillary charges are excluded. [Regional pricing source](https://prices.azure.com/api/retail/prices), [cost guidance](https://learn.microsoft.com/azure/app-service/overview-manage-costs). See [deployment verification](DEPLOYMENT.md) and [evaluation evidence](phase2_implementation/evaluation_validation.json).

## 1. Problem Statement

School dropout in Sub-Saharan Africa is a gradual process: absences accumulate and learning falls behind before a child finally leaves school. Most regional dropout models are trained on one-visit household surveys (e.g., DHS, MICS) that record only whether a child is *already* out of school, so they can describe risk but cannot warn in time to act.

**Objective:** Given a child aged 8–13 who is enrolled in school at survey wave *t*, use information measured at wave *t* (attendance, math and English test performance, household wealth, parents' education, orphanhood and school context) to predict whether the child will be **out of school at wave *t+1* without having completed basic education** (Junior High School in Ghana).

**Domain context:** The project supports **SDG 4 (Quality Education)**, Targets 4.1 and 4.5, by helping schools identify at-risk children early. The central hypothesis is that dynamic signals (attendance and performance) improve prediction beyond static background factors (wealth, parents' education).

## 2. Dataset

### 2.1 Source and Survey Structure

This project uses the **Ghana Socioeconomic Panel Survey (GSPS)**, produced through a collaboration between the University of Ghana’s Institute of Statistical, Social and Economic Research (ISSER), Yale University and Northwestern University.

The survey follows households and individuals across repeated interviews. This project uses **2009/10, 2013/14 and 2017/18** to connect children’s circumstances at one interview with their schooling outcomes several years later.

The original dataset contains **317 Stata (`.dta`) files** covering household membership, education, learning assessments, possessions, housing and other topics. Depending on the file, a row describes a person, a household or an asset record. The project joins selected files using household and member identifiers and harmonises differences in question names and answer codes across survey waves.

**Data source:** [GSPS on Harvard Dataverse](https://doi.org/10.7910/DVN/E5QP0F).

### 2.2 Project Dataset at a Glance

| Item | Description |
|---|---|
| **Task** | Binary classification: predict school dropout at the following survey interview |
| **One analysis row** | One child aged 8–13, enrolled at the starting interview, with a classified schooling outcome at follow-up |
| **Training and cross-validation sample (N)** | 1,307 children: Wave 1 circumstances → Wave 2 outcomes |
| **Later-period sample (N)** | 1,395 children: Wave 2 circumstances → Wave 3 outcomes |
| **Potential predictors (P)** | 33 features describing the child, schooling, learning, family and living conditions |
| **Other columns** | Five identification/grouping/weight columns and one outcome, giving 39 columns per table |
| **Class distribution** | Training: 188 dropouts (14.4%); later period: 145 dropouts (10.4%) |
| **Project tables** | `train_w1_w2_raw.csv` and `test_w2_w3_raw.csv` in `data/processed/` |
| **Target (Y)** | `dropout`: 1 = classified as leaving school without completing basic education; 0 = still enrolled |

The predictors come from the **starting interview**; the following interview supplies the outcome. The outcome describes schooling status at follow-up, rather than the exact date a child left school.

### 2.3 Understanding the Columns

The **33 potential predictors** fall into five groups:

- **Child and location:** age, sex, region, urban/rural residence and relationship to the household head.
- **Schooling:** school type, grade, age relative to grade, weekly attendance and missed hours, holiday/no-class-week indicator, travel time, teacher absence, annual school spending, textbook access and school feeding.
- **Learning:** mathematics and English scores, with separate assessment-status fields distinguishing scored responses, blank sheets and absent assessment records.
- **Family:** parents’ education, whether each parent is alive or lives in the household, loss of a parent and household size.
- **Living conditions:** ownership of ten selected asset types, total durable-goods value, main lighting source, number of rooms and people per room.

The remaining columns serve different purposes:

- **`FPrimary` and `hhmid`:** identify the household and the member within it.
- **`district_id` and `eacode`:** identify geographic groups used to understand the sample and organise evaluation.
- **`hhweight3`:** retains the household sampling weight; it is not an ordinary predictor.
- **`dropout`:** records the outcome the model aims to predict.

See the [variable inventory](phase1_strategy/A2_variable_inventory.csv) for every column’s name, definition, statistical type and observed training values or range.

### 2.4 Important Interpretation Notes

**Sample inclusion.** The labelled tables retain children classified as still enrolled or as dropouts. Children who completed basic education or whose follow-up outcome cannot be established reliably are excluded. A missing follow-up record is **not automatically counted as dropout**.

**Missing information.** A blank can mean an unanswered question, a questionnaire skip, an unavailable assessment, an unsuccessful record match or a value rejected by a documented correction rule. It does not automatically mean zero or “no.” Likewise, a missing assessment score differs from a score of zero.

**Shared households and people.** Siblings share household information, and some children appear in both time transitions. The primary temporal evaluation therefore uses **731 children with no shared people or households** with training. A secondary evaluation uses **1,175 new people**, allowing shared households. All 1,395 later-period rows remain available for descriptive analysis.

**Derived fields and preprocessing.** The Wave 2 holiday indicator is an inferred no-class-week proxy, not confirmed holiday status. Files named `*_raw.csv` are already linked and harmonised project tables, before fitted preprocessing; the original survey files remain unchanged.

## 3. Task Type

**Binary Classification** (dropout = 1 vs. still enrolled = 0), with an imbalanced minority positive class (imbalance ratio 5.95 : 1 in training).

## 4. Repository Structure

```
AISD_Project/
├── .gitignore                 # excludes raw/processed data, virtual env, caches
├── requirements.txt           # pinned package versions for reproduction
├── README.md                  # this file
├── data/
│   ├── raw/                   # original GSPS files (not tracked; see Setup)
│   └── processed/             # cleaned, encoded, scaled feature dataset (not tracked)
├── notebooks/                 # 01_build_dataset (joins survey files), 02_phase1_audit (Phase 1 numbers and figures)
├── phase1_strategy/
│   ├── Phase1_Strategy_Report.pdf   # Phase 1 deliverable
│   ├── Phase1_Strategy_Report.tex   # LaTeX source of the report
│   └── *.csv                        # result tables behind every table in the report
├── phase2_implementation/
│   ├── notebooks/
│   │   └── pipeline_execution.ipynb # preprocessing, model evaluation and diagnostic figures
│   ├── decision_log.csv             # Phase 1 plan vs Phase 2 implementation
│   ├── Phase2_Final_Report.pdf      # Phase 2 deliverable
│   ├── Phase2_Final_Report.tex      # LaTeX source of the report
│   ├── final_validation.json        # integrated execution and reproducibility evidence
│   └── *.csv / *.json               # metrics, predictions, protocols and diagnostic evidence
├── src/
│   ├── __init__.py
│   ├── transformers.py        # custom scikit-learn transformers
│   ├── pipeline_builder.py    # ColumnTransformer and Pipeline definitions
│   └── *.py                   # tuning, calibration, interpretation and sensitivity analyses
├── tests/                     # preprocessing and evaluation regression tests
└── figures/                   # eight required preprocessing figures and added model diagnostics
```

`notebooks/` is an addition to the required structure: the GSPS is distributed as separate files per wave, so a dedicated linkage step (`notebooks/01_build_dataset.ipynb`) is needed before any preprocessing.

## 5. Setup & Reproduction

**Requirements:** Python 3.11, Windows/macOS/Linux.

1. Clone the repository:
```bash
git clone https://github.com/Emile-Lucky-Muhigira/AISD_Project.git
cd AISD_Project
```
2. Create and activate a virtual environment, then install dependencies:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
3. Download the dataset from https://doi.org/10.7910/DVN/E5QP0F and unzip it into `data/raw/`. You should then have three folders, `data/raw/Ghana_Panel_Survey/Data/Wave 1/`, `Wave 2/` and `Wave 3/` (all three are used). As a check, this file should exist: `data/raw/Ghana_Panel_Survey/Data/Wave 1/s1d.dta`.
4. Run the notebooks in order:
   - `notebooks/01_build_dataset.ipynb` builds the training and test tables in `data/processed/`, including separate `*_pre_correction.csv` snapshots before fixed value corrections. Unknown parent status remains unknown in the derived orphan indicator; 0 requires both parents known alive.
   - `notebooks/02_phase1_audit.ipynb` reproduces the Phase 1 tables and figures, reports missingness before and after fixed value corrections (`A3_baseline_missingness.csv`, `A3_missingness.csv`, `A3_missingness_summary.csv`), and saves the fold selection diagnostic (`C2_feature_selection_stability.csv`).
   - `phase2_implementation/notebooks/pipeline_execution.ipynb` runs preprocessing, model comparisons, nested tuning, calibration, subgroup and temporal evaluation, explanations and exploratory sensitivity analyses. It saves the eight required preprocessing figures plus added diagnostics to `figures/`, processed tables to `data/processed/`, and results and the decision log to `phase2_implementation/`. Select the project `.venv` as the notebook kernel after installing the pinned dependencies. The original 41-cell verified run took about 61 minutes on the development machine; runtime varies. The three appended robustness cells display saved evidence by default. Set `RECOMPUTE_ROBUSTNESS = True` in the appended extension cell to rerun the robustness, weighting and regional-selection experiments; these add substantial computation and were executed separately for the recorded extension.
5. Run `python -m unittest discover -s tests -v` to check preprocessing and evaluation behavior. Dated validation records identify the suite and execution scope for each run.
6. Note: some files use a legacy Windows text encoding and must be read with `encoding="latin1"`.

## 6. Comprehensive Benchmark Pipeline

The comprehensive benchmark preprocessing is one scikit-learn `Pipeline` built around a `ColumnTransformer` (`src/pipeline_builder.py`). It is fitted on the training children only (X_train, 2009/10) and then applied unchanged to the test children (X_test, 2013/14).

1. **Fixed rules (nothing learned):** recording-error corrections; 2013/14 money converted to 2009/10 prices (factor 1.62, World Bank consumer prices for Ghana).
2. **Row-wise steps:** blank missed hours are assumed zero when attendance was recorded (with a training-only median-fill sensitivity); 4 fixed design/family-context missing flags; mixed-distance grade KNN with k selected from 3, 5, 9, 15, 25 inside three district-grouped inner folds of each fit; 3 structural features removed (33 → 30). Numeric age/assets and categorical sex/urban/region use different distance components; region codes have no ordering.
3. **Column-wise steps:** gaps filled with mean / median / most common answer according to skew; extreme values capped at the log-IQR limit (no child deleted); money ranked 0–1 against training values; one-hot encoding of labels; `StandardScaler` for logistic regression and PCA only.
4. **Output:** 53 columns for XGBoost, 48 for logistic regression; 0 missing values; the 3 removed features can be rebuilt exactly from the kept ones.
5. **Validation:** 5-fold `StratifiedGroupKFold` inside training. Primary temporal evaluation uses 731 new-household children (76 dropouts, zero shared households/people); secondary uses 1,175 new people but permits 370 shared households. All 1,395 temporal rows are retained for descriptive analysis. Prior inspection of later-period covariates and outcomes is disclosed; this is retrospective evaluation, not a pristine confirmatory holdout. Masks use IDs only. Benchmark tuning uses grouped training folds; final compact-model selection uses the retrospective temporal comparison described below.

## 7. Project Status

### Local educator dashboard

Run `.\.venv\Scripts\python.exe -m src.dashboard`, or double-click `Start Dashboard.bat`, then open `http://127.0.0.1:8765`. Use `--port 8766` to choose another port. The dashboard requires the trusted local `data/processed/selected_model.joblib` artifact; reproduce it with `python -m src.phase3_readiness` if it is absent.

The dashboard provides CSV schema and value checks, explicit spending price basis, model scoring, a ranked top-20% review queue, per-child model contributions, saved educator notes and review statuses, search and filters, filtered CSV attachment export, downloadable synthetic examples, saved-cohort switching/deletion, and verified retrospective model results. A built-in synthetic cohort demonstrates the workflow without using survey children. Upload harmonized predictors using the downloadable template; preprocessing the original survey files remains a separate step. Missing age is rejected to enforce eligibility; other missing predictors use the fitted development medians.

Cohorts and notes persist locally in `data/processed/dashboard.sqlite3`, which is excluded from Git. Run the dashboard on the loopback interface only. It is a single-computer research prototype, without multi-user authentication or institutional access controls. Contributions explain associations relative to the fitted baseline, not intervention effects; median-filled values are marked. The 20% queue is a workload assumption, and independent validation remains necessary for operational use.

**Phase 1 (strategy): implemented and verified against the assignment requirements.** See [Phase 1 report](phase1_strategy/Phase1_Strategy_Report.pdf).

**Phase 2 (execution and diagnostics): the supplied preprocessing deliverables are implemented and verified; the additional model-evaluation requirements are substantially implemented, including the separately documented robustness and follow-up-weighting sensitivities below.** The comprehensive benchmark pipeline uses mixed-distance KNN, structural feature removals, log-IQR capping and grouped validation. Separate cleaning and feature experiments do not replace that pipeline or establish improved temporal performance.

### Phase 2: assignment requirements and evidence

This comparison uses pages 9–10 and the repository layout on page 2 of **Assignment 2: Data Preprocessing** (`Assignment 2 Data Preprocessing-1.pdf`). The supplied brief says “More details will follow”; this check does not assume that any later Phase 2 instructions have been supplied.

- **Executable notebook using `Pipeline` and `ColumnTransformer` — implemented and verified.** [pipeline_execution.ipynb](phase2_implementation/notebooks/pipeline_execution.ipynb) uses the modular code in `src/transformers.py` and `src/pipeline_builder.py`. The original 41 code cells executed in a fresh kernel, passing 83 tests and reproducing 88 result CSVs byte for byte. New experiments were executed separately, three appended evidence-display cells were checked in a fresh kernel, and that historical suite passed 100 tests. All 45 code cells passed a fresh-kernel run on 2 November 2026; final display cells load saved experimental evidence. See [current verification](phase2_implementation/full_notebook_validation.json), [experiment inventory](phase2_implementation/EXPERIMENT_EVIDENCE.md), [original validation](phase2_implementation/final_validation.json) and [extension validation](phase2_implementation/robustness_validation.json).
- **Strict training/test separation — implemented, with retrospective limits disclosed.** Training uses Wave 1→2 and temporal evaluation uses Wave 2→3. Learned transformations fit on training only and are refitted within district-grouped validation folds. The primary cohort contains 731 children with no shared people or households; the secondary contains 1,175 new people and allows shared households. Earlier inspection of later-period features/outcomes means this is not an untouched confirmatory holdout. See `phase1_strategy/C2_evaluation_protocol.json`.
- **All eight publication-quality diagnostics — implemented.** Each is saved in `figures/` at approximately 300 DPI, displayed in the execution notebook, and included in the final report:
  - **1.1:** missingness matrix across observations and features — `fig1_1_missingness_heatmap.png`.
  - **1.2:** class-balance bars with counts and percentages — `fig1_2_target_distribution.png`.
  - **2.1:** before/after boxplots for capped features, with learned limits — `fig2_1_outlier_boxplots.png`.
  - **3.1:** masked upper-triangle correlation heatmap, highlighting pairs at the declared absolute-correlation threshold of 0.85 — `fig3_1_correlation_matrix.png`.
  - **3.2:** redundant-feature scatterplots with fitted linear trendlines; the report explains rank correlation and the exact derived-feature identity — `fig3_2_collinear_scatterplots.png`.
  - **3.3:** horizontal feature-to-target mutual-information ranking — `fig3_3_target_importance.png`.
  - **4.1:** 2×2 Raw → Log → Min-Max → Standardized distribution grid — `fig4_1_transformation_grid.png`.
  - **5.1:** PCA bars plus cumulative-variance line and 90%/95% cutoffs — `fig5_1_pca_scree_plot.png`.
- **Strategy-versus-reality reflection report — implemented.** [Phase2_Final_Report.pdf](phase2_implementation/Phase2_Final_Report.pdf), with editable `.tex` source alongside it, contains the decision log, deviations and technical rationale. The [machine-readable decision log](phase2_implementation/decision_log.csv) has 33 entries. The report includes compact-model selection, temporal comparison, calibration, selected-model coefficients and benchmark SHAP figures, with the appendix and references each starting on a fresh page.
- **Final dimensions and feature-reduction verification — implemented and checked.** There are 1,307 training rows and 1,395 temporal rows; 33 original features become 30 retained features before encoding, then 53 XGBoost or 48 logistic-regression inputs, with no missing output values. `phase2_implementation/feature_reconstruction.csv` records 3,921 checks with zero differences. Exact reconstruction applies to the three structural removals; capping, ranking and imputation intentionally transform values, so the entire pipeline is not claimed to be lossless.

### Model evaluation: implemented work and remaining gaps

- **Preserved methodology:** mixed-distance grade KNN with training-only grouped selection of k, three justified structural removals, log-IQR capping, and district-grouped validation that keeps households together remain in place.
- **Attrition and family context:** compared observable and unobservable children and reported performance by parent co-residence. Unknown outcomes are not classified as non-dropout. Results describe children with observable follow-up; generalisation to children lost to follow-up remains uncertain. **A separate follow-up-weighted sensitivity is implemented**, with known completers treated as observed and grouped cross-fitted observation weights. Its missing-at-random, positivity and observation-model assumptions remain unverified.
- **Model comparison and tuning:** evaluated XGBoost as the primary benchmark alongside LightGBM, CatBoost, ElasticNet logistic regression, Random Forest and Extra Trees. Hyperparameter selection uses nested district-grouped training validation; benchmark tuning excludes later outcomes; final compact-specification choice uses retrospective temporal comparisons.
- **Calibration and intervention policy:** fitted sigmoid/isotonic calibration using training validation predictions and reported average precision (AP, used here as the PR-AUC summary), recall and precision at capacity, Brier score, calibration curves and confusion counts. The frozen temporal comparison uses training-fitted sigmoid mappings and a top-20% allocation, alongside random-allocation and demographic comparators.
- **Missingness and geographic sensitivity:** internal ablations compare models with and without missingness indicators, geography, or the region predictor. Their AP, recall, precision and uncalibrated Brier scores provide sensitivity evidence; they do not prove a survey-mode effect. **The robustness extension now includes calibrated comparisons and temporal no-geography evaluation**, using six families, identical folds and a separate protocol. Removing explicit flags does not remove every missingness signal.
- **Temporal and regional drift:** evaluated both later-period cohorts, regional and high-/low-risk-region performance, and changes in prevalence, missingness and calibration. Sparse groups are identified. Earlier inspection of later outcomes is disclosed, so this is retrospective evidence rather than untouched external confirmation.
- **Interpretability:** added global and local SHAP analyses, Extra Trees benchmark explanations and penalised logistic model-score odds ratios. These describe model associations, not causal effects. Extra Trees SHAP contributions reconstruct raw probability, not calibrated risk.

### Selected model and results

The selected specification is compact regularized logistic regression (`compact_no_region`), implemented in `src/phase3_readiness.py` and scored through `src/selected_model.py`. It uses 14 substantive inputs, median filling, standardization, `C=0.1`, no class weighting and a development-only sigmoid calibrator. Raw region IDs, explicit missingness flags and assessment-status categories are excluded; urban/rural residence remains. The fitted artifact is saved locally as `data/processed/selected_model.joblib` and is reproduced from repository code and local survey data.

A fixed split reserves 28 districts (258 children, 42 dropouts), leaving 108 development districts (1,049 children, 146 dropouts). Model coefficients and calibration use development children only. The saved artifact is the same fit used to obtain the reported scores; it is not refitted on reserved or temporal labels.

On the **primary household-disjoint cohort** of 731 children and 76 dropouts, the selected model flags 146 children: **30 TP, 116 FP, 46 FN, 539 TN**. Precision is **20.55%**, recall **39.47%**, F1 **27.03%**, AP **0.214**, and Brier score **0.0933**. The secondary person-disjoint cohort contains 1,175 children and 115 dropouts; at 235 alerts the selected model catches 37 (precision 15.74%, recall 32.17%, F1 21.14%).

The 17-input regional-context comparison catches 29 primary and 39 secondary dropouts. Development-fold mean AP favors that context specification (0.195 versus 0.177). Final project choice prioritizes the no-region specification's primary temporal results, simpler representation and less concentrated allocation. **This is retrospective model selection, not an untouched test or a claim of superiority on every cohort.** The selected model allocates 57 primary alerts to Regions 8 and 10, catching 21 dropouts elsewhere. Its primary district-bootstrap recall interval is approximately 25.0%-54.1%, conditional on fitted predictions and allocation; selection uncertainty is not included.

### Train and score

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.phase3_readiness
.\.venv\Scripts\python.exe -m src.selected_model --input data/processed/predictors.csv --output data/processed/risk_scores.csv --money-basis 2013_14
```

The scoring input must be a harmonized predictor table containing the 14 columns listed in `CORE`, plus unique `FPrimary`/`hhmid` identifiers, without `dropout`. Declare `2009_10` for already price-aligned spending or `2013_14` for nominal Wave 2 spending; the latter applies the fixed 174/107.5 (approximately 1.62) conversion to school spending. Other periods require a justified harmonization rule. The output contains child identifiers, calibrated risk and a cohort-level top-20% selection flag. The 20% capacity is a workload assumption, not a 50% probability threshold.

### Evidence and interpretation

- `selected_model.json`: selection basis, input hashes, fitted artifact hash and reproduction check.
- `selected_model_metrics.csv`: precision, recall, F1, confusion counts, AP, Brier and district-bootstrap intervals for the chosen model.
- `temporal_precision_recall_f1.csv`: six comprehensive benchmarks and both compact specifications.
- `selected_model_coefficients.csv`, `selected_model_calibration.csv`, `selected_model_capacity.csv`: selected-model interpretation and workload evidence.
- `phase3_readiness/`: aggregate results for both compact candidates, attrition scenarios and protocol. Child-level predictions and the partition manifest are generated locally and excluded from Git.
- `experiments/README.md`, `EXPERIMENT_EVIDENCE.md`: supporting explorations, including unsuccessful configurations.
- `REQUIREMENTS_EVIDENCE.md`: mapping to the supplied assignment requirements.

The notebook trains the selected model and displays its evidence. The comprehensive 45-code-cell execution and selected-model execution have separate validation records; running the compact experiment does not rerun every benchmark search.

### Limits and next validation

Run `python -m src.validation_readiness` to verify the compact specifications, district separation and chronological constraints against the local source tables. Aggregate evidence is saved in `phase2_implementation/phase3_readiness/readiness_audit.json` and `sample_requirements.csv`. The sample scenarios describe expected event yield under stated prevalence and follow-up assumptions; they are not formal power calculations.

An expanding-window fit can pool both labelled transitions (2,702 rows and 333 dropout events), but then needs Wave 4 or independent external outcomes for evaluation. The two transitions can contain repeated children and households, so these rows are not 2,702 independent children. The current 731-child primary cohort must not be reused to claim independent performance for that expanded fit. Reserving districts after earlier exploration also cannot create an untouched holdout. These requirements remain pending additional data; the existing selected-model results retain their retrospective scope.

All three waves are already used: Wave 1 predictors → Wave 2 outcomes for training, and Wave 2 predictors → Wave 3 outcomes for temporal evaluation. Adding labelled Wave 2→3 rows to training does not create an independent Wave 3 temporal test. Independent later or external outcomes are needed for expanding-window confirmation.

Reserved districts and temporal data were previously explored. Final compact-model choice uses temporal comparisons, so scores may be optimistic. There are only 76 primary temporal events. The 14-input model has 10.4 development events per input (intercept excluded); this is a descriptive complexity check, not a guarantee of stable estimation.

Attrition leaves 1,158 of 2,532 baseline outcomes unresolved. Worst-case baseline dropout bounds span 7.4%-53.2%; these are identification bounds, not estimates. Inverse-probability weighting does not resolve unmeasured selection. Median imputation may still encode missingness, and geographic information remains in substantive predictors. The project is a research prototype requiring independent validation and human assessment before operational use.

### Selected-model audit and evaluation walkthrough

Run `python -m src.selected_model_audit` in the full research environment to reproduce selected-model subgroup errors, matched-development comparators, calibration groups, input stress scenarios and a quantitative Little MCAR diagnostic. The selected model and the 20% policy remain fixed; new temporal comparisons are descriptive evidence, not a replacement-selection exercise. See `EVALUATION_WALKTHROUGH.md` for the rubric mapping, demo sequence, practical workload explanation and unresolved requirements.

The primary audit compares the saved model with fixed age/sex, background-only and regional-context fits using the same 1,049 development records. The selected and background-only specifications both catch 30 primary dropouts; this does not demonstrate incremental detection from attended hours, missed hours and teacher absence at this budget. Female recall is 47.5% and male recall 30.6%; rural recall is 40.9% and urban recall 30.0%. These descriptive slices retain the global alert allocation and do not establish group fairness or statistically reliable differences. Sparse groups are flagged and their bootstrap intervals suppressed.

Primary scores range from 0.1061 to 0.1674, with mean 0.1382 versus observed prevalence 0.1040. Equal-count calibration groups expose probability compression; ties are not split, and no later outcomes refit calibration. Wilson intervals are unclustered; separate district-bootstrap intervals remain conditional on predictions and allocation. Little's test is limited to seven quantitative predictors, with raw/log sensitivities, normal-model EM, an n/(n−1) covariance adjustment, convergence checks and a closed-form-reference unit test. Its nominal p-values are exploratory for skewed, clustered survey data and small missingness patterns; categorical variables are excluded and MAR/MNAR are not identified.

Aggregate outputs: `selected_model_subgroups.csv`, `selected_model_comparators.csv`, `selected_model_calibration_groups.csv`, `selected_model_probability_summary.csv`, `selected_model_stress.csv`, `missingness_diagnostics.json`, and `selected_model_audit.json` under `phase2_implementation/`, plus `figures/fig_selected_model_audit.png`. The report includes the generated audit section; `selected_model_metrics.csv` retains the headline precision 20.55%, recall 39.47%, F1 27.03%. New group analyses do not replace the original selection-scope disclosures.

For a minimal dashboard installation, create a new virtual environment and install `requirements-dashboard.txt`; full research reproduction uses `requirements.txt`. A clean Python 3.11 environment with the minimal requirements passed dependency checks, all dashboard HTTP/persistence/export tests and loading the saved selected model on 60 synthetic rows (12 alerts). The synthetic file is provided as `examples/synthetic_children.csv`, also downloadable from the UI. Model artifact generation still needs the source survey tables and full research environment. The minimal file pins direct runtime dependencies; installation resolves their transitive dependencies. Dated verification records distinguish this smoke test from a clean rebuild of every research notebook.

The authenticated Azure evaluation endpoint is live, Docker has been verified locally, and dated cloud timing/cost evidence is recorded in `phase2_implementation/evaluation_validation.json`. Independent unseen outcomes, larger effective event counts, unresolved attrition and validated intervention benefit remain data/research requirements. A new partition of previously explored data does not fulfill them.

Current verification: 150 automated tests pass. Live fictional scoring, CSV/processing-record downloads, HTTP-to-HTTPS redirection, anonymous rejection and review persistence after a portal-confirmed restart are verified. See `phase2_implementation/evaluation_validation.json` for dated execution scope; these checks do not rerun every research notebook.

### Guided data intake and processing transparency

The upload page inspects CSV headers, suggests deterministic aliases, and asks users to confirm field meanings, category codes, reference periods and units. Age must be mapped to an observed source column. If source IDs are unavailable, the app can generate upload-only record labels, with their origin documented. Optional absent predictors can be explicitly marked unavailable; all-column and high-missingness warnings appear before scoring. Names are suggestions only: the app does not infer semantic compatibility or learn a replacement model from an upload.

The review step shows missing-cell counts, fitted development medians, spending conversion, travel conversion and the planned 20% review allocation. Supported text labels are translated explicitly; numeric category codes are not guessed. Travel supports one-way/round-trip minutes or hours. Spending must be Ghana cedis at the declared 2009/10 or nominal 2013/14 basis. Other currencies, years, education classifications and asset inventories require justified harmonization outside the app.

Previewing does not persist a cohort. Confirmed scoring recomputes checks and rejects a stale preview digest. Only mapped inputs and processing provenance are saved; unmapped cell values are discarded. The cohort overview shows completeness and missingness, and child details distinguish harmonized observed answers from actual price-aligned/median-filled model inputs. The processing record is downloadable as JSON without child-level records. Existing cohort databases receive an additive metadata column; prior assessments and notes remain accessible.

Cloud deployment uses the authenticated `src.cloud:create_app()` entry point with one Gunicorn worker and a single instance. All authenticated users share this evaluation workspace; separate user workspaces are not implemented. The sidebar reflects hosted versus local storage. See `DEPLOYMENT.md` for setup and the verified double-quoted factory command. Build the upload package with `python -m src.package_deployment`; it writes `deployment/ElimuSentry.zip` inside the project folder and excludes survey tables, review databases and secrets. The fitted artifact remains local and is included only in the deployment archive. Standard packages and Docker builds exclude external survey demonstrations; the hosted demonstration uses fictional records scored by the Ghana-trained model.

The current regression suite passes 150 automated tests. The app is deployed on Azure; the research model and reported results remain based on the Ghana panel dataset.

### File-picker alternatives

The upload page supports dragging one CSV into the drop area, pasting CSV text, and loading the synthetic example directly without downloading or opening a Windows file picker. The optional native picker no longer requests a custom MIME filter; CSV extensions and size limits are checked after selection. All intake paths use the existing server-side schema checks. These alternatives avoid a hanging Windows Open dialog; they do not repair Edge or Windows shell components. Direct example loading and pasted CSV were verified in the browser; native operating-system drag-and-drop remains a manual acceptance check.

### ZIP dataset upload

Choose or drop a ZIP smaller than 25 MB. The app lists supported files and asks which file and table to inspect; it does not merge tables automatically. Selected files must remain below 25 MB uncompressed and extracted tables must pass the existing 10,000-row/schema checks. UTF-8 (including BOM), BOM-marked UTF-16 and Windows-1252 CSV text are decoded before validation.

Archive contents are read in memory without filesystem extraction. Limits include 200 archive entries, 100 MB total expanded size and a 200:1 selected-member compression ratio. Unsafe paths, duplicate names, symbolic links, encrypted files and malformed archives are rejected. Normal authentication, review-token and model-compatibility checks remain in place. ZIP support changes file intake only, not the model or validation claims.

### Additional dataset formats

The uploader accepts CSV, XLSX, XLS, SAV, DTA, PDF and DOCX directly, and supported files inside a ZIP. Choose a sheet/table, review the extracted sample, then confirm mappings and units. Excel uses first-row headers; formulas are not recalculated. SPSS/Stata retain numeric value codes for explicit mapping. PDF supports detected text tables only (no OCR); Word supports structured tables only. Narrative text, scanned pages, questionnaires and summary tables do not become individual child records automatically.

Limits remain 25 MB per file/selected archive member and 10,000 records. All input tables allow up to 1,000 columns; Excel/Word allow up to 50 sheets/tables, and PDF up to 20 pages/50 detected tables. Office ZIP expansion is bounded to 100 MB and 2,000 entries. SPSS parsing uses a private temporary file removed after reading. Other supported document readers use in-memory input. Compatibility and model-input safeguards still apply; accepting a format is not validation of its data for the Ghana model.

If source household or child IDs are unavailable, leave those mappings on **Generate upload-only record IDs**. The importer assigns deterministic labels from the upload content and row number, records their origin, and warns that household membership and identity across changed uploads remain unknown. Existing mapped IDs are preserved and validated. Age must still be mapped to observed completed years; it is never generated or imputed.

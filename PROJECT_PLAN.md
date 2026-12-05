# Phish-Net — Machine Learning Project Plan (Repository-aligned revision)

**Status:** Implementation in progress. Sections 13 through 16 mark verified tasks with **DONE**.

**Course:** Machine Learning (10672311)  
**Team:** 2 students  
**Application:** Streamlit web application  
**Dataset:** Malicious URLs Dataset (Kaggle), using the prepared 20,000-row balanced sample as the initial working dataset  
**Task:** Four-class URL classification: `benign`, `phishing`, `malware`, and `defacement`

> **Scope note:** This is an ML course project, not a full cybersecurity investigation platform. The model predicts the dataset's learned URL category. It does not prove that a site is safe, identify a specific exploit technique such as SQL injection or XSS, or replace security tools.

## 1. Project Goal and Scope

Build an interactive application that accepts a URL or a file containing URLs, extracts URL-based features, and predicts one of four classes. The project will demonstrate data exploration, preprocessing, training and comparison of five required ML algorithms, cross-validation, hyperparameter tuning, evaluation, model persistence, and deployment.

### In scope
- Predict a class for a manually entered URL.
- Extract URLs from CSV and text-based PDF files, then classify each extracted URL.
- Show the predicted class and model confidence/probabilities where supported.
- Explore the dataset, compare models, display evaluation plots and feature importance.
- Save trained pipelines and load them in the app without retraining.

### Out of scope
- Claiming that a prediction is a definitive security verdict.
- Detecting a specific exploit technique (e.g., SQL injection, XSS, RCE) unless a separately validated dataset with those labels is adopted.
- Fetching or executing target webpages, crawling, or live malware analysis.
- OCR for image-only/scanned PDFs in the core version.

## 2. Dataset and Sampling

- Source: Kaggle Malicious URLs Dataset, with raw columns `url` and `type`.
- Classes: `benign`, `phishing`, `malware`, `defacement`.
- Initial working sample: 20,000 rows, 5,000 per class, selected reproducibly after auditing and deduplication.
- Preserve the cleaned full dataset separately; do not hard-code the project to 20,000 rows.
- Keep the original source file unchanged. Store the cleaned data and sample as separate artifacts.
- Document the sampling seed, cleaning rules, excluded records, class counts, and any label conflicts.

**Important evaluation caveat:** A balanced sample changes the real-world class proportions. Report that clearly. Use stratified splitting so each class is represented in train and test. Do not interpret accuracy on the balanced sample as real-world prevalence or deployment performance. If time permits, include a separate evaluation on a larger naturally distributed holdout sample as a supplementary experiment; do not replace the required test protocol.

## 3. Data Audit, Cleaning, and EDA

### Audit and cleaning
1. Verify columns, data types, row count, labels, and empty values.
2. Normalize URL strings conservatively (e.g., trim surrounding whitespace); do not silently rewrite meaningful URL content.
3. Identify exact duplicate URLs and conflicting labels. Remove duplicates according to a documented rule; quarantine conflicting-label URLs for review rather than guessing their class.
4. Check malformed or empty URLs and record exclusions with reasons.
5. Keep a reproducible cleaning script; do not perform undocumented manual edits.

### EDA outputs
- Dataset shape, column descriptions, label counts and proportions.
- Missing values, duplicates, conflicting labels, malformed URL counts.
- URL length and selected character/structure distributions by class.
- Correlation/association review for engineered numeric features.
- At least three concise observations for the report.

## 4. Feature Engineering

Create one reusable module, `src/feature_extractor.py`, that derives features from a URL string. The same function must be used during training and in the application.

Candidate features (final list is confirmed after EDA and tests):
- URL, hostname, path, and query lengths.
- Counts/ratios of digits and selected characters (dots, hyphens, slashes, `@`, `?`, `=`, `%`, etc.).
- Presence of an IP address, punycode, and non-standard port. Exclude explicit-scheme and HTTPS indicators from the initial feature set pending a source-bias investigation. Compute structural features from a consistently parsed scheme-independent representation. Preserve original URL strings for display and audit.
- Subdomain count, path depth, and selected suspicious-token counts.
- Optional categorical TLD feature, if it is consistently parsed and improves validation results.

**Observed sample warning:** In the supplied balanced 20,000-row CSV, the share of URLs starting with HTTP(S) is benign 7.92%, phishing 25.88%, malware 95.08%, and defacement 100%. This is a potential dataset-source/format artifact, not proof of leakage. Examine length and punctuation features for the same effect. Freeze decisions using training-only exploration/validation; add a domain-overlap audit and, if feasible, a supplementary domain-grouped evaluation. Keep the mandated stratified 70/30 protocol as the main result.

Rules:
- Use descriptive feature names; do not use vague names such as `np`, `na`, or `x1`.
- Publish an ordered `FEATURE_COLUMNS` constant and keep the order stable.
- Handle missing scheme, empty input, malformed strings, Unicode, and unusual characters without crashing.
- Do not use external webpage content or online reputation lookups as features.
- Test feature extraction on representative valid, malformed, short, long, and scheme-less URLs.
- Avoid target leakage and features that directly encode the label or dataset source.

## 5. Preprocessing and Data Split

- Define `X` from engineered features and `y` from `type`.
- Use a fixed, stratified 70% training / 30% test split with `random_state=42`.
- Fit imputers, encoders, scalers, and all learned preprocessing on training data only.
- Put preprocessing and estimator together in a scikit-learn `Pipeline` (use `ColumnTransformer` if numeric and categorical columns are both retained).
- Normalize numeric features with StandardScaler inside the training-only pipelines (including the required numeric normalization); encode categorical features if retained, with unknown-category handling. Explain if any model-specific preprocessing differs.
- Keep the test set untouched until final evaluation.

## 6. Required Models and Experiment Protocol

Train and compare all five models required by the assignment:
1. Naive Bayes (`GaussianNB`, if features are dense numeric; justify the variant)
2. Decision Tree (`DecisionTreeClassifier`)
3. Random Forest (`RandomForestClassifier`)
4. XGBoost (`XGBClassifier`)
5. Support Vector Machine (`SVC`)

For every model:
1. Establish a baseline using 5-fold `StratifiedKFold` cross-validation on the 70% training split.
2. Report mean and standard deviation of accuracy and F1-score.
3. Tune hyperparameters using `GridSearchCV` or `RandomizedSearchCV` with the same training-only 5-fold stratified CV. Keep search spaces modest and record the best parameters and score.
4. Select the best model using mean tuned cross-validation macro-F1—not the test set. Use accuracy as a secondary descriptive metric. Preserve baseline and tuned CV results separately.
5. Evaluate each tuned model once on the 30% test set.

Report accuracy, precision, recall, F1-score, confusion matrix, and ROC curve/AUC. For four classes, use a documented multiclass approach (e.g., one-vs-rest ROC/AUC) and report macro and weighted F1; include per-class results. Explain the selected model briefly and transparently.

## 7. Feature Importance

- Show feature importance for the selected best model.
- Use built-in importance for supported tree models; otherwise use permutation importance on a clearly identified evaluation subset.
- Display readable feature names and briefly explain the top features.
- Treat importance as model-specific association, not proof of causation or security meaning.

## 8. Application Requirements (Streamlit)

### Page 1 — Dataset & EDA
- Load the project's default dataset or allow a CSV upload for exploration.
- Validate required columns and show a clear message for incompatible files.
- Display shape, preview, class distribution, and key charts.

### Page 2 — Model Comparison
- Load saved model pipelines; do not retrain automatically when the app starts. Model selection and loading satisfy the assignment’s train-or-load requirement. An uploaded EDA dataset does not silently replace the training data or change saved evaluation results.
- Show cross-validation and test metrics side by side.
- Show confusion matrix and multiclass ROC/AUC plots.
- Allow selection among the five saved models.

### Page 3 — Feature Importance
- Display the best model's ranked features with brief descriptions.

### Page 4 — Prediction / File Scanner
- **Single URL:** accept a URL, extract features, predict the class, and display class probabilities when available.
- **Manual feature input:** provide a separate advanced form for entering the final engineered feature values directly, as the assignment explicitly asks for feature-value input. Use the same fitted preprocessing pipeline and validate values.
- Select a saved model (default: CV-selected best). Label probabilities as model estimates, not guarantees of safety.
- **CSV:** let the user choose or detect a URL column; validate it and report rows with no extractable URL.
- **PDF:** extract URLs from selectable text and hyperlink annotations using a suitable PDF library. Clearly state that image-only PDFs/OCR are unsupported in the core version.
- Classify each extracted URL independently using the same feature extractor and saved pipeline.
- Show a results table with source location/row where available, extracted URL, predicted class, and confidence if supported; provide a downloadable results CSV.
- Handle file size, unsupported format, empty files, and extraction errors gracefully.

## 9. Model Saving, Reproducibility, and Deployment

- Save complete fitted preprocessing-plus-model pipelines with `joblib` in `artifacts/models/`. Load only trusted project-produced artifacts, never uploaded pickle/joblib files.
- Save metrics, class names, feature column order, random seeds, and best parameters in a machine-readable summary.
- Preserve `pyproject.toml`, `uv.lock`, and `.python-version`. Use uv as the single dependency source of truth; export a synchronized `requirements.txt` for the mandatory submission (`uv export --format requirements-txt --no-hashes --no-dev --no-emit-project --output-file requirements.txt`). Verify the export in a clean environment. Streamlit Community Cloud prioritizes `uv.lock` over `requirements.txt` when both are in the same directory. Match the deployed Python version to the verified local version. Reference: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- Keep training code separate from application code; app startup must load artifacts, not retrain.
- Deploy using Streamlit Community Cloud or another instructor-approved platform and test the deployed app.
- Include setup, dataset provenance, limitations, and deployment link in `README.md`.

## 10. Required Libraries

Use these project-selected libraries directly and declare them in `pyproject.toml`; export compatible locked versions to `requirements.txt`. The assignment specifies algorithms and deliverables, not a mandatory list of Python packages:

- `pandas` — loading, cleaning, sampling, and tabular results.
- `numpy` — numerical operations.
- `scikit-learn` — splitting, preprocessing, pipelines, five-model workflow where applicable, cross-validation, tuning, metrics, and permutation importance.
- `xgboost` — XGBoost classifier.
- `matplotlib` and `seaborn` — EDA and evaluation visualizations.
- `joblib` — save and load fitted pipelines.
- `streamlit` — web application.
- `PyMuPDF` (`fitz`) — extract text and link annotations from PDFs.

Use Python standard-library modules such as `urllib.parse`, `ipaddress`, `re`, `pathlib`, and `csv` where appropriate. Do not add extra libraries without a clear need; document any addition and update the uv lock and requirements export.

## 11. Code Quality Instructions for Any AI Coding Agent

> **AI coding-agent instruction:** Write clean, simple, readable, modular, and maintainable code. Prefer small functions with descriptive names, clear type hints where useful, docstrings for public functions, and comments only when they explain a non-obvious decision. Avoid duplicated logic, unnecessary abstractions, global mutable state, and hard-coded dataset sizes or file paths.
>
> Make the pipeline configurable so changing from the 20,000-row sample to the full cleaned dataset requires changing a configuration value or command-line argument—not rewriting code. Support explicit input path and sample/full modes. Full-data training is not guaranteed to fit the same resource budget: benchmark SVC and tuning, use configurable search budgets and worker counts, and report any limits transparently; do not silently substitute an algorithm or train on less data. Use integer label mapping for XGBoost if needed and persist the class mapping consistently for all metrics and prediction. Do not assume a fixed number of rows, fixed class counts, or a fixed input filename. Derive labels and class counts from the loaded data and validate the expected schema.
>
> Use only the libraries listed in this plan/`pyproject.toml` unless an additional dependency is justified and approved. Build preprocessing and model training with scikit-learn Pipelines to prevent leakage. Keep feature extraction identical for training and inference. Add tests for feature extraction, schema validation, preprocessing, and file URL extraction. Handle errors with useful user-facing messages; never silently discard data. Do not fabricate metrics or claim tests passed unless they were actually run. Explain any assumptions and summarize changed files and verification steps.

## 12. Repository Structure

```text
Phish-Net/
├── .devcontainer/                 # existing; retain
├── .github/                       # existing; inspect before editing
├── .gitignore                     # existing; extend as necessary
├── .python-version                # existing
├── LICENSE                        # existing
├── README.md                      # existing; update
├── pyproject.toml                 # existing; dependency declarations
├── uv.lock                        # existing; generated lock
├── streamlit_app.py               # existing; entrypoint/navigation
├── requirements.txt               # generated submission export
├── AGENTS.md                      # implementation rules
├── PROJECT_PLAN.md                # this approved plan
├── pages/                         # Streamlit views only
│   ├── 1_Dataset.py
│   ├── 2_Model_Comparison.py
│   ├── 3_Feature_Importance.py
│   └── 4_Prediction.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_prep.py
│   ├── feature_extractor.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── file_extractor.py
├── data/
│   ├── README.md
│   ├── raw/                       # local only by default
│   └── processed/                 # local; publish only necessary demo data
├── artifacts/
│   ├── models/
│   └── results/                   # metrics, feature schema, plots
├── notebooks/
│   └── eda.ipynb
├── tests/
└── report/
```

Create directories only when their first useful file is implemented. Keep the `src` layout flat initially, with no unnecessary nested packages. Use `python -m src.train` (via `uv run`) for training. Use `uv run streamlit run streamlit_app.py` locally. Keep raw URL strings as inert text, never fetch or execute target URLs, and avoid turning them into clickable links. Review data redistribution rights and artifact sizes before committing data/models; the deployed app must still have access to its necessary trusted artifacts and demo dataset. Avoid committing uploaded user files, secrets, caches, or virtual environments.

**Before parallel work:** inspect the existing README, pyproject, Python version, Streamlit entrypoint and GitHub workflows; run the unmodified app; create branches from the existing main branch; agree on the shared prediction interface and artifact manifest. Person A owns model/data files; Person B owns Streamlit views and file extraction. Coordinate edits to shared dependencies/configuration and merge through reviewed pull requests.

## 13. Fair Work Distribution (by effort and responsibility)

The work is divided by complexity and dependencies, not by assigning the same number of tasks. Person A owns the data/ML pipeline, which has the heavier technical and experimental workload. Person B owns EDA, file-scanning/app UX, and deployment, which has more integration and presentation work. Both share decisions, testing, and final explanation.

### Person A — Data and ML Pipeline (heavier implementation load)
- Audit the source and processed datasets; implement reproducible cleaning and sampling. **DONE** [Preparation script](src/data_prep.py) and [tests](tests/test_data_prep.py).
- Implement and test the shared URL feature extractor with clear feature names.
- Build the train/test split and leakage-safe preprocessing pipeline.
- Train all five required models, run baseline CV and hyperparameter tuning.
- Produce final metrics, confusion matrices, multiclass ROC/AUC, and feature importance.
- Save model pipelines and machine-readable metrics.
- Explain the data and modeling decisions in the report and presentation.

### Person B — EDA, Application, File Scanner, and Delivery
- Perform EDA and prepare class balance and feature-distribution charts; document findings. **DONE** [Executed notebook](notebooks/eda.ipynb) and [charts](notebooks/figures/sample_distributions.png).
- Build Streamlit pages for dataset exploration, model comparison, feature importance, and prediction.
- Implement CSV/PDF URL extraction and results display/download, using the shared extractor/model interface.
- Integrate saved artifacts, handle user input/errors, and deploy the app.
- Prepare README, screenshots, presentation/demo, and video draft.
- Explain app behavior, file extraction limits, and deployment in the report/presentation.

### Shared work and balancing checkpoints
- **Together:** agree on the feature schema, class names, artifact filenames, and function interfaces before parallel coding.
- **Together:** review the cleaned data and EDA conclusions; approve the final feature list.
- **Together:** test integration (training artifact → app prediction), review results, and rehearse the presentation.
- If Person A's tuning workload becomes excessive, Person B helps run documented experiments or prepare result tables after the app's core integration is complete. If app/deployment work expands, Person A helps with testing and integration.
- Each student must understand and be able to explain the full pipeline, not only their assigned files.

## 14. Milestones and Completion Criteria

1. **Scope and data confirmed:** schema, classes, sample method, and limitations documented. **DONE**
2. **Data audit/EDA complete:** cleaning is reproducible; counts and charts are saved. **DONE**
3. **Feature extractor complete:** stable ordered features; tests pass on normal and edge-case URLs.
4. **ML experiments complete:** five models, baseline CV, tuning, and recorded best parameters.
5. **Evaluation complete:** final test metrics and plots produced once using the held-out test set.
6. **Application integrated:** URL, CSV, and text-based PDF flows work with saved models.
7. **Deployment and deliverables complete:** live app tested; README, report, slides, screenshots, and video ready.

## 15. Deliverables Checklist

- [x] GitHub source repository with README and `requirements.txt`. **DONE**
- [x] Reproducible data-cleaning and sampling code; data provenance and audit notes. **DONE**
- [x] EDA notebook/plots and short findings. **DONE**
- [ ] Feature extractor with descriptive names and tests.
- [ ] Five model pipelines, CV/tuning records, and final test results.
- [ ] Comparison table, confusion matrices, multiclass ROC/AUC, and feature importance.
- [ ] Streamlit app supporting URL input, manual feature-value input, and CSV/PDF URL scanning.
- [ ] Saved models loaded without retraining.
- [ ] PDF report covering data, preprocessing, split, CV, tuning, test metrics, and limitations.
- [ ] PowerPoint covering problem, objective, solution, results, and short demo.
- [ ] Application screenshots, short presentation video, and deployed link.

## 16. Suggested Timeline (7 working days; adjust to course deadline)

| Day | Main outcome | Person A | Person B | Shared checkpoint |
|---|---|---|---|---|
| 1 | Scope and repository | Verify data/schema, configure reproducible cleaning **DONE** | Inspect and run existing app; configure dependencies; preserve starter files **DONE** | Agree interfaces, class names, and feature plan |
| 2 | Data audit + EDA | Cleaning and sample script **DONE** | EDA notebook and charts **DONE** | Review counts, exclusions, and observations |
| 3 | Features + split | Feature extractor and tests; split/preprocessing pipeline | App input flow and file extraction prototype | Test shared feature schema |
| 4 | Baseline models | Train five baselines and CV | Dataset/model-results UI | Confirm metrics format and artifact contract |
| 5 | Tuning + integration | Tune models and record best parameters | Integrate saved pipelines; prediction (including manual feature form) and file results | End-to-end smoke test |
| 6 | Evaluation + deployment | Final test metrics, plots, feature importance | Deployment, README, screenshots | Review results and limitations |
| 7 | Final deliverables | Report ML sections and reproducibility check | Slides/video/demo and app check | Rehearse and verify submission checklist |

**Schedule rule:** Do not use the held-out test set to select features or tune models. Keep a short buffer for dependency/deployment issues. If time is limited, prioritize correct evaluation and a stable working app over optional visual polish.

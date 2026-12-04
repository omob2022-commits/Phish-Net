# Phish-Net development

Follow PROJECT_PLAN.md for course requirements and team responsibilities. Keep Streamlit views thin and shared logic in small, descriptive functions in src/. Use the libraries declared in pyproject.toml. Update uv.lock and regenerate requirements.txt together.

Treat URLs as inert text. Use one ordered feature schema and the same extractor for training and prediction. Accept configurable dataset paths and sample or full mode. Keep original input files intact and record exclusions.

Use a stratified 70/30 split with seed 42. Fit preprocessing within each training fold. Tune all five required models with five-fold stratified cross-validation. Select by tuned CV macro-F1 and evaluate each tuned model once on the held-out test set. Record class order, parameters and results with the fitted pipelines.

Test schema validation, preprocessing, URL features and file extraction. Report commands actually run and their results. Load only trusted project models. Keep uploaded files and secrets out of version control.

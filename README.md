# Phish-Net

Phish-Net is a university machine learning project for four-class URL classification. The current app is the initial Streamlit template.

## Local setup

Install Python 3.14 and uv, then run the following commands from the repository root.

```console
uv sync --locked
uv run --locked streamlit run streamlit_app.py
```

The initial experiments use the balanced 20,000-row CSV in `data/processed/`. See [data/README.md](data/README.md) for file paths, class counts and checksums. The [project plan](PROJECT_PLAN.md) describes the training protocol and application requirements.

After changing dependencies, regenerate the submission file with:

```console
uv export --locked --format requirements-txt --no-hashes --no-dev --no-emit-project --output-file requirements.txt
```

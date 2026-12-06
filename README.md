# Phish-Net

Phish-Net is a university machine learning project for four-class URL classification. It provides a two-tab Streamlit interface for URL/file extraction and dataset exploration.

## Deployment

Live app: https://appapppy-fuemtajyxnwj3moq95qk73.streamlit.app/

The instructor-accessible deployment uses a private app sign-in gate. The deployment password is managed only in Streamlit Community Cloud secrets and is not stored in this repository.

## Local setup

Install Python 3.14 and uv, then run the following commands from the repository root.

```console
uv sync --locked
uv run --locked streamlit run streamlit_app.py
```

Set a deployment password in Streamlit secrets:

```toml
[auth]
password = "replace-with-a-private-password"
```

Or set `PHISH_NET_PASSWORD` in the hosting environment. Do not commit secrets or uploaded files.

The initial experiments use the balanced 20,000-row CSV in `data/processed/`. See [data/README.md](data/README.md) for file paths, class counts and checksums. The [project plan](PROJECT_PLAN.md) describes the training protocol and application requirements.

Rebuild the ordered feature CSV and final model artifacts with:

```console
uv run --locked python -m src.feature_extractor
uv run --locked python -m src.train
```

After changing dependencies, regenerate the submission file with:

```console
uv export --locked --format requirements-txt --no-hashes --no-dev --no-emit-project --output-file requirements.txt
```

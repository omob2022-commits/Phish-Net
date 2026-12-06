from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.feature_extractor import FEATURE_COLUMNS, extract_features
from src.file_extractor import extract_urls_from_csv, extract_urls_from_pdf, extract_urls_from_text
from src.model_runtime import load_model, load_results, predict_manual, predict_url


SAMPLE_PATH = Path("data/processed/malicious_urls_balanced_20k.csv")
PROJECT_ROOT = Path(__file__).resolve().parent


def configured_password() -> str | None:
    password = os.getenv("PHISH_NET_PASSWORD")
    if password:
        return password
    try:
        return st.secrets["auth"]["password"]
    except (KeyError, StreamlitSecretNotFoundError):
        return None


def require_sign_in() -> bool:
    password = configured_password()
    if password is None:
        st.caption("Development mode: configure `PHISH_NET_PASSWORD` or `[auth] password` for deployment.")
        return True
    if st.session_state.get("signed_in"):
        return True

    st.title("Phish-Net")
    with st.form("sign-in"):
        username = st.text_input("Username")
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if username and entered == password:
            st.session_state["signed_in"] = True
            st.rerun()
        st.error("Incorrect username or password.")
    return False


def prediction_view() -> None:
    st.subheader("Predict")
    try:
        results = load_results(PROJECT_ROOT)
        model_names = [row["model"] for row in results["models"]]
        winner = results["selected_model"]
        model_name = st.selectbox(
            "Saved model",
            model_names,
            index=model_names.index(winner),
        )
        load_model(PROJECT_ROOT, model_name)
    except (FileNotFoundError, ValueError, KeyError) as error:
        st.error(f"Trusted model artifacts unavailable: {error}")
        return

    def show_file_predictions(items):
        records = []
        for item in items:
            try:
                predicted, probabilities = predict_url(
                    PROJECT_ROOT,
                    model_name,
                    item.url,
                )
                records.append({
                    "url": item.url,
                    "source": item.source,
                    "predicted_class": predicted,
                    **{
                        f"probability_{name}": score
                        for name, score in probabilities.items()
                    },
                })
            except (ValueError, RuntimeError) as error:
                records.append({
                    "url": item.url,
                    "source": item.source,
                    "predicted_class": f"Error: {error}",
                })
        st.dataframe(pd.DataFrame(records), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        url = st.text_input("URL")
        if url:
            row = extract_features(url)
            predicted, probabilities = predict_url(PROJECT_ROOT, model_name, url)
            st.success(f"Predicted class: **{predicted}**")
            if probabilities:
                st.bar_chart(
                    pd.Series(probabilities, name="probability").sort_values()
                )
            st.write("Extracted features")
            st.dataframe(pd.DataFrame([row])[list(FEATURE_COLUMNS)])

    with col2:
        uploaded = st.file_uploader("Upload a CSV or text-based PDF", type=["csv", "pdf", "txt"])
        if uploaded is not None:
            content = uploaded.getvalue()
            extracted = []
            if uploaded.type == "text/plain" or uploaded.name.lower().endswith(".txt"):
                try:
                    extracted = extract_urls_from_text(content.decode("utf-8-sig"))
                except UnicodeDecodeError:
                    st.error("The text file could not be decoded as UTF-8.")
            elif uploaded.name.lower().endswith(".csv"):
                try:
                    text = content.decode("utf-8-sig")
                    columns = pd.read_csv(pd.io.common.StringIO(text)).columns.tolist()
                    column = st.selectbox("CSV URL column", columns)
                    _, extracted = extract_urls_from_csv(content, column)
                except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
                    st.error(str(error))
            else:
                try:
                    extracted = extract_urls_from_pdf(content)
                except (ValueError, RuntimeError) as error:
                    st.error(str(error))

            if extracted:
                st.success(f"Extracted {len(extracted)} URL(s).")
                st.dataframe(
                    pd.DataFrame({"url": [item.url for item in extracted],
                                  "source": [item.source for item in extracted]}),
                    use_container_width=True,
                )
                show_file_predictions(extracted)
            elif uploaded is not None:
                st.warning("No usable URLs were found in the uploaded file.")

    with st.expander("Manual feature values"):
        values = {
            column: st.number_input(column, value=0.0, key=f"feature-{column}")
            for column in FEATURE_COLUMNS
        }
        if st.button("Predict from manual features"):
            predicted, probabilities = predict_manual(
                PROJECT_ROOT,
                model_name,
                values,
            )
            st.success(f"Predicted class: **{predicted}**")
            st.dataframe(pd.DataFrame([probabilities]))


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def data_view() -> None:
    st.subheader("Data and results")
    source = st.radio("Dataset", ["Sample", "Upload labeled CSV"], horizontal=True)
    if source == "Sample":
        frame = load_data(str(SAMPLE_PATH))
    else:
        uploaded = st.file_uploader("Labeled URL CSV", type=["csv"], key="labeled-csv")
        if uploaded is None:
            st.info("Upload a CSV with `url` and `type` columns.")
            return
        try:
            frame = pd.read_csv(uploaded)
        except pd.errors.ParserError as error:
            st.error(f"The CSV could not be read: {error}")
            return
        missing = {"url", "type"} - set(frame.columns)
        if missing:
            st.error("Missing required column(s): " + ", ".join(sorted(missing)))
            return

    st.write(f"{len(frame):,} rows")
    st.dataframe(frame.head(20), use_container_width=True)
    if "type" in frame.columns:
        counts = frame["type"].value_counts()
        fig, axis = plt.subplots()
        counts.plot(kind="bar", ax=axis)
        axis.set_xlabel("Class")
        axis.set_ylabel("Rows")
        st.pyplot(fig)
        st.dataframe(counts.rename("count"))

    try:
        saved = load_results(PROJECT_ROOT)
    except (FileNotFoundError, ValueError, KeyError) as error:
        st.error(f"Saved results unavailable: {error}")
        return

    st.subheader("Saved model results")
    comparison = []
    for row in saved["models"]:
        comparison.append({
            "Model": row["model"],
            "CV accuracy": row["cv_accuracy_mean"],
            "CV macro-F1": row["cv_macro_f1_mean"],
            "Test accuracy": row["test"]["accuracy"],
            "Test precision": row["test"]["precision_macro"],
            "Test recall": row["test"]["test_recall_macro"]
            if "test_recall_macro" in row["test"]
            else row["test"]["recall_macro"],
            "Test macro-F1": row["test"]["f1_macro"],
            "Test ROC-AUC": row["test"]["roc_auc_ovr_macro"],
        })
    st.dataframe(
        pd.DataFrame(comparison).set_index("Model").style.format("{:.4f}"),
        use_container_width=True,
    )

    model_name = st.selectbox(
        "Confusion matrix",
        [row["model"] for row in saved["models"]],
        index=[row["model"] for row in saved["models"]].index(saved["selected_model"]),
    )
    selected = next(row for row in saved["models"] if row["model"] == model_name)
    matrix = np.asarray(selected["test"]["confusion_matrix"])
    fig, axis = plt.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(saved["class_order"])))
    axis.set_yticks(range(len(saved["class_order"])))
    axis.set_xticklabels(saved["class_order"], rotation=45, ha="right")
    axis.set_yticklabels(saved["class_order"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(column_index, row_index, str(matrix[row_index, column_index]),
                      ha="center", va="center")
    fig.colorbar(image, ax=axis)
    st.pyplot(fig)

    st.subheader("Winner feature importance")
    importance = saved["winner_feature_importance"]
    importance_frame = pd.DataFrame({
        "feature": list(importance),
        "importance": list(importance.values()),
    }).sort_values("importance", ascending=True)
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(importance_frame["feature"], importance_frame["importance"])
    axis.set_xlabel("Importance")
    st.pyplot(fig)


st.set_page_config(page_title="Phish-Net", page_icon="🛡️", layout="wide")
if not require_sign_in():
    st.stop()

st.title("🛡️ Phish-Net")
predict_tab, data_tab = st.tabs(["Predict", "Data and results"])
with predict_tab:
    prediction_view()
with data_tab:
    data_view()

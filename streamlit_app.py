from pathlib import Path
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.feature_extractor import FEATURE_COLUMNS, extract_features
from src.file_extractor import extract_urls_from_csv, extract_urls_from_pdf, extract_urls_from_text


SAMPLE_PATH = Path("data/processed/malicious_urls_balanced_20k.csv")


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
    st.info("Model prediction will be enabled after the trusted saved pipelines are published.")

    col1, col2 = st.columns(2)
    with col1:
        url = st.text_input("URL")
        if url:
            row = extract_features(url)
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
            elif uploaded is not None:
                st.warning("No usable URLs were found in the uploaded file.")

    with st.expander("Manual feature values"):
        values = {}
        for column in FEATURE_COLUMNS:
            values[column] = st.number_input(column, value=0.0, key=f"feature-{column}")
        st.dataframe(pd.DataFrame([values])[list(FEATURE_COLUMNS)])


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

    st.info("Saved CV/test results and confusion matrices will appear when A publishes them.")


st.set_page_config(page_title="Phish-Net", page_icon="🛡️", layout="wide")
if not require_sign_in():
    st.stop()

st.title("🛡️ Phish-Net")
predict_tab, data_tab = st.tabs(["Predict", "Data and results"])
with predict_tab:
    prediction_view()
with data_tab:
    data_view()

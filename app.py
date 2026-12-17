from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

st.set_page_config(page_title="Wafer Inspection Analytics", page_icon="🔬", layout="wide")
DEFAULT_FILE = Path(__file__).with_name("Wafer_Inspection_Data_New_With_Defects_Parameters.xlsx")
NUMERIC_DEFECTS = [
    "surfacedefect_length", "surfacedefect_width", "surfacedefect_affectedarea",
    "breakage_length", "breakage_maxdepth", "breakage_brokensurface",
]

@st.cache_data(show_spinner="Reading workbook…")
def load_data(file_bytes: bytes | None, file_name: str) -> pd.DataFrame:
    if file_bytes is not None:
        return pd.read_excel(file_bytes)
    return pd.read_excel(file_name)


def normalize_label(value: Any) -> str:
    return str(value).strip().upper()


def unique_by_wafer(data: pd.DataFrame, wafer_col: str) -> pd.DataFrame:
    """Keep one record per wafer for wafer-level counts and classifications."""
    return data.drop_duplicates(subset=[wafer_col], keep="first").copy()


def summarize_confusion(wafer_data: pd.DataFrame, truth_col: str, decision_col: str,
                        good_label: str, bad_label: str, accept_label: str,
                        reject_label: str) -> tuple[pd.DataFrame, dict[str, int]]:
    d = wafer_data.copy()
    truth = d[truth_col].map(normalize_label)
    decision = d[decision_col].map(normalize_label)
    good, bad = normalize_label(good_label), normalize_label(bad_label)
    accept, reject = normalize_label(accept_label), normalize_label(reject_label)
    good_rejected = int(((truth == good) & (decision == reject)).sum())
    bad_accepted = int(((truth == bad) & (decision == accept)).sum())
    valid = truth.isin([good, bad]) & decision.isin([accept, reject])
    matrix = pd.crosstab(truth[valid], decision[valid]).reindex(
        index=[good, bad], columns=[accept, reject], fill_value=0
    )
    total = int(valid.sum())
    tn = int(((truth == good) & (decision == accept) & valid).sum())
    tp = int(((truth == bad) & (decision == reject) & valid).sum())
    accuracy = (tn + tp) / total if total else np.nan
    return matrix, {"good_rejected": good_rejected, "bad_accepted": bad_accepted,
                    "valid": total, "accuracy": accuracy}


def wafer_feature_table(data: pd.DataFrame, wafer_col: str, label_col: str | None) -> pd.DataFrame:
    numeric = [c for c in NUMERIC_DEFECTS if c in data.columns and pd.api.types.is_numeric_dtype(data[c])]
    grouped = data.groupby(wafer_col, dropna=False)
    result = grouped[numeric].mean() if numeric else pd.DataFrame(index=grouped.size().index)
    result["source_rows"] = grouped.size()
    if "BatchId" in data:
        result["BatchId"] = grouped["BatchId"].first()
    result["category_count"] = grouped["categoryname"].nunique() if "categoryname" in data else 0
    result["feature_count"] = grouped["featurename"].nunique() if "featurename" in data else 0
    if label_col and label_col in data:
        result[label_col] = grouped[label_col].first()
    return result.reset_index()



def run_anomaly_analysis(features: pd.DataFrame, wafer_col: str) -> pd.DataFrame:

    features = features.copy()
    ignored = {wafer_col, "Yield"}

    numeric_cols = [
        c for c in features.select_dtypes(include=np.number).columns
        if c not in ignored
    ]

    if len(features) < 4 or not numeric_cols:
        features["anomaly_score"] = np.nan
        features["anomaly_flag"] = "Insufficient data"
        return features

    matrix = features[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    matrix = matrix.fillna(matrix.median()).fillna(0)

    matrix = matrix.loc[:, matrix.nunique(dropna=False) > 1]

    if matrix.shape[1] == 0:
        features["anomaly_score"] = 0.0
        features["anomaly_flag"] = "No varying numeric inputs"
        return features

    if SKLEARN_AVAILABLE:
        scaled = StandardScaler().fit_transform(matrix)

        model = IsolationForest(
            n_estimators=250,
            contamination="auto",
            random_state=17
        )

        # Fit the model BEFORE calculating anomaly scores
        model.fit(scaled)

        features["anomaly_score"] = -model.score_samples(scaled)

        # Use the fitted model to classify anomalies
        predictions = model.predict(scaled)

        features["anomaly_flag"] = np.where(
            predictions == -1, "Review", "Typical"
        )

    else:
        z = (
            (matrix - matrix.mean())
            / matrix.std(ddof=0).replace(0, np.nan)
        )

        features["anomaly_score"] = z.abs().fillna(0).mean(axis=1)

        cutoff = features["anomaly_score"].quantile(0.95)

        features["anomaly_flag"] = np.where(
            features["anomaly_score"] >= cutoff,
            "Review",
            "Typical"
        )

    return features


def ai_findings(wafer: pd.DataFrame, label_col: str, wafer_col: str) -> list[str]:
    messages: list[str] = []
    n = len(wafer)
    messages.append(f"Analysis covers **{n:,} unique wafers** across **{wafer['BatchId'].nunique() if 'BatchId' in wafer else 'unknown'} batch(es)**.")
    if label_col in wafer:
        counts = wafer[label_col].astype(str).value_counts()
        if len(counts):
            majority = counts.index[0]
            messages.append(f"The most common **{label_col}** label is **{majority}** ({counts.iloc[0]:,} wafers, {counts.iloc[0] / max(n, 1):.1%}).")
    for col in [c for c in NUMERIC_DEFECTS if c in wafer and pd.api.types.is_numeric_dtype(wafer[c])]:
        if wafer[col].notna().sum() > 1:
            top = wafer[col].idxmax()
            messages.append(f"Highest wafer-level mean for **{col}**: wafer **{wafer.loc[top, wafer_col]}** ({wafer.loc[top, col]:,.3g}).")
            break
    if "anomaly_flag" in wafer and (wafer["anomaly_flag"] == "Review").any():
        ids = wafer.loc[wafer["anomaly_flag"] == "Review", wafer_col].astype(str).tolist()
        messages.append(f"The unsupervised anomaly screen flagged **{len(ids)} wafer(s)** for review: {', '.join(ids[:8])}{'…' if len(ids) > 8 else ''}. This is a review aid, not a defect verdict.")
    return messages


st.title("🔬 Wafer Inspection Analytics")
st.caption("Wafer-level quality, disposition, defect patterns, and explainable AI review")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload inspection workbook", type=["xlsx", "xls", "csv"])
    st.divider()
    st.header("Classification setup")
    st.caption("Choose columns and labels only when your source data includes both a reference quality and an inspection disposition.")

try:
    if uploaded:
        raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    else:
        raw = load_data(None, str(DEFAULT_FILE))
except Exception as exc:
    st.error(f"Could not read the input file: {exc}")
    st.info("Put the supplied Excel workbook beside app.py, or upload an Excel/CSV file in the sidebar.")
    st.stop()

if raw.empty:
    st.warning("The input file has no rows.")
    st.stop()
raw.columns = [str(c).strip() for c in raw.columns]
if "WaferID" not in raw:
    st.error("A WaferID column is required for wafer-level reporting.")
    st.stop()

wafer_col = "WaferID"
label_candidates = [c for c in raw.columns if c.lower() in {"yield", "quality", "qualitylabel", "groundtruth", "actualquality"}]
label_default = label_candidates[0] if label_candidates else raw.columns[0]
label_col = st.sidebar.selectbox("Reference quality column", raw.columns.tolist(), index=raw.columns.get_loc(label_default))

decision_options = ["(Not present / not selected)"] + raw.columns.tolist()
decision_default = next((c for c in raw.columns if c.lower() in {"disposition", "decision", "inspectiondecision", "accepted", "status"}), decision_options[0])
decision_col = st.sidebar.selectbox("Inspection disposition column", decision_options, index=decision_options.index(decision_default))

with st.sidebar:
    all_labels = sorted(raw[label_col].dropna().astype(str).str.strip().unique().tolist(), key=str.casefold)
    suggested_good = next((x for x in all_labels if x.upper() in {"GOOD", "PASS", "A", "ACCEPT"}), all_labels[0] if all_labels else "GOOD")
    suggested_bad = next((x for x in all_labels if x.upper() in {"BAD", "FAIL", "REJECT"}), all_labels[-1] if len(all_labels) > 1 else "BAD")
    good_label = st.text_input("Reference label for good", suggested_good)
    bad_label = st.text_input("Reference label for bad", suggested_bad)
    accept_label = st.text_input("Disposition label for accepted", "ACCEPT")
    reject_label = st.text_input("Disposition label for rejected", "REJECT")

wafer_all = unique_by_wafer(raw, wafer_col)
filters = st.sidebar.multiselect("Yield / quality filter", sorted(raw[label_col].dropna().astype(str).unique()), default=sorted(raw[label_col].dropna().astype(str).unique()))
if "BatchId" in raw.columns:
    batches = st.sidebar.multiselect("Batch filter", sorted(raw.BatchId.dropna().astype(str).unique()), default=sorted(raw.BatchId.dropna().astype(str).unique()))
else:
    batches = []
filtered = raw[raw[label_col].astype(str).isin(filters)].copy()
if "BatchId" in filtered:
    filtered = filtered[filtered.BatchId.astype(str).isin(batches)]
wafer = unique_by_wafer(filtered, wafer_col)

row_count = len(filtered)
wafer_count = wafer[wafer_col].nunique()
label_counts = wafer[label_col].astype(str).str.upper().value_counts()
good_count = int(label_counts.get(normalize_label(good_label), 0))
bad_count = int(label_counts.get(normalize_label(bad_label), 0))

if decision_col != decision_options[0]:
    matrix, metrics = summarize_confusion(wafer, label_col, decision_col, good_label, bad_label, accept_label, reject_label)
    card_cols = st.columns(5)
    card_cols[0].metric("Unique wafers", f"{wafer_count:,}")
    card_cols[1].metric("Source rows", f"{row_count:,}")
    card_cols[2].metric("Good but rejected", f"{metrics['good_rejected']:,}")
    card_cols[3].metric("Bad but accepted", f"{metrics['bad_accepted']:,}")
    card_cols[4].metric("Agreement", f"{metrics['accuracy']:.1%}" if pd.notna(metrics['accuracy']) else "N/A")
else:
    card_cols = st.columns(4)
    card_cols[0].metric("Unique wafers", f"{wafer_count:,}")
    card_cols[1].metric("Source rows", f"{row_count:,}")
    card_cols[2].metric("GOOD labels", f"{good_count:,}")
    card_cols[3].metric("BAD labels", f"{bad_count:,}")
    st.info("No inspection disposition column is selected. False rejection / false acceptance metrics are unavailable until a separate accept/reject decision is supplied.")

features = wafer_feature_table(filtered, wafer_col, label_col)
features = run_anomaly_analysis(features, wafer_col)
tabs = st.tabs(["Overview", "Misclassification", "Defects & Categories", "Wafer Explorer", "AI Analysis", "Data Quality", "Export"])

with tabs[0]:
    a, b = st.columns(2)
    with a:
        counts = wafer[label_col].astype(str).value_counts().rename_axis(label_col).reset_index(name="Wafers")
        st.plotly_chart(px.bar(counts, x=label_col, y="Wafers", color=label_col, title="Wafers by quality label"), use_container_width=True)
    with b:
        if "BatchId" in wafer:
            batch_summary = wafer.groupby(["BatchId", label_col]).size().reset_index(name="Wafers")
            st.plotly_chart(px.bar(batch_summary, x="BatchId", y="Wafers", color=label_col, barmode="stack", title="Wafer labels by batch"), use_container_width=True)
        else:
            st.write("BatchId is not available.")
    st.subheader("Wafer-level summary")
    summary = wafer.groupby(label_col, dropna=False).agg(Wafers=(wafer_col, "nunique"), SourceRows=(wafer_col, "size")).reset_index()
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.caption("All headline counts above use one row per wafer, even when a wafer has many feature records.")

with tabs[1]:
    st.subheader("Good wafers rejected and bad wafers accepted")
    if decision_col == decision_options[0]:
        st.warning("This workbook does not currently expose a separate accept/reject decision. Add/upload a disposition column and select it in the sidebar to populate this report.")
        st.write("A confusion matrix requires two independent facts per wafer: reference quality (good/bad) and the inspection disposition (accept/reject). `Yield` alone cannot supply both.")
    else:
        m1, m2 = st.columns(2)
        m1.metric("Good but rejected", metrics["good_rejected"])
        m2.metric("Bad but accepted", metrics["bad_accepted"])
        st.plotly_chart(px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", labels=dict(x="Inspection disposition", y="Reference quality", color="Wafers"), title="Wafer confusion matrix"), use_container_width=True)
        valid = wafer[label_col].map(normalize_label).isin([normalize_label(good_label), normalize_label(bad_label)]) & wafer[decision_col].map(normalize_label).isin([normalize_label(accept_label), normalize_label(reject_label)])
        details = wafer.loc[valid & (((wafer[label_col].map(normalize_label) == normalize_label(good_label)) & (wafer[decision_col].map(normalize_label) == normalize_label(reject_label))) | ((wafer[label_col].map(normalize_label) == normalize_label(bad_label)) & (wafer[decision_col].map(normalize_label) == normalize_label(accept_label))))]
        st.dataframe(details, use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Defect measurements")
    numeric_available = [c for c in NUMERIC_DEFECTS if c in filtered and filtered[c].notna().any()]
    if numeric_available:
        selected_measure = st.selectbox("Measurement", numeric_available)
        agg = filtered.groupby([wafer_col, label_col], dropna=False)[selected_measure].mean().reset_index()
        st.plotly_chart(px.box(agg, x=label_col, y=selected_measure, color=label_col, points="all", title=f"Wafer-level {selected_measure} by quality"), use_container_width=True)
        st.dataframe(agg.groupby(label_col)[selected_measure].agg(["count", "mean", "median", "max"]).reset_index(), use_container_width=True, hide_index=True)
    else:
        st.info("No populated numeric defect measurements are available after filtering.")
    c1, c2 = st.columns(2)
    for container, col_name in [(c1, "categoryname"), (c2, "featurename")]:
        with container:
            if col_name in filtered:
                counts = filtered.groupby([col_name, label_col])[wafer_col].nunique().reset_index(name="Wafers")
                st.plotly_chart(px.bar(counts, x=col_name, y="Wafers", color=label_col, barmode="group", title=f"Wafer coverage by {col_name}"), use_container_width=True)
    if "domainvaluename" in filtered:
        vals = filtered.groupby(["domainvaluename", label_col])[wafer_col].nunique().reset_index(name="Wafers")
        st.plotly_chart(px.bar(vals, x="domainvaluename", y="Wafers", color=label_col, barmode="group", title="Wafer coverage by domain value"), use_container_width=True)

with tabs[3]:
    st.subheader("Wafer comparison")
    display_cols = [c for c in [wafer_col, "BatchId", label_col, *NUMERIC_DEFECTS, "anomaly_score", "anomaly_flag"] if c in features.columns]
    st.dataframe(features[display_cols].sort_values("anomaly_score", ascending=False, na_position="last"), use_container_width=True, hide_index=True)
    if len(NUMERIC_DEFECTS) >= 2:
        x_col = next((c for c in NUMERIC_DEFECTS if c in features and features[c].notna().any()), None)
        y_col = next((c for c in NUMERIC_DEFECTS if c in features and features[c].notna().any() and c != x_col), None)
        if x_col and y_col:
            st.plotly_chart(px.scatter(features, x=x_col, y=y_col, color=label_col if label_col in features else None, hover_name=wafer_col, size="source_rows", title="Wafer defect measurement comparison"), use_container_width=True)

with tabs[4]:
    st.subheader("AI-assisted inspection review")
    st.caption("Uses unsupervised anomaly detection and transparent descriptive summaries. It does not train on the provided labels or establish physical defect truth.")
    for finding in ai_findings(features, label_col, wafer_col):
        st.markdown(f"- {finding}")
    if "anomaly_score" in features:
        st.plotly_chart(px.bar(features.sort_values("anomaly_score", ascending=False), x=wafer_col, y="anomaly_score", color="anomaly_flag", title="Unsupervised anomaly score by wafer"), use_container_width=True)
        st.dataframe(features.sort_values("anomaly_score", ascending=False).head(10), use_container_width=True, hide_index=True)
    if not SKLEARN_AVAILABLE:
        st.info("scikit-learn is not installed; the app is using a robust z-score anomaly fallback. Install requirements.txt for Isolation Forest.")

with tabs[5]:
    st.subheader("Data quality and structure")
    checks = pd.DataFrame([
        {"Check": "Source records", "Result": f"{len(raw):,}"},
        {"Check": "Unique wafers", "Result": f"{raw[wafer_col].nunique(dropna=False):,}"},
        {"Check": "Rows per wafer (median)", "Result": f"{raw.groupby(wafer_col, dropna=False).size().median():,.1f}"},
        {"Check": "Duplicate wafer / label combinations", "Result": f"{raw.duplicated([wafer_col, label_col]).sum():,}"},
        {"Check": f"Missing {wafer_col}", "Result": f"{raw[wafer_col].isna().sum():,}"},
        {"Check": f"Missing {label_col}", "Result": f"{raw[label_col].isna().sum():,}"},
    ])
    st.dataframe(checks, use_container_width=True, hide_index=True)
    conflicts = raw.groupby(wafer_col, dropna=False)[label_col].nunique(dropna=False).rename("distinct_labels").reset_index()
    conflicts = conflicts[conflicts.distinct_labels > 1]
    if conflicts.empty:
        st.success(f"Each wafer maps to one {label_col} label in this dataset.")
    else:
        st.error(f"{len(conflicts)} wafer(s) have conflicting labels. Resolve these before interpreting wafer-level reports.")
        st.dataframe(conflicts, use_container_width=True, hide_index=True)
    missing = raw.isna().sum().rename("missing_values").reset_index(names="column")
    missing = missing[missing.missing_values > 0].sort_values("missing_values", ascending=False)
    st.subheader("Missing values")
    st.dataframe(missing, use_container_width=True, hide_index=True)
    st.subheader("Raw sample")
    st.dataframe(filtered.head(300), use_container_width=True, hide_index=True)

with tabs[6]:
    st.subheader("Download reports")
    st.download_button("Download filtered source rows (CSV)", filtered.to_csv(index=False).encode("utf-8-sig"), "filtered_inspection_rows.csv", "text/csv")
    st.download_button("Download wafer summary (CSV)", features.to_csv(index=False).encode("utf-8-sig"), "wafer_summary.csv", "text/csv")
    if decision_col != decision_options[0]:
        st.download_button("Download misclassification wafers (CSV)", details.to_csv(index=False).encode("utf-8-sig"), "misclassification_wafers.csv", "text/csv")
    st.caption("The reports recalculate from the uploaded workbook and current sidebar selections.")

st.divider()
st.caption("Source workbook: " + (uploaded.name if uploaded else DEFAULT_FILE.name) + " · All counts shown at wafer level unless explicitly labeled source rows.")


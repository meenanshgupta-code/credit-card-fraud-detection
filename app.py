import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

st.set_page_config(page_title="Credit Card Fraud Monitor", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("fraud_artifacts/config.json", "r") as f:
        config = json.load(f)
    model = joblib.load("fraud_artifacts/champion_model.joblib")
    sample_df = pd.read_csv("fraud_artifacts/sample_transactions.csv")
    return config, model, sample_df


def compute_single_shap(model, model_type, row_df, feature_cols):
    """Exact per-transaction feature contributions (log-odds impact)."""
    if model_type == "xgboost":
        import xgboost as xgb
        dmat = xgb.DMatrix(row_df[feature_cols], feature_names=feature_cols)
        contribs = model.get_booster().predict(dmat, pred_contribs=True)[0]
        return contribs[:-1], float(contribs[-1]), feature_cols
    else:
        prep = model.named_steps["prep"]
        clf = model.named_steps["clf"]
        X_trans = prep.transform(row_df[feature_cols])[0]
        lr_names = ["Amount"] + [c for c in feature_cols if c != "Amount"]
        contribs = X_trans * clf.coef_[0]
        return contribs, float(clf.intercept_[0]), lr_names


config, model, sample_df = load_artifacts()
feature_cols = config["feature_cols"]
locked_thr = float(config["threshold"])

st.title("Credit Card Fraud Detection & Explanation Dashboard")
st.caption(
    f"Champion model: **{config['model_name']}** | "
    f"Validation-tuned threshold ({config['threshold_strategy']}): **{locked_thr:.4f}**"
)

# --- Sidebar controls ---
st.sidebar.header("1. Transaction Data")
uploaded = st.sidebar.file_uploader("Upload transactions CSV", type=["csv"])
if uploaded is not None:
    df_input = pd.read_csv(uploaded)
    data_label = uploaded.name
else:
    df_input = sample_df.copy()
    data_label = "Bundled chronological test sample (100 rows)"

missing_cols = [c for c in feature_cols if c not in df_input.columns]
if missing_cols:
    st.error(f"Uploaded CSV is missing required columns: {missing_cols[:8]}")
    st.stop()

st.sidebar.caption(f"Loaded: {data_label} ({len(df_input):,} rows)")

st.sidebar.header("2. Decision Threshold")
threshold = st.sidebar.slider(
    "Alert threshold (fraud probability)",
    min_value=0.0,
    max_value=1.0,
    value=locked_thr,
    step=0.0005,
    format="%.4f",
)
st.sidebar.caption(
    "Move left to catch more fraud (higher recall, more alerts); "
    "move right to reduce false alarms (higher precision)."
)

# --- Score transactions ---
probs = model.predict_proba(df_input[feature_cols])[:, 1]
df_scored = df_input.copy()
df_scored["Fraud_Prob"] = probs
df_scored["Flagged"] = (probs >= threshold).astype(int)
df_scored["Status"] = np.where(df_scored["Flagged"] == 1, "FLAGGED", "OK")
df_scored = df_scored.sort_values("Fraud_Prob", ascending=False).reset_index(drop=True)

tab_queue, tab_explain, tab_metrics = st.tabs([
    "Transaction Scoring Queue",
    "Why Was It Flagged? (SHAP)",
    "Locked Test Performance",
])

# --- Tab 1: Batch scoring queue ---
with tab_queue:
    n_total = len(df_scored)
    n_flagged = int(df_scored["Flagged"].sum())
    flagged_amt = float(df_scored.loc[df_scored["Flagged"] == 1, "Amount"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions Scored", f"{n_total:,}")
    c2.metric("Flagged Alerts", f"{n_flagged:,}")
    c3.metric("Alert Rate", f"{(n_flagged / max(n_total, 1)) * 100:.2f}%")
    c4.metric("Flagged Amount ($)", f"${flagged_amt:,.2f}")

    if "Class" in df_scored.columns:
        y_true = df_scored["Class"].astype(int).to_numpy()
        y_pred = df_scored["Flagged"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        st.info(
            f"Ground-truth labels detected in file — at threshold **{threshold:.4f}**: "
            f"**Precision:** {p:.3f} | **Recall:** {r:.3f} | **F1:** {f1:.3f} "
            f"(TP={tp}, FP={fp}, FN={fn}, TN={tn})"
        )

    show_only_flagged = st.checkbox("Show flagged transactions only", value=False)
    view_df = df_scored[df_scored["Flagged"] == 1] if show_only_flagged else df_scored

    lead_cols = [c for c in ["Status", "Fraud_Prob", "Amount", "Time", "Class"] if c in view_df.columns]
    key_v = [c for c in ["V17", "V14", "V12", "V10", "V11", "V4"] if c in view_df.columns]
    st.dataframe(
        view_df[lead_cols + key_v].style.format({"Fraud_Prob": "{:.4f}", "Amount": "${:,.2f}"}),
        use_container_width=True,
        height=380,
    )

    st.download_button(
        "Download Scored CSV",
        data=df_scored.to_csv(index=False).encode("utf-8"),
        file_name="scored_transactions.csv",
        mime="text/csv",
    )

# --- Tab 2: Local SHAP inspector ---
with tab_explain:
    st.subheader("Single-Transaction Risk Breakdown")
    options = [
        f"Rank #{i + 1} | {df_scored.loc[i, 'Status']} | "
        f"Prob: {df_scored.loc[i, 'Fraud_Prob']:.4f} | "
        f"Amount: ${df_scored.loc[i, 'Amount']:,.2f}"
        + (f" | Actual: {'FRAUD' if df_scored.loc[i, 'Class'] == 1 else 'Legit'}"
           if "Class" in df_scored.columns else "")
        for i in range(len(df_scored))
    ]
    selected_pos = st.selectbox(
        "Select a transaction to inspect (sorted by highest risk):",
        options=range(len(options)),
        format_func=lambda i: options[i],
    )

    row_df = df_scored.iloc[[selected_pos]]
    prob_val = float(row_df["Fraud_Prob"].iloc[0])
    amt_val = float(row_df["Amount"].iloc[0])
    status_val = row_df["Status"].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Decision", status_val)
    m2.metric("Fraud Probability", f"{prob_val:.4f}")
    m3.metric("Threshold", f"{threshold:.4f}")
    m4.metric("Amount", f"${amt_val:,.2f}")

    contribs, base_val, names = compute_single_shap(
        model, config["model_type"], row_df, feature_cols
    )
    top_idx = np.argsort(np.abs(contribs))[::-1][:10]
    reason_df = pd.DataFrame({
        "Feature": [names[i] for i in top_idx],
        "Value": [float(row_df[names[i]].iloc[0]) for i in top_idx],
        "SHAP_Impact": [float(contribs[i]) for i in top_idx],
        "Direction": ["Increases fraud risk" if contribs[i] > 0 else "Reduces fraud risk" for i in top_idx],
    })

    left, right = st.columns([1.3, 1])
    with left:
        plot_df = reason_df.iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in plot_df["SHAP_Impact"]]
        ax.barh(plot_df["Feature"], plot_df["SHAP_Impact"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Contribution (log-odds impact)")
        ax.set_title("Top 10 Features Driving This Prediction")
        plt.tight_layout()
        st.pyplot(fig)

    with right:
        st.markdown("**Reason Codes (Top 10 Drivers)**")
        st.dataframe(
            reason_df.style.format({"Value": "{:.3f}", "SHAP_Impact": "{:+.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Positive SHAP values (red) pushed the transaction toward **Fraud**; "
            "negative values (blue) pushed it toward **Legit**."
        )

# --- Tab 3: Locked Test Metrics ---
with tab_metrics:
    st.subheader("Untouched Chronological Test Set Evaluation")
    tm = config["test_metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("PR-AUC", f"{tm['PR-AUC']:.4f}")
    k2.metric("ROC-AUC", f"{tm['ROC-AUC']:.4f}")
    k3.metric("Precision", f"{tm['Precision']:.3f}")
    k4.metric("Recall", f"{tm['Recall']:.3f}")
    k5.metric("F1 Score", f"{tm['F1']:.3f}")

    st.write(
        f"**Confusion counts on locked test set:** "
        f"TP = `{tm['TP']}`, FP = `{tm['FP']}`, FN = `{tm['FN']}`, "
        f"Total Flagged = `{tm['Flagged']}` at locked threshold `{locked_thr:.4f}`."
    )
    st.markdown(
        """
        **Methodology Highlights**
        - **No future leakage:** Deduplicated exact rows, explicitly sorted by `Time` (raw CSV was shuffled), and applied a strict chronological `70 / 15 / 15` Train / Val / Test split.
        - **Validation-only tuning:** Model selection, early stopping, and decision-threshold optimization used Validation PR-AUC only; the Test split remained untouched until final evaluation.
        - **Explainability:** Global and per-transaction SHAP explanations translate PCA features and transaction amount into auditable investigator reason codes.
        """
    )

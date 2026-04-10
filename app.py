from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import FEATURE_COLS
from src.uplift import doubly_robust_policy_value, empirical_propensity, uplift_curve_dr


st.set_page_config(page_title="Uplift Modeling — Marketing Incrementality", layout="wide")


def load_artifacts() -> dict | None:
    root = Path(__file__).resolve().parent
    path = root / "artifacts" / "models.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_holdout_df(artifacts: dict) -> pd.DataFrame:
    return artifacts["holdout"]["x_test"].copy()


def main() -> None:
    st.title("Uplift Modeling: Marketing Incrementality")
    st.caption("Per-customer policy: No email vs Men's vs Women's — optimized for incremental value.")

    artifacts = load_artifacts()
    if artifacts is None:
        st.warning(
            "No trained artifacts found. Run `python train.py` to download the dataset and train models, "
            "then re-run `streamlit run app.py`."
        )
        return

    control = artifacts["control"]
    treatments = artifacts["treatments"]
    prop = artifacts.get("propensity") or empirical_propensity(np.array(treatments, dtype=object))

    col1, col2, col3 = st.columns(3)
    with col1:
        objective = st.selectbox("Objective", ["Incremental revenue", "Incremental conversion"], index=0)
    with col2:
        email_cost = st.number_input("Email cost (per send)", min_value=0.0, value=0.0, step=0.01)
    with col3:
        target_frac = st.slider("Target fraction", min_value=0.05, max_value=1.0, value=0.3, step=0.05)

    x_sample = load_holdout_df(artifacts)

    models_conv = artifacts["models"]["conversion"]
    models_log_spend = artifacts["models"]["log_spend_if_conv"]

    def expected_spend(x: pd.DataFrame, tr: str) -> np.ndarray:
        p = models_conv[tr].predict_proba(x)[:, 1]
        log_s = models_log_spend[tr].predict(x)
        spend_if_conv = np.expm1(np.clip(log_s, a_min=0.0, a_max=20.0))
        return p * spend_if_conv

    def pconv(x: pd.DataFrame, tr: str) -> np.ndarray:
        return models_conv[tr].predict_proba(x)[:, 1]

    def recommend_policy(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if objective == "Incremental conversion":
            u_m = pconv(x, "Mens E-Mail") - pconv(x, control)
            u_w = pconv(x, "Womens E-Mail") - pconv(x, control)
            u_best = np.maximum(u_m, u_w)
            best_non_control = np.where(u_m >= u_w, "Mens E-Mail", "Womens E-Mail")
            rec = np.where(u_best > 0, best_non_control, control).astype(object)
            return rec, u_best

        # revenue objective with cost
        v_c = expected_spend(x, control)
        v_m = expected_spend(x, "Mens E-Mail") - email_cost
        v_w = expected_spend(x, "Womens E-Mail") - email_cost
        best_non_control = np.where(v_m >= v_w, "Mens E-Mail", "Womens E-Mail")
        v_best = np.maximum(v_m, v_w)
        rec = np.where(v_best > v_c, best_non_control, control).astype(object)
        uplift = np.maximum(v_best - v_c, 0.0)
        return rec, uplift

    st.divider()

    tab_overview, tab_policy, tab_score = st.tabs(["Overview", "Policy simulator", "Score customers"])

    with tab_overview:
        st.subheader("What this app shows")
        st.write(
            "- **Incremental** impact per customer (uplift).\n"
            "- A **policy** that chooses No email vs Men's vs Women's.\n"
            "- A **targeting curve**: how value changes as you target more customers."
        )

    with tab_policy:
        st.subheader("Policy simulator (holdout)")
        hold = artifacts["holdout"]
        x_test = hold["x_test"].copy()
        t_obs = np.asarray(hold["t_test"], dtype=object)
        y_spend = np.asarray(hold["y_spend_test"], dtype=float)
        y_conv = np.asarray(hold["y_conv_test"], dtype=float)

        t_rec, uplift_score = recommend_policy(x_test)
        if objective == "Incremental conversion":
            y = y_conv

            def mu_hat(idx: np.ndarray, tr: str) -> np.ndarray:
                return pconv(x_test.iloc[idx], tr)

        else:
            # Evaluate net value: spend minus email_cost when an email is sent.
            y = y_spend - email_cost * (t_obs != control).astype(float)

            def mu_hat(idx: np.ndarray, tr: str) -> np.ndarray:
                v = expected_spend(x_test.iloc[idx], tr)
                if tr != control:
                    v = v - email_cost
                return v

        curve = uplift_curve_dr(
            y=y,
            t_obs=t_obs,
            t_rec=t_rec,
            uplift_score=uplift_score,
            mu_hat=mu_hat,
            prop=prop,
            quantiles=20,
        )

        k = int(np.ceil(len(uplift_score) * target_frac))
        baseline_policy = np.array([control] * len(y), dtype=object)
        baseline_value = doubly_robust_policy_value(
            y=y,
            t_obs=t_obs,
            t_policy=baseline_policy,
            mu_hat=mu_hat,
            prop=prop,
        )

        # pick closest row to slider
        row = curve.iloc[(curve["target_frac"] - target_frac).abs().argmin()]
        st.metric("Targeted customers", f"{k:,}")
        st.metric("Estimated baseline value", f"{baseline_value:.4f}")
        st.metric("Estimated policy value", f"{row['policy_value']:.4f}")
        st.metric("Estimated incremental value", f"{(row['policy_value'] - baseline_value):.4f}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(curve["target_frac"], curve["policy_value"], marker="o")
        ax.set_xlabel("Target fraction")
        ax.set_ylabel("Estimated policy value (DR)")
        ax.set_title("Targeting curve (doubly-robust estimate)")
        st.pyplot(fig, clear_figure=True)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.histplot(uplift_score, bins=40, ax=ax2)
        ax2.set_title("Predicted uplift distribution (holdout)")
        ax2.set_xlabel("Predicted uplift")
        st.pyplot(fig2, clear_figure=True)

    with tab_score:
        st.subheader("Score new customers")
        st.write("Upload a CSV with the same feature columns to get a recommended treatment and uplift score.")
        st.caption(f"Required columns: {', '.join(FEATURE_COLS)}")

        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is None:
            st.info("Tip: export a customer table from your warehouse (anonymized) using these columns.")
            st.dataframe(x_sample.head(10), use_container_width=True)
            return

        df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            return

        x = df[FEATURE_COLS].copy()
        rec, uplift = recommend_policy(x)
        out = df.copy()
        out["recommended_treatment"] = rec
        out["predicted_uplift"] = uplift
        st.dataframe(out[["recommended_treatment", "predicted_uplift", *FEATURE_COLS]].head(200), use_container_width=True)

        st.download_button(
            "Download scored CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="scored_customers.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

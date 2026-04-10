from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURE_COLS,
    OUTCOME_CONVERSION_COL,
    OUTCOME_SPEND_COL,
    TREATMENT_COL,
    TREATMENTS,
)
from src.data import load_hillstrom
from src.features import build_preprocessor, default_feature_spec, ensure_feature_frame
from src.uplift import PolicyResult, empirical_propensity


@dataclass(frozen=True)
class Artifacts:
    root: Path

    @property
    def dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def models(self) -> Path:
        return self.dir / "models.joblib"

    @property
    def metrics(self) -> Path:
        return self.dir / "metrics.json"


def _fit_conversion_model(x: pd.DataFrame, y: pd.Series) -> Pipeline:
    pre = build_preprocessor(default_feature_spec())
    base = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=300,
        random_state=42,
    )
    pipe = Pipeline([("pre", pre), ("clf", base)])
    # Calibrate probabilities for better policy value estimates
    return CalibratedClassifierCV(pipe, method="isotonic", cv=3)


def _fit_log_spend_model(x: pd.DataFrame, y_spend: pd.Series) -> Pipeline:
    pre = build_preprocessor(default_feature_spec())
    reg = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=400,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def train_multi_treatment_hurdle_models(df: pd.DataFrame) -> dict:
    x_all = ensure_feature_frame(df, FEATURE_COLS)
    t_all = df[TREATMENT_COL].astype(str).to_numpy()
    y_conv = df[OUTCOME_CONVERSION_COL].astype(int)
    y_spend = df[OUTCOME_SPEND_COL].astype(float)

    x_train, x_test, t_train, t_test, y_conv_tr, y_conv_te, y_spend_tr, y_spend_te = train_test_split(
        x_all,
        t_all,
        y_conv,
        y_spend,
        test_size=0.25,
        random_state=42,
        stratify=t_all,
    )

    conv_models: dict[str, object] = {}
    spend_models: dict[str, Pipeline] = {}

    for tr in TREATMENTS:
        idx = t_train == tr
        conv_models[tr] = _fit_conversion_model(x_train.loc[idx], y_conv_tr.loc[idx]).fit(
            x_train.loc[idx], y_conv_tr.loc[idx]
        )
        # Spend model trained only on converters to model conditional spend
        idx_conv = idx & (y_conv_tr.to_numpy() == 1)
        spend_models[tr] = _fit_log_spend_model(
            x_train.loc[idx_conv], np.log1p(y_spend_tr.loc[idx_conv])
        ).fit(x_train.loc[idx_conv], np.log1p(y_spend_tr.loc[idx_conv]))

    prop = empirical_propensity(t_train)

    def predict_expected_spend(x: pd.DataFrame, tr: str) -> np.ndarray:
        p_conv = conv_models[tr].predict_proba(x)[:, 1]
        log_spend = spend_models[tr].predict(x)
        spend_if_conv = np.expm1(np.clip(log_spend, a_min=0.0, a_max=20.0))
        return p_conv * spend_if_conv

    def predict_pconv(x: pd.DataFrame, tr: str) -> np.ndarray:
        return conv_models[tr].predict_proba(x)[:, 1]

    # Produce policy recommendation on test set: best treatment by incremental expected spend
    spend_hat = {tr: predict_expected_spend(x_test, tr) for tr in TREATMENTS}
    pconv_hat = {tr: predict_pconv(x_test, tr) for tr in TREATMENTS}

    control = "No E-Mail"
    uplift_spend = {tr: spend_hat[tr] - spend_hat[control] for tr in TREATMENTS}
    uplift_conv = {tr: pconv_hat[tr] - pconv_hat[control] for tr in TREATMENTS}

    # Choose between Men's and Women's; if both negative, choose control
    best_non_control = np.where(
        uplift_spend["Mens E-Mail"] >= uplift_spend["Womens E-Mail"], "Mens E-Mail", "Womens E-Mail"
    )
    best_uplift = np.maximum(uplift_spend["Mens E-Mail"], uplift_spend["Womens E-Mail"])
    rec = np.where(best_uplift > 0, best_non_control, control).astype(object)

    policy = PolicyResult(
        recommended_treatment=rec,
        expected_value=np.maximum.reduce([spend_hat["No E-Mail"], spend_hat["Mens E-Mail"], spend_hat["Womens E-Mail"]]),
        expected_value_control=spend_hat["No E-Mail"],
        expected_uplift=best_uplift,
    )

    artifacts = {
        "feature_cols": FEATURE_COLS,
        "treatments": TREATMENTS,
        "control": control,
        "propensity": prop,
        "models": {
            "conversion": conv_models,
            "log_spend_if_conv": spend_models,
        },
        "holdout": {
            "x_test": x_test.reset_index(drop=True),
            "t_test": t_test,
            "y_conv_test": y_conv_te.to_numpy(),
            "y_spend_test": y_spend_te.to_numpy(),
        },
    }
    return artifacts


def main() -> None:
    root = Path(__file__).resolve().parent
    df = load_hillstrom(root=root)

    # normalize columns expected by config
    needed = set([*FEATURE_COLS, TREATMENT_COL, OUTCOME_CONVERSION_COL, OUTCOME_SPEND_COL])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing expected columns: {missing}. Found: {sorted(df.columns)}")

    art = Artifacts(root=root)
    art.dir.mkdir(parents=True, exist_ok=True)

    artifacts = train_multi_treatment_hurdle_models(df)
    joblib.dump(artifacts, art.models)

    print(f"Saved artifacts: {art.models}")


if __name__ == "__main__":
    main()

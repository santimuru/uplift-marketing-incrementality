from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class FeatureSpec:
    numeric: list[str]
    binary: list[str]
    categorical: list[str]

    @property
    def all(self) -> list[str]:
        return [*self.numeric, *self.binary, *self.categorical]


def default_feature_spec() -> FeatureSpec:
    return FeatureSpec(
        numeric=["recency", "history"],
        binary=["mens", "womens", "newbie"],
        categorical=["zip_code", "channel", "history_segment"],
    )


def build_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, spec.numeric),
            ("bin", binary_pipe, spec.binary),
            ("cat", categorical_pipe, spec.categorical),
        ],
        remainder="drop",
    )


def ensure_feature_frame(df: pd.DataFrame, feature_cols: Iterable[str]) -> pd.DataFrame:
    cols = list(feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return df[cols].copy()


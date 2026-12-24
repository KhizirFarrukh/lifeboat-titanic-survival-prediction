"""The models being compared, ordered from simplest to most complex."""

from functools import lru_cache

import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lifeboat.features import CATEGORICAL, NUMERIC, PassengerFeatures


class SexRule(ClassifierMixin, BaseEstimator):
    """Predict from sex alone, using the survival rate of each sex in the training data."""

    def fit(self, X, y):
        y = np.asarray(y)
        female = (X["sex"] == "female").to_numpy()
        self.rate_female_, self.rate_male_ = y[female].mean(), y[~female].mean()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.where(X["sex"] == "female", self.rate_female_, self.rate_male_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@lru_cache
def best_device() -> str:
    """Return 'cuda' if XGBoost can really train on a GPU here, otherwise 'cpu'."""
    if not xgb.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        # XGBoost falls back to the CPU with only a warning, so read back what it used.
        probe = xgb.XGBClassifier(n_estimators=1, device="cuda", verbosity=0)
        probe.fit(np.array([[0.0], [1.0]]), [0, 1])
        config = probe.get_booster().save_config()
        return "cuda" if '"device":"cuda' in config.replace(" ", "") else "cpu"
    except xgb.core.XGBoostError:
        return "cpu"


def _pipeline(model) -> Pipeline:
    encode = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )
    return Pipeline([("features", PassengerFeatures()), ("encode", encode), ("model", model)])


def candidates(device: str, seed: int = 42) -> dict[str, tuple[BaseEstimator, dict]]:
    """Each entry is (estimator, small search grid)."""
    return {
        "majority": (DummyClassifier(strategy="prior"), {}),
        "sex_rule": (SexRule(), {}),
        "logistic_regression": (
            _pipeline(LogisticRegression(max_iter=2000)),
            {"model__C": [0.03, 0.1, 0.3, 1.0]},
        ),
        "random_forest": (
            _pipeline(RandomForestClassifier(n_estimators=300, random_state=seed)),
            {"model__min_samples_leaf": [2, 4, 8]},
        ),
        "xgboost": (
            _pipeline(
                xgb.XGBClassifier(
                    n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=3, device=device, random_state=seed, verbosity=0, n_jobs=1,
                )
            ),
            {"model__max_depth": [2, 3, 4]},
        ),
    }  # fmt: skip

"""SHAP explanations, added up to the level of the original features."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from lifeboat.features import CATEGORICAL


@dataclass
class Explanation:
    contributions: pd.DataFrame  # one row per passenger, one column per feature
    base_value: float
    values: pd.DataFrame  # readable feature values
    unit: str  # "log-odds" or "probability"


def _source_feature(encoded_name: str) -> str:
    """'cat__title_Mr' -> 'title', 'num__age' -> 'age'."""
    kind, rest = encoded_name.split("__", 1)
    if kind == "num":
        return rest
    return next(c for c in CATEGORICAL if rest.startswith(f"{c}_"))


def explain(pipeline: Pipeline, background: pd.DataFrame, X: pd.DataFrame) -> Explanation:
    """Explain predictions for X. Contributions plus base_value add up to the model output."""
    prepare, model = pipeline[:-1], pipeline[-1]
    encoded = prepare.transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, LogisticRegression):
            explainer = shap.LinearExplainer(model, prepare.transform(background))
        else:
            explainer = shap.TreeExplainer(model)
        values = np.asarray(explainer.shap_values(encoded))
    base = np.ravel(explainer.expected_value)
    if values.ndim == 3:  # random forest returns one set of values per class
        values, unit = values[:, :, 1], "probability"
    else:
        unit = "log-odds"

    names = prepare[-1].get_feature_names_out()
    contributions = pd.DataFrame(values, columns=[_source_feature(n) for n in names], index=X.index)
    contributions = contributions.T.groupby(level=0).sum().T
    return Explanation(contributions, float(base[-1]), prepare[0].transform(X), unit)

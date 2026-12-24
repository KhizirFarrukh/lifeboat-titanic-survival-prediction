"""Turn a passenger record into model features.

Everything learned from data (the medians used to fill gaps) is learned in fit(), so
inside a pipeline it only ever sees the training fold.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

COMMON_TITLES = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}  # fmt: skip
CATEGORICAL = ["sex", "title", "deck", "embarked"]
NUMERIC = [
    "pclass", "age", "sibsp", "parch", "fare", "family_size", "party_size",
    "fare_per_person", "is_alone", "age_missing",
]  # fmt: skip


def extract_title(names: pd.Series) -> pd.Series:
    """'Braund, Mr. Owen Harris' -> 'Mr'. Doctors, clergy, officers and nobility -> 'Rare'."""
    raw = names.astype(str).str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    return raw.map(COMMON_TITLES).fillna("Rare")


def extract_deck(cabins: pd.Series) -> pd.Series:
    """'C22 C26' -> 'C'. Unknown cabins are their own category because the gap is informative."""
    return cabins.astype(object).str[0].where(cabins.notna(), "Unknown")


class PassengerFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        titles = extract_title(X["name"])
        self.age_by_title_class_ = X["age"].groupby([titles, X["pclass"]]).median().dropna()
        self.age_by_title_ = X["age"].groupby(titles).median().dropna()
        self.age_overall_ = X["age"].median()
        self.fare_by_class_ = X["fare"].groupby(X["pclass"]).median()
        self.fare_overall_ = X["fare"].median()
        self.port_ = X["embarked"].mode().iloc[0]
        return self

    def _fill_age(self, X: pd.DataFrame, titles: pd.Series) -> pd.Series:
        keys = pd.MultiIndex.from_arrays([titles, X["pclass"]])
        by_both = pd.Series(self.age_by_title_class_.reindex(keys).to_numpy(), index=X.index)
        filled = X["age"].fillna(by_both).fillna(titles.map(self.age_by_title_))
        return filled.fillna(self.age_overall_)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        titles = extract_title(X["name"])
        fare = X["fare"].fillna(X["pclass"].map(self.fare_by_class_)).fillna(self.fare_overall_)
        family_size = X["sibsp"] + X["parch"] + 1
        return pd.DataFrame(
            {
                "sex": X["sex"].astype(object),
                "title": titles,
                "deck": extract_deck(X["cabin"]),
                "embarked": X["embarked"].astype(object).where(X["embarked"].notna(), self.port_),
                "pclass": X["pclass"],
                "age": self._fill_age(X, titles),
                "sibsp": X["sibsp"],
                "parch": X["parch"],
                "fare": fare,
                "family_size": family_size,
                "party_size": X["party_size"],
                "fare_per_person": fare / X["party_size"],
                "is_alone": ((family_size == 1) & (X["party_size"] == 1)).astype(float),
                "age_missing": X["age"].isna().astype(float),
            },
            index=X.index,
        )

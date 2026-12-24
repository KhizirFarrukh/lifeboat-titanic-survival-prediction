"""Tests run on small made-up passengers, so they need no download and no GPU."""

import numpy as np
import pandas as pd
import pytest

from lifeboat import data
from lifeboat.cli import build_parser, guess_title, passenger
from lifeboat.explain import explain
from lifeboat.features import PassengerFeatures, extract_deck, extract_title
from lifeboat.models import candidates
from lifeboat.train import choose


@pytest.fixture
def passengers() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 240
    female = rng.random(n) < 0.4
    pclass = rng.integers(1, 4, n)
    chance = 0.15 + 0.55 * female + 0.1 * (pclass == 1)
    raw = pd.DataFrame(
        {
            "pclass": pclass,
            "survived": (rng.random(n) < chance).astype(int).astype(str),
            "name": [f"Family{i}, {'Mrs' if f else 'Mr'}. Test" for i, f in enumerate(female)],
            "sex": np.where(female, "female", "male"),
            "age": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(1, 70, n)),
            "sibsp": rng.integers(0, 3, n),
            "parch": rng.integers(0, 3, n),
            "ticket": [f"T{i // 2}" for i in range(n)],
            "fare": rng.uniform(5, 100, n),
            "cabin": [None if i % 3 else "C85" for i in range(n)],
            "embarked": rng.choice(["S", "C", "Q"], n),
            "boat": "5",
            "body": 1.0,
            "home.dest": "Somewhere",
        }
    )
    return data.prepare(raw)


def test_leaky_columns_are_removed(passengers):
    assert not {"boat", "body"} & set(passengers.columns)
    assert not {"boat", "body", "survived", "ticket"} & set(data.INPUT_COLUMNS)


def test_party_size_counts_people_on_the_ticket(passengers):
    assert (passengers["party_size"] == 2).all()


def test_split_never_divides_a_ticket(passengers):
    train, test = data.split(passengers)
    assert len(train) + len(test) == len(passengers)
    assert not set(train["ticket"]) & set(test["ticket"])


def test_titles_and_decks():
    names = pd.Series(["Braund, Mr. Owen", "Sagesser, Mlle. Emma", "Rothes, the Countess. of (L)"])
    assert extract_title(names).tolist() == ["Mr", "Miss", "Rare"]
    assert extract_deck(pd.Series(["C22 C26", None])).tolist() == ["C", "Unknown"]


def test_missing_age_uses_only_the_fitted_data(passengers):
    fitted = PassengerFeatures().fit(passengers)
    row = passengers.head(1).assign(age=np.nan, name="A, Mr. B", pclass=3.0)
    same = passengers[(passengers["name"].str.contains("Mr\\.")) & (passengers["pclass"] == 3)]
    # Very different companions in the scoring batch must not change the filled value.
    batch = pd.concat([row, passengers.tail(20).assign(age=99.0)], ignore_index=True)
    assert fitted.transform(row)["age"].iloc[0] == same["age"].median()
    assert fitted.transform(batch)["age"].iloc[0] == same["age"].median()


def test_transform_has_no_gaps_even_for_unseen_values(passengers):
    fitted = PassengerFeatures().fit(passengers)
    row = passengers.head(1).assign(
        name="X, Dr. Y", age=np.nan, fare=np.nan, embarked=None, cabin=None
    )
    assert not fitted.transform(row).isna().any().any()


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "xgboost"])
def test_explanations_add_up_to_the_prediction(passengers, name):
    X, y = passengers[data.INPUT_COLUMNS], passengers["survived"]
    model = candidates("cpu")[name][0].fit(X, y)
    result = explain(model, X, X.head(10))
    total = result.contributions.sum(axis=1).to_numpy() + result.base_value
    p = model.predict_proba(X.head(10))[:, 1]
    expected = p if result.unit == "probability" else np.log(p / (1 - p))
    np.testing.assert_allclose(total, expected, atol=1e-3)
    assert set(result.contributions.columns) == set(result.values.columns)


def test_choose_prefers_the_simpler_model_when_scores_are_close():
    def s(mean):
        return {"roc_auc": {"mean": mean, "std": 0.02}}

    assert choose({"simple": s(0.870), "complex": s(0.875)}) == "simple"
    assert choose({"simple": s(0.800), "complex": s(0.875)}) == "complex"


def test_cli_builds_a_valid_passenger():
    args = build_parser().parse_args(
        ["predict", "--sex", "male", "--pclass", "3", "--age", "4", "--parents-children", "2"]
    )
    row = passenger(args)
    assert list(row.columns) == data.INPUT_COLUMNS
    assert row["party_size"].iloc[0] == 3
    assert extract_title(row["name"]).iloc[0] == "Master"
    assert guess_title("female", 30) == "Mrs"

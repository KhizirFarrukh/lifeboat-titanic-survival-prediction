"""Download, verify and prepare the passenger records."""

import hashlib
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold

URL = "https://data.openml.org/datasets/0004/40945/dataset_40945.pq"
SHA256 = "4d90e8113109d4cb6e765285f49fa0867006e38e6e848478384291c9036b8bb3"
RAW_PATH = Path("data/titanic.parquet")
SEED = 42

# Recorded after the sinking, so they reveal the outcome.
LEAKY_COLUMNS = ["boat", "body"]
# Mostly free text and missing for 43% of passengers.
UNUSED_COLUMNS = ["home.dest"]
INPUT_COLUMNS = [
    "pclass",
    "name",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "cabin",
    "embarked",
    "party_size",
]


def fetch(path: Path = RAW_PATH) -> Path:
    """Download the dataset once and check it is the version this project was built on."""
    if not path.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} has an unexpected checksum ({digest}). Delete it and try again.")
    return path


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop leaky columns, fix types and add the number of people sharing each ticket.

    party_size uses the whole passenger list. That is safe: it comes from the ticket
    register, not from who survived.
    """
    df = raw.drop(columns=LEAKY_COLUMNS + UNUSED_COLUMNS, errors="ignore").copy()
    df["survived"] = df["survived"].astype(int)
    for column in ("name", "sex", "ticket", "cabin", "embarked"):
        df[column] = df[column].astype(object).where(df[column].notna(), None)
    for column in ("pclass", "age", "sibsp", "parch", "fare"):
        df[column] = df[column].astype(float)
    df["party_size"] = df.groupby("ticket")["ticket"].transform("size").astype(float)
    return df


def load(path: Path = RAW_PATH) -> pd.DataFrame:
    return prepare(pd.read_parquet(fetch(path)))


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out about 20% for one final test.

    People on the same ticket travelled together and often shared the same fate, so a
    ticket is never divided between the two parts.
    """
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(folds.split(df, df["survived"], groups=df["ticket"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

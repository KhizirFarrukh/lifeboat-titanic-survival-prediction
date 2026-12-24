# Lifeboat: Titanic Survival Prediction

End-to-end intro pipeline: clean mixed-type passenger records, engineer title/family/cabin features, compare logistic regression against gradient boosting, and explain predictions with SHAP. The canonical first supervised-learning project.

> **Status: planning.** This repository currently holds the project documentation. There is no code and there are no results yet.

## What it does

Survival on the Titanic was far from random; the records show how sex, class and family circumstances shaped outcomes, which makes it a compact way to practise a full, honest supervised-learning workflow.

| | |
|---|---|
| **Input** | A passenger record (class, sex, age, fare, cabin, family aboard) |
| **Output** | probability of survival, with a per-feature explanation |
| **Category** | Tabular Classification |
| **Difficulty** | Beginner |

## Planned work

1. **Explore missingness**
2. **Engineer features**
3. **Model and compare**
4. **Explain**

The end product: a notebook report and a small CLI that scores a passenger and prints the explanation.

## Data

About 891 labelled rows plus an unlabelled test set. Age and Cabin have many missing values. Kaggle requires accepting the competition rules before download.

- <https://www.kaggle.com/competitions/titanic/data>

Data is not stored in this repository. Download it into `data/` (git-ignored) and follow each source's licence and terms.

## Getting started

```bash
git clone <this-repository-url>
cd lifeboat-titanic-survival-prediction
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

Run instructions will be added as the code is written.

**Planned stack:** Python, pandas, scikit-learn, LightGBM, SHAP

## Planned layout

```text
data/        raw and processed data (not committed)
notebooks/   exploration
src/         pipeline, training and evaluation code
tests/       unit tests
reports/     figures and written results
```

## Documentation

- [plan.md](plan.md): how the work will be done
- [info.md](info.md): full project description

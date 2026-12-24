# Titanic Survival Prediction

**Project name:** Lifeboat
**Category:** Tabular Classification
**Difficulty:** Beginner

## Overview

End-to-end intro pipeline: clean mixed-type passenger records, engineer title/family/cabin features, compare logistic regression, random forest and gradient boosting, and explain predictions with SHAP. The canonical first supervised-learning project.

## Motivation

Survival on the Titanic was far from random; the records show how sex, class and family circumstances shaped outcomes, which makes it a compact way to practise a full, honest supervised-learning workflow.

## Problem definition

- **Input:** A passenger record (class, sex, age, fare, cabin, family aboard)
- **Output:** probability of survival, with a per-feature explanation

## Data

All 1,309 passengers with known outcomes, from OpenML. Age is missing for 263 and cabin for 1,014. The lifeboat and body-recovery columns were recorded after the sinking, so they are dropped.

- <https://www.openml.org/d/40945>
- The better-known Kaggle version has 891 labelled passengers and needs an account: <https://www.kaggle.com/competitions/titanic/data>

## Approach

- **Explore missingness:** Profile every column, chart survival by sex, class and age band, and record which gaps are informative (a missing cabin often tracks class).
- **Engineer features:** Extract title from the name, family size, an is-alone flag, deck letter and fare per person; impute age from title and class medians inside the cross-validation folds.
- **Model and compare:** Fit a majority-class and a sex-only rule, then logistic regression, random forest and gradient boosting with stratified 5-fold CV.
- **Explain:** Use SHAP to show which features drive individual predictions and check that they make historical sense.

**Models compared:** Majority class, sex-only rule, logistic regression, random forest, XGBoost.

## How success is measured

Stratified 5-fold accuracy and ROC-AUC; target CV accuracy around 0.82 and beat the sex-only rule by a clear margin.

## Challenges

- Leakage from imputing on the full dataset.
- Overfitting a tiny dataset.

## Deliverable

A notebook report and a small CLI that scores a passenger and prints the explanation.

## Technology

Python, pandas, scikit-learn, XGBoost, SHAP

## Result

The chosen random forest reached 0.824 accuracy and 0.875 ROC-AUC on 261 held-out passengers. See the [README](README.md) for the full comparison and limitations.

## Possible extensions

- Repeated nested CV to show how much of the score difference between models is noise.

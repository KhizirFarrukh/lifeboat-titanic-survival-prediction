# Plan: Lifeboat (Titanic Survival Prediction)

## Objective

**Given:** A passenger record (class, sex, age, fare, cabin, family aboard).

**Produce:** probability of survival, with a per-feature explanation.

## Success criteria

- The targets under Evaluation below are met, or the shortfall is explained.
- A working deliverable: a notebook report and a small CLI that scores a passenger and prints the explanation.
- Another person can reproduce the results from a clean clone.

## Outcome

Complete. Results are in the [README](README.md). The accuracy goal of about 0.82 was narrowly missed in cross-validation (0.807) and met on the held-out test (0.824). The gain over the sex-only rule is about 3 points in both.

What changed from the original plan:

- **Data source:** OpenML instead of Kaggle. It needs no login and every passenger is labelled (1,309 instead of 891).
- **XGBoost instead of LightGBM:** its standard Windows package can train on an NVIDIA GPU.
- **Added a second validation** that keeps people on the same ticket together, because companions often shared a fate.
- **Added a held-out test set,** used once at the end.

## Phases

### Phase 0: Setup and data

- Create the environment and pin dependencies.
- Obtain the data from the sources in [info.md](info.md), read the licence terms and record versions.
- Note the known issues before modelling: age is missing for 263 of 1,309 passengers and cabin for 1,014. The lifeboat and body columns reveal the outcome and must be dropped.
- Fix the evaluation split and random seeds before training anything.

### Phase 1: Explore missingness

Profile every column, chart survival by sex, class and age band, and record which gaps are informative (a missing cabin often tracks class).

### Phase 2: Engineer features

Extract title from the name, family size, an is-alone flag, deck letter and fare per person; impute age from title and class medians inside the cross-validation folds.

### Phase 3: Model and compare

Fit a majority-class and a sex-only rule, then logistic regression, random forest and gradient boosting with stratified 5-fold CV.

### Phase 4: Explain

Use SHAP to show which features drive individual predictions and check that they make historical sense.

### Phase 5: Package and write up

- Build the deliverable: a notebook report and a small CLI that scores a passenger and prints the explanation.
- Add tests for data processing and evaluation code.
- Write up results, failure cases and limitations, and update the README with run instructions.

## Models to compare

Majority class, sex-only rule, logistic regression, random forest, XGBoost.

Start with the simplest option and keep each added piece of complexity only if it measurably helps.

## Evaluation

Stratified 5-fold accuracy and ROC-AUC; target CV accuracy around 0.82 and beat the sex-only rule by a clear margin.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Leakage from imputing on the full dataset | Fit every transform inside a scikit-learn Pipeline |
| Overfitting a tiny dataset | Report mean and spread across folds, not a single split |

## Tools

Python, pandas, scikit-learn, XGBoost, SHAP, uv, pytest

## Progress

- [x] Phase 0: Setup and data
- [x] Phase 1: Explore missingness
- [x] Phase 2: Engineer features
- [x] Phase 3: Model and compare
- [x] Phase 4: Explain
- [x] Phase 5: Package and write up

# Lifeboat: Titanic Survival Prediction

Predicts whether a Titanic passenger survived and explains each prediction. The focus is honest validation: leaky columns removed, tuning kept inside cross-validation, and one final test on passengers the model never saw.

## Results

One final test on 261 held-out passengers:

| | Accuracy | ROC-AUC |
|---|---|---|
| **Lifeboat (random forest)** | **0.824** (95% interval 0.778 to 0.866) | **0.875** (0.823 to 0.919) |
| Sex-only rule | 0.793 | 0.783 |

Cross-validation on the other 1,048 passengers (5 folds, 3 repeats, nested tuning):

| Model | Accuracy | ROC-AUC | ROC-AUC, tickets kept together |
|---|---|---|---|
| Majority class | 0.618 | 0.500 | 0.500 |
| Sex-only rule | 0.777 | 0.755 | 0.755 |
| Logistic regression | 0.809 | 0.849 | 0.841 |
| Random forest | 0.807 | 0.861 | 0.841 |
| XGBoost | 0.808 | 0.862 | 0.843 |

![Survival patterns](reports/survival_patterns.png)

### What I learned

- **Simple models get most of the way.** Sex alone gives 78% accuracy. Everything else adds about 3 points.
- **The tree models' lead is fragile.** People on the same ticket often shared a fate. When they are kept in the same fold, random forest and XGBoost no longer beat logistic regression.
- **Some columns give away the answer.** The dataset includes lifeboat and body numbers, recorded after the sinking. They are removed.
- **The hard cases are third-class women and first-class men.** Accuracy is 64% and 67% there, against 87% or more in every other group.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). The data downloads automatically (no account needed).

```bash
git clone https://github.com/KhizirFarrukh/lifeboat-titanic-survival-prediction.git
cd lifeboat-titanic-survival-prediction
uv sync
uv run lifeboat train
```

Training takes about two minutes. It writes `reports/metrics.json`, two charts and the model.

Score a passenger:

```bash
uv run lifeboat predict --sex male --pclass 2 --age 4 --fare 26 --parents-children 2
```

```text
Survival probability: 87%  (model: random_forest)
Title assumed: Master (set it with --title)

What moved the prediction (probability):
  title            = Master     raises it  +0.23
  age              = 4          raises it  +0.13
  sex              = male       lowers it  -0.08
  pclass           = 2          raises it  +0.05
  family_size      = 3          raises it  +0.04
  party_size       = 3          raises it  +0.04
```

Run `uv run lifeboat predict --help` for all options, and `uv run pytest` for the tests.

## How it works

1. **Data:** 1,309 passengers from [OpenML](https://www.openml.org/d/40945), checked against a fixed checksum. About 20% are held out, and people sharing a ticket are never split between the two parts.
2. **Features:** title taken from the name, deck, family and ticket-party size, fare per person. Missing ages are filled from passengers with the same title and class, using training folds only.
3. **Selection:** the simplest model whose ROC-AUC is within one standard error of the best. This was fixed before training. Logistic regression missed that cut-off by less than 0.001.
4. **Explanation:** SHAP values, added up per original feature.

XGBoost trains on an NVIDIA GPU when one is available (`--device cpu` turns that off). On a dataset this small the GPU is slower: 0.31 s per fit against 0.07 s on the CPU.

## Limitations

- The test set is small. The gain over the sex-only rule is about 8 passengers, and the intervals are wide.
- Cabin numbers are known for only 23% of passengers, and more often for survivors, so the deck feature may partly reflect who lived to report it.
- This describes one event in 1912, not survival in general.

## Project layout

```text
src/lifeboat/   data, features, models, explanations, training, command line
tests/          tests on made-up passengers (no download needed)
notebooks/      report.ipynb, the full write-up
reports/        saved metrics and charts
```

More detail: [report notebook](notebooks/report.ipynb), [project description](info.md), [plan and what changed](plan.md).

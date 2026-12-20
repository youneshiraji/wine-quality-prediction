# Wine Quality Prediction

Predicting whether a red wine is **good or bad** from its physicochemical properties, using **Random Forest** and **Gradient Boosting**.

## Goal

Each wine has 11 lab measurements (acidity, sugar, sulphates, alcohol, ...) and a quality score from 0 to 10 given by experts. The wines are split into two classes:

- **good**: quality > 5 (scores 6, 7, 8): 855 wines
- **bad**: quality ≤ 5 (scores 3, 4, 5): 744 wines

The models then learn to predict this good/bad label directly from the measurements.

## Dataset

[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (red wine subset) from the UCI Machine Learning Repository: 1,599 Portuguese "Vinho Verde" red wines, 11 features, included in [`data/winequality-red.csv`](data/winequality-red.csv).

> Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T (license: CC BY 4.0)

## Method

1. Convert the quality score into the good/bad label.
2. Split the data: 80% training, 20% test (stratified, so both sets keep the same good/bad ratio).
3. Tune each model with a 5-fold cross-validated grid search (`GridSearchCV`).
4. Evaluate the best version of each model on the test set (accuracy, precision, recall, F1, confusion matrix).
5. Look at which measurements matter most (feature importance).

## Results

Test set: 320 wines.

| Model | Best hyperparameters | Accuracy | F1 (good) | F1 (bad) |
|---|---|---|---|---|
| **Random Forest** | `n_estimators=300`, `max_depth=None` | **0.81** | **0.82** | **0.80** |
| Gradient Boosting | `n_estimators=100`, `learning_rate=0.1`, `max_depth=5` | 0.80 | 0.81 | 0.79 |

Both models correctly classify about **4 wines out of 5**, with balanced performance on good and bad wines.

<p>
  <img src="figures/confusion_random_forest.png" width="45%" alt="Confusion matrix of the Random Forest model">
  <img src="figures/feature_importance.png" width="52%" alt="Feature importance of the Random Forest model">
</p>

**Alcohol**, **sulphates** and **volatile acidity** are the most important measurements: wines with more alcohol and sulphates, and less volatile acidity (a vinegar taste), tend to get better scores.

## Report

The original project report (in French): [random_forest_boosting.pdf](https://github.com/youneshiraji/wine-quality-prediction/files/14069590/random_forest_boosting.3.pdf).
Its numbers differ from the ones above, because the report measured the prediction of the exact score (3 to 8) rather than good/bad.

## How to run

```bash
pip install -r requirements.txt
python wine_quality.py
```

Results are printed in the terminal and the charts are saved in `figures/`.

## Project structure

```
data/winequality-red.csv   # dataset (";" separated)
wine_quality.py            # training, tuning, evaluation and charts
figures/                   # confusion matrices and feature importance
```

*Code comments are in French.*

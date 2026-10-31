"""Re-check the final model's stability with two cross-validation schemes.

Runs the tuned Elastic Net logistic regression (C ~ 0.62, l1_ratio = 0.6) with the
scaler inside a Pipeline, on all 303 patients, using:
  - 5-fold stratified cross-validation
  - Monte Carlo cross-validation (50 random 80/20 splits, ShuffleSplit)
Prints the mean, standard deviation and range of ROC AUC, recall and accuracy.
Usage: python validation_check.py
"""
import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

df = pd.read_csv("heart.csv")
X, y = df.drop("target", axis=1), df["target"]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(penalty="elasticnet", C=0.6158, l1_ratio=0.6,
                       solver="saga", max_iter=5000),
)

schemes = {
    "5-fold stratified": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    "Monte Carlo (50 x 80/20)": ShuffleSplit(n_splits=50, test_size=0.2, random_state=42),
}

for name, cv in schemes.items():
    for metric in ["roc_auc", "recall", "accuracy"]:
        scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
        print(f"{name:26s} {metric:9s} {scores.mean():.3f} ± {scores.std():.3f}"
              f"  (min {scores.min():.2f}, max {scores.max():.2f})")

# Heart Disease Classification with Regularised Logistic Regression

**A supervised binary-classification analysis predicting the presence of heart disease from clinical and physiological patient attributes. The model uses Logistic Regression with Elastic Net regularisation, tuned by stratified cross-validation against a recall-weighted objective to reflect the asymmetric cost structure of clinical screening.**

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![Python](https://img.shields.io/badge/Python-3.10+-blue.svg) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2-orange.svg) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-red.svg)

---

## Motivation

Confirmatory diagnosis of coronary heart disease typically requires invasive and expensive procedures such as angiography. A reliable non-invasive screening model — one that uses routinely-collected clinical measurements to identify patients warranting further investigation — would reduce both patient burden and downstream cost in the diagnostic pathway.

This analysis develops such a model using the UCI Heart Disease dataset. The work is positioned not as a demonstration of classification per se, but as an examination of the appropriate evaluation framework: in a screening context, the cost of a false negative (a missed case of disease) substantially exceeds the cost of a false positive (an unnecessary follow-up test). The model selection process and performance reporting are organised around this asymmetry rather than around aggregate accuracy.

---

## Data

The analysis uses the UCI Heart Disease dataset, comprising **14 attributes** across 303 patient records. The target variable indicates the presence (1) or absence (0) of heart disease as established through subsequent confirmatory testing.

The thirteen predictor variables are: age, sex, chest pain type (4 categories), resting blood pressure, serum cholesterol, fasting blood sugar (binary, > 120 mg/dl), resting electrocardiographic results (3 categories), maximum heart rate achieved during exercise, exercise-induced angina (binary), `oldpeak` (ST depression induced by exercise relative to rest), slope of the peak exercise ST segment, number of major vessels coloured by fluoroscopy, and the thalassaemia indicator.

*Source: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease).*

---

## Method

1. **Exploratory analysis.** Correlation matrices and target-conditional distribution plots were generated across the thirteen predictors to identify candidate informative features and to verify class balance.
2. **Preprocessing.** A `StandardScaler` transformation was embedded inside a `Pipeline` to ensure that scaling parameters were fitted on training folds only, preventing information leakage during cross-validation.
3. **Model specification.** Logistic Regression with an **Elastic Net** penalty, which combines L1 and L2 regularisation and is therefore appropriate when correlated predictors and feature-selection pressure coexist.
4. **Hyperparameter search.** `GridSearchCV` over the regularisation strength (`C`) and the L1–L2 mixing ratio (`l1_ratio`), evaluated under stratified K-fold cross-validation. The scoring objective was recall-weighted to reflect the clinical cost asymmetry.
5. **Evaluation.** Held-out test set evaluation reporting per-class precision, recall, F1-score, overall accuracy, and the confusion matrix.
6. **Interpretation.** Model coefficients were inspected at their final scaled values and ranked by absolute magnitude to identify the clinical predictors most strongly associated with the disease outcome.

---

## Results

Performance on the held-out test set (n = 31):

| Metric | Class 0 (no disease) | Class 1 (disease) |
|---|---|---|
| Precision | 0.86 | 0.82 |
| Recall | 0.80 | **0.88** |
| F1-score | 0.83 | 0.85 |
| Support | 15 | 16 |

**Overall accuracy: 0.84.** Macro-averaged and weighted-averaged F1 scores are both 0.84, indicating that the model performs comparably across the two classes despite the marginal class imbalance.

The model identifies 88% of patients with heart disease in the test set, with a corresponding precision of 0.82 on the positive class. This recall figure is the primary performance metric for a screening application; the precision figure indicates the rate at which positive predictions warrant further clinical investigation.

---

## Discussion

### Selection of the evaluation metric

The conventional reporting of accuracy alone is inadequate in this setting. A model that attained 84% accuracy through high specificity (correctly identifying healthy patients) but low sensitivity (missing patients with disease) would represent a substantially worse clinical tool than one with the same headline accuracy but higher recall on Class 1. The decision to tune against a recall-weighted objective during cross-validation, rather than against accuracy or F1, follows directly from this reasoning. Reporting accuracy alongside the disaggregated per-class metrics is intended to make the trade-off explicit rather than to invoke accuracy as a sufficient summary.

### Choice of Elastic Net over alternative penalties

Several predictors in the dataset are clinically correlated — maximum heart rate achieved and exercise-induced angina, for instance, both index exercise tolerance. Under such correlation structure, an L1 (Lasso) penalty tends to select arbitrarily from among correlated predictors, while an L2 (Ridge) penalty retains all predictors but shrinks their coefficients toward one another, complicating coefficient-level interpretation. Elastic Net combines the sparsity-inducing behaviour of L1 with the grouping behaviour of L2, and `GridSearchCV` over `l1_ratio` allows the data to determine the appropriate balance rather than imposing it a priori.

### Coefficient interpretability

A deliberate consequence of using Logistic Regression rather than a tree ensemble or neural classifier is that the fitted coefficients retain a direct probabilistic interpretation. Each coefficient, in the scaled feature space, expresses the change in log-odds of disease per one-standard-deviation change in the corresponding predictor. This is a meaningful property in a clinical setting, where the model's outputs must be defensible to a physician and where transparent associations between input features and risk are themselves of clinical interest. A black-box classifier with marginally higher recall would not necessarily be the preferred choice in this domain.

---

## Limitations

- **Sample size.** The UCI dataset contains 303 records and the held-out test set contains 31. Confidence intervals around the reported metrics are therefore wide; reproducing this work on a larger contemporary dataset would be the natural next step.
- **Geographic and demographic specificity.** The dataset originates from four clinical sites (Cleveland, Hungary, Switzerland, Long Beach VA) and the Cleveland subset is the most commonly used. Generalisation to populations with different demographic, dietary, or comorbidity profiles is not guaranteed.
- **Definition of the target.** The binary target conflates several distinct manifestations of coronary disease. A multi-class formulation following the original five-level severity scale would carry more clinical information at the cost of a smaller per-class sample.
- **Threshold not tuned post-hoc.** The model uses the default 0.5 decision threshold. In a deployed screening tool, the threshold should be tuned against the operational cost ratio of false negatives to false positives — an exercise that requires institutional context absent from the academic dataset.
- **No external validation.** Cross-validation was performed within a single dataset; performance on an independent cohort has not been assessed.

---

## Project structure

```
Heart_Disease_Diagnostic/
├── Heart_Disease_Classification.ipynb    # End-to-end analysis notebook
├── heart.csv                             # UCI Heart Disease dataset
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Reproducibility

```bash
git clone https://github.com/Rupali-Gauravaram/Heart_Disease_Diagnostic.git
cd Heart_Disease_Diagnostic
pip install -r requirements.txt
jupyter notebook Heart_Disease_Classification.ipynb
```

All randomised steps in the notebook are seeded; outputs are deterministic.

---

## Author

**Rupali Gauravaram** — Climate Tech ML Engineer, founder of [Bengaluru Quorum](https://linkedin.com/company/bengaluru-quorum). MSc Climate Resilience & Environmental Sustainability (University of Liverpool, 2024). Advanced AI/ML certification, IIT Roorkee (anticipated May 2026).

[LinkedIn](https://linkedin.com/in/rupali99) · [GitHub](https://github.com/Rupali-Gauravaram) · [Blog: Chai & Code](https://chaiandcode.wordpress.com)

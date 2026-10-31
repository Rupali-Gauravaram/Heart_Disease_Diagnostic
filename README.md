# Heart Disease Classification with Regularised Logistic Regression

**I built a model that predicts whether a patient has heart disease from clinical measurements. It uses Logistic Regression with Elastic Net regularisation, tuned with cross-validation and judged mainly on recall, because in medical screening a missed case costs far more than a false alarm.**

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![Python](https://img.shields.io/badge/Python-3.10+-blue.svg) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2-orange.svg) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-red.svg)

---

## Motivation

Confirming coronary heart disease usually needs invasive and expensive tests such as angiography. A reliable screening model that uses routine clinical measurements to flag patients for further tests would reduce both the burden on patients and the cost.

This project builds such a model on the UCI Heart Disease dataset. My focus was on how to evaluate it properly. In screening, a false negative (a missed case) is much worse than a false positive (an unnecessary follow-up test). So I chose and reported the model around that difference, not around overall accuracy.

---

## Data

The UCI Heart Disease dataset has **14 attributes** for **303 patients**. The target shows whether heart disease is present (1) or absent (0), as confirmed by later testing.

**The thirteen features are:** age, sex, chest pain type (4 categories), resting blood pressure, serum cholesterol, fasting blood sugar (above 120 mg/dl or not), resting ECG results (3 categories), maximum heart rate during exercise, exercise-induced angina (yes or no), `oldpeak` (ST depression during exercise compared with rest), slope of the peak exercise ST segment, number of major vessels coloured by fluoroscopy, and the thalassaemia indicator.

*Source: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease).*

---

## Method

1. **Exploratory analysis.** Correlation matrices and distribution plots split by the target, to find useful features and check class balance.
2. **Preprocessing.** A `StandardScaler` fitted on the training set only and then applied to the test set, so nothing from the test set leaks into training. (It was fitted once before the grid search, not inside a `Pipeline`, so the cross-validation folds share the same scaling. A `Pipeline` would be the stricter set-up and is listed under next steps.)
3. **Model.** Logistic Regression with an **Elastic Net** penalty, which combines L1 and L2 regularisation. It suits data with correlated features where some feature selection is also useful.
4. **Tuning.** `GridSearchCV` over the penalty type (L1, L2, Elastic Net), the regularisation strength (`C`) and the L1/L2 mix (`l1_ratio`), using 5-fold stratified cross-validation (scikit-learn's default for classifiers) and scored on accuracy, the default. The best setting was Elastic Net with `C ≈ 0.62` and `l1_ratio = 0.6`.
5. **Evaluation.** On a held-out test set: precision, recall and F1 for each class, overall accuracy, and the confusion matrix.
6. **Interpretation.** I ranked the model's coefficients by size to see which clinical features are most strongly linked to the outcome.

---

## Results

Performance on the held-out test set (31 patients):

| Metric | Class 0 (no disease) | Class 1 (disease) |
|---|---|---|
| Precision | 0.86 | 0.82 |
| Recall | 0.80 | **0.88** |
| F1-score | 0.83 | 0.85 |
| Support | 15 | 16 |

**Overall accuracy: 0.84.** The macro and weighted F1 scores are both 0.84, so the model performs similarly on both classes.

The model finds 88% of the patients with heart disease in the test set, with a precision of 0.82 on that class. Recall is the main measure for a screening tool. Precision shows how often a positive prediction is worth following up.

---

## Validation: how stable are these numbers?

The test set above has only 31 patients, so I re-checked the final model settings (Elastic Net, `C ≈ 0.62`, `l1_ratio = 0.6`, with the scaler inside a `Pipeline`) using two cross-validation schemes on all 303 patients (`validation_check.py` reproduces these numbers):

| Validation method | ROC AUC | Recall (disease) | Accuracy |
|---|---|---|---|
| 5-fold stratified cross-validation | 0.891 ± 0.049 | 0.915 ± 0.023 | 0.842 ± 0.045 |
| Monte Carlo cross-validation (50 random 80/20 splits) | 0.896 ± 0.030 | 0.883 ± 0.060 | 0.826 ± 0.040 |

Both methods agree on the average, so the result is stable. What Monte Carlo cross-validation adds is the spread: depending on which patients land in the test set, recall on a single split ranges from **0.73 to 0.97** and accuracy from **0.72 to 0.92**. The single test-set result reported above is one draw from that range.

## Compared with Azure AutoML

I later trained the same dataset with **Azure Machine Learning Automated ML**, which searched dozens of scaler + algorithm combinations and deployed the best one as a real-time endpoint. Its best model (XGBoost) reached a weighted AUC of **0.906**, about 0.015 above this model, which is well inside the fold-to-fold spread above (±0.03 to ±0.05). In practice the two are tied, and this model keeps two advantages for screening: higher recall and coefficients a clinician can read.

The deployed AutoML version, with its endpoint and screenshots, is in [azure-automl-heart-disease](https://github.com/Rupali-Gauravaram/azure-automl-heart-disease).

---

## Interpretation

### Choosing the metric

Accuracy alone is not enough here. A model could reach 84% accuracy by correctly identifying healthy patients while missing many sick ones, and that would be a much worse clinical tool than one with the same accuracy and higher recall on Class 1. That is why I report recall on the disease class as the main measure, with accuracy next to the per-class numbers so the trade-off is visible. (The grid search itself was scored on accuracy; tuning directly for recall is one of the next steps.)

### Why Elastic Net

Some features in this dataset are related. Maximum heart rate and exercise-induced angina, for example, both reflect exercise tolerance. With related features, L1 (Lasso) tends to pick one almost at random, while L2 (Ridge) keeps them all but shrinks their coefficients together, which makes them harder to read. Elastic Net combines the two, and searching over `l1_ratio` lets the data decide the balance.

### Readable coefficients

Using Logistic Regression instead of a tree ensemble or a neural network keeps the coefficients easy to interpret. Each one shows how the log-odds of disease change when that feature changes by one standard deviation. This matters in a clinical setting, where a doctor needs to understand why the model flags a patient. A black-box model with slightly higher recall would not necessarily be the better choice.

---

## Limitations

- **Single small test set.** As the validation section shows, one 31-patient test split can swing recall between 0.73 and 0.97, so the cross-validated averages are the more reliable figures.
- **Next steps.** Put the scaler inside a `Pipeline` for the grid search, score the search on recall directly, and tune the decision threshold.
- **Sample size.** The dataset has 303 records and the test set has 31, so the reported numbers have wide uncertainty. Repeating this on a larger, more recent dataset is the natural next step.
- **Where the data comes from.** The data was collected at four clinical sites (Cleveland, Hungary, Switzerland, Long Beach VA), and the Cleveland subset is the most commonly used. The results may not carry over to populations with different demographics, diets, or other conditions.
- **The target.** The yes/no target combines several forms of coronary disease. Using the original five-level severity scale would keep more clinical detail, but with fewer examples per class.
- **Decision threshold.** The model uses the default 0.5 threshold. In a real screening tool, the threshold should be set from the actual cost of a missed case compared with a false alarm, which needs information this dataset does not have.

---

## Repository structure

```
Heart_Disease_Diagnostic/
├── Heart_Disease_Classification.ipynb    # The full analysis notebook
├── heart.csv                             # UCI Heart Disease dataset
├── validation_check.py                   # 5-fold vs Monte Carlo cross-validation check
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Reproduction

```bash
git clone https://github.com/Rupali-Gauravaram/Heart_Disease_Diagnostic.git
cd Heart_Disease_Diagnostic
pip install -r requirements.txt
jupyter notebook Heart_Disease_Classification.ipynb
```

All random steps in the notebook use a fixed seed, so the outputs are the same on every run.

---

## Author

**Rupali Gauravaram**. MSc Climate Resilience & Environmental Sustainability (University of Liverpool, 2024). Advanced Certification in Data Science & AI (IIT Roorkee).

[LinkedIn](https://linkedin.com/in/rupali99) · [GitHub](https://github.com/Rupali-Gauravaram) · [Blog: Chai & Code](https://chaiandcode.wordpress.com)

# Heart Disease Classification using Logistic Regression

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) ![Python](https://img.shields.io/badge/Python-3.10+-blue.svg) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2-orange.svg) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-red.svg)

A professional Machine Learning workflow for predicting heart disease from patient clinical data, with deliberate emphasis on **Hyperparameter Tuning**, **Feature Importance**, and **clinical-grade Precision/Recall trade-offs** — not just raw accuracy.

## Results

On the held-out test set (UCI Heart Disease, n = 31):

| Metric | Class 0 (no disease) | Class 1 (disease) |
|---|---|---|
| Precision | 0.86 | 0.82 |
| Recall | 0.80 | **0.88** |
| F1-score | 0.83 | 0.85 |
| Accuracy (overall) | **0.84** | |

**Clinical framing:** in a screening context, false negatives (missing a true case) are costlier than false positives (sending a healthy patient for further tests). The model is tuned to favour **recall on Class 1 (0.88)** — it catches 88% of patients who actually have heart disease, at the cost of slightly more false positives. This is the right trade-off for early-screening tooling, not the wrong one.

## 1. Project Overview
The goal is to create a classification model that predicts whether a patient has heart disease.

**Key Components:**
* **Exploratory Data Analysis:** Visualizing correlations and class distributions to understand physiological predictors.
* **Data Preprocessing:** Implementation of a standardized scaling pipeline to prevent data leakage.
* **Model Optimization:** Utilizing `GridSearchCV` with Elastic Net regularization to find the most robust Logistic Regression parameters.
* **Inference Analysis:** Interpreting model coefficients to determine which clinical features most strongly influence heart disease risk.

## 2. Data

This database contains 14 physical attributes based on physical testing of a patient. Blood samples are taken and the patient also conducts a brief exercise test. The 'Target' field refers to the presence of heart disease in the patient. It is integer (0 for no presence, 1 for presence). In general, to confirm 100% if a patient has heart disease can be quite an invasive process, so if we can create a model that accurately predicts the likelihood of heart disease, we can help avoid expensive and invasive procedures.

## Dataset attributes

* age
* sex
* chest pain type (4 values)
* resting blood pressure
* serum cholestoral in mg/dl
* fasting blood sugar > 120 mg/dl
* resting electrocardiographic results (values 0,1,2)
* maximum heart rate achieved
* exercise induced angina
* oldpeak = ST depression induced by exercise relative to rest
* the slope of the peak exercise ST segment
* number of major vessels (0-3) colored by flourosopy
* thal: 3 = normal; 6 = fixed defect; 7 = reversable defect
* target:0 for no presence of heart disease, 1 for presence of heart disease

*Source: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)*

## 3. Setup and Installation

**Clone the Repository**
   ```bash
   git clone https://github.com/Rupali-Gauravaram/Heart_Disease_Diagnostic.git
   cd Heart_Disease_Diagnostic
   ```

**Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

**Run the Notebook**
   ```bash
   jupyter notebook Heart_Disease_Classification.ipynb
   ```

---

## Method

* **EDA:** correlation matrix, class distribution, distribution-by-target plots for the 13 predictors.
* **Preprocessing:** `StandardScaler` inside a `Pipeline` to prevent train/test leakage.
* **Modelling:** Logistic Regression with **Elastic Net** penalty.
* **Hyperparameter search:** `GridSearchCV` over `C`, `l1_ratio`, with stratified K-fold cross-validation. Scoring optimised for recall to reflect the clinical use case.
* **Evaluation:** confusion matrix, per-class precision/recall/F1, ROC-AUC.
* **Interpretation:** model coefficients ranked by absolute magnitude to surface the strongest clinical predictors.

## Author

**Rupali Gauravaram** — Climate Tech ML Engineer, founder of [Bengaluru Quorum](https://linkedin.com/company/bengaluru-quorum). Currently completing Advanced AI/ML certification at IIT Roorkee (May 2026).

[LinkedIn](https://linkedin.com/in/rupali99) · [GitHub](https://github.com/Rupali-Gauravaram) · [Blog: Chai & Code](https://chaiandcode.wordpress.com)
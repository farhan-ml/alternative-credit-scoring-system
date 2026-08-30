# Alternative Credit Scoring System for Unbanked People

An end-to-end machine learning project that explores alternative financial and behavioral data for credit-risk classification when traditional banking history is limited.

## Overview

Traditional credit scoring often depends heavily on formal financial information such as credit history, bank records, and previous institutional borrowing.

People with limited or no traditional banking history can therefore face difficulties when accessing financial services.

This project explores whether alternative financial and behavioral indicators can be used to support credit-risk assessment through machine learning.

The system uses features such as income, expenses, digital wallet information, payment behavior, and loan history to build classification models.

---

## Problem Statement

Many individuals have limited traditional financial records, making conventional credit assessment difficult.

The goal of this project is to investigate an alternative machine learning approach that uses available financial and behavioral indicators to classify applicants according to the provided target variable.

### Key Problem

> How can alternative financial and behavioral information be used to support credit-risk classification for people with limited traditional banking history?

---

## Objectives

* Analyze alternative financial data.
* Understand the dataset and target variable.
* Clean and preprocess the data.
* Engineer useful financial features.
* Build machine learning classification models.
* Compare multiple algorithms.
* Evaluate models using multiple metrics.
* Apply cross-validation.
* Perform hyperparameter tuning.
* Investigate potential data leakage.
* Select a suitable final model based on evidence.

---

## Dataset

The dataset contains **2,019 records and 9 columns**.

### Features

| Feature                 | Description                    |
| ----------------------- | ------------------------------ |
| `monthly_income`        | Applicant's monthly income     |
| `monthly_expense`       | Applicant's monthly expenses   |
| `age`                   | Applicant age                  |
| `has_smartphone`        | Smartphone ownership indicator |
| `has_wallet`            | Digital wallet availability    |
| `avg_wallet_balance`    | Average digital wallet balance |
| `on_time_payment_ratio` | Ratio of payments made on time |
| `num_loans_taken`       | Number of loans taken          |
| `target`                | Classification target          |

> The exact business meaning of target classes should only be stated when confirmed from the authoritative dataset documentation.

---

## Machine Learning Pipeline

```text
Data
 ↓
Data Understanding
 ↓
Data Cleaning
 ↓
Feature Engineering
 ↓
Preprocessing
 ↓
Train/Test Split
 ↓
Baseline Models
 ↓
Cross-Validation
 ↓
Hyperparameter Tuning
 ↓
Model Comparison
 ↓
Error Analysis
 ↓
Final Model Selection
```

---

## Algorithms

### Logistic Regression

Used as an interpretable baseline classification model.

### Random Forest

Used to model nonlinear relationships and interactions between alternative financial features.

### XGBoost

Used as a gradient-boosting model for more complex nonlinear relationships.

---

## Feature Engineering

The project considers financial relationships rather than relying only on raw variables.

Examples include relationships between:

* Income and expenses
* Payment behavior
* Wallet balance
* Loan activity

Feature engineering is performed before model training through the project preprocessing pipeline.

---

## Model Evaluation

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Accuracy alone is not considered sufficient for evaluating a credit-risk classification model.

Precision and recall are particularly useful for understanding different types of classification errors.

---

## Data Leakage Investigation

Because unusually high model performance can sometimes indicate a dataset or evaluation problem, a dedicated leakage-checking notebook is included.

The investigation checks:

* Missing values
* Duplicate records
* Duplicate feature rows
* Numeric feature relationships
* Feature/target relationships
* Single-feature predictive performance
* Target patterns

A highly predictive feature is treated as a warning sign and investigated rather than automatically removed.

---

## Results

Final results should be reported from the actual experiment.

| Model               | Accuracy | Precision | Recall | F1      | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -:      | ------: |
| Logistic Regression | 0.863861 |  0.853933 |0.839779|0.846797 | 0.908406|
| Random Forest       | 0.881188 | 0.884393  |0.845304|0.864407 | 0.923717|
| XGBoost             | 0.888614 | 0.890805  |0.856354|0.873239 | 0.919084|

### Important

No performance number is claimed without experimental evidence.

If unusually high performance is observed, the result should be investigated for leakage, target construction issues, duplicates, or other dataset problems before presenting it as evidence of real-world performance.

---

## Error Analysis

The project examines classification errors using the confusion matrix.

```text
                    Predicted
                 0           1

Actual 0        TN          FP

Actual 1        FN          TP
```

### False Positive

An observation from class 0 is predicted as class 1.

### False Negative

An observation from class 1 is predicted as class 0.

In a real credit-risk application, the business cost of these errors would need to be defined before choosing an operating threshold.

---

## Project Structure

```text
alternative-credit-scoring-system/
│
├── data/
├── notebooks/
├── src/
├── models/
├── reports/
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/farhan-ml/alternative-credit-scoring-system.git
```

Open the project:

```bash
cd alternative-credit-scoring-system
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Notebooks

Start Jupyter:

```bash
jupyter notebook
```

Open the notebooks in the following order:

```text
01_data_analysis.ipynb
02_preprocessing.ipynb
03_model_training.ipynb
04_data_leakage_check.ipynb
```

---

## Run Python Scripts

From the project root:

```bash
python src/train_logistic_regression.py
```

```bash
python src/train_random_forest.py
```

```bash
python src/train_xgboost.py
```

```bash
python src/cross_validation.py
```

```bash
python src/tune_random_forest.py
```

```bash
python src/tune_xgboost.py
```

```bash
python src/final_model_comparison.py
```

---

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Matplotlib
* Jupyter Notebook
* Joblib
* Git
* GitHub

---

## Limitations

This project is a machine-learning prototype and should not be treated as a production lending decision system.

Important limitations include:

* Dataset representativeness
* Dataset size
* Target-definition uncertainty
* Potential bias
* Lack of external validation
* Lack of fairness testing
* Need for probability calibration
* Need for production monitoring
* Regulatory and financial compliance requirements

---

## Future Improvements

* Use larger real-world datasets.
* Validate the model on an independent external dataset.
* Define the target using verified credit outcomes.
* Perform fairness and bias analysis.
* Calibrate predicted probabilities.
* Optimize the decision threshold according to business costs.
* Add model explainability.
* Monitor data and model drift.
* Add human review for uncertain cases.
* Validate the system against real lending outcomes.

---

## Responsible ML Considerations

Credit scoring can directly affect people's access to financial services.

A production system should therefore consider:

* Fairness
* Transparency
* Explainability
* Privacy
* Data security
* Regulatory requirements
* Human oversight

Model accuracy alone should not determine whether a credit decision system is suitable for deployment.

---

## Author

**Muhammad Farhan**

Data Analyst & Machine Learning Developer

GitHub:
https://github.com/farhan-ml

---

## Disclaimer

This project is developed for educational and machine-learning engineering purposes.

It is not financial advice and should not be used to make real lending decisions without appropriate validation, governance, fairness assessment, security controls, human oversight, and regulatory compliance.

# 💳 CreditLens: Alternative Credit Scoring for Unbanked People

**Explainable machine learning that scores creditworthiness from income, digital-wallet activity and payment behaviour, with no bank credit history required.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://alternative-credit-scoring-system-baphvbomgscmcupv8jjz2t.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-1F9D66)
![Explainable AI](https://img.shields.io/badge/Explainability-SHAP-C08A28)
![License](https://img.shields.io/badge/License-MIT-blue)

**[▶ Try the live app](https://alternative-credit-scoring-system-baphvbomgscmcupv8jjz2t.streamlit.app/)**

<!-- Add a screenshot: save it as docs/screenshot.png, then remove these comment markers
![CreditLens screenshot](docs/screenshot.png)
-->

> **Note:** The Streamlit app may be asleep when you open it. Click "wake up" and wait a few seconds.

---

## Why this project

Many financially active people, such as shopkeepers, freelancers and daily-wage earners, are refused credit only because they have no formal bank record. CreditLens tests whether alternative behavioural signals can stand in for a credit file: **monthly income, spending, wallet balance, payment punctuality and loan history.**

## What it does

- Takes an applicant's profile and predicts **credit risk with XGBoost**.
- Converts the risk probability into a bureau-style **0 to 1000 credit score**.
- Explains every result with **SHAP**: the top 5 factors, each marked "Increases risk" or "Reduces risk".
- Shows a **suggested action** (Approve, Manual Review or Decline), clearly labelled as a suggestion for a human loan officer.
- Generates a **downloadable PDF report** for each applicant.

## Results

Evaluated on a stratified 80/20 split (2,019 records, 404 in the test set, `random_state=42`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 86.39% | 85.39% | 83.98% | 84.68% | 90.84% |
| Decision Tree | 81.44% | 79.12% | 79.56% | 79.34% | 81.26% |
| Random Forest | 88.12% | 88.44% | 84.53% | 86.44% | **92.37%** |
| **XGBoost (final)** | **88.86%** | **89.08%** | **85.64%** | **87.32%** | 91.91% |

XGBoost was chosen for the best accuracy and F1. Random Forest has a slightly higher ROC-AUC.

**Robustness check.** 5-fold stratified cross-validation with the same XGBoost settings gives **88.2% ± 1.2 accuracy**, **86.7% ± 1.4 F1** and **92.2% ± 1.5 ROC-AUC**, so the hold-out result is not a lucky split.

**Confusion matrix (XGBoost, test set):**

| | Predicted low risk | Predicted high risk |
|---|---|---|
| **Actual low risk** | 204 | 19 |
| **Actual high risk** | 26 | 155 |

Train accuracy is 94.7% against 88.9% on test, a modest generalisation gap.

> ⚠️ **Read this before quoting the numbers.** The dataset is a simplified, **synthetic proxy** (see [Data and honest limitations](#data-and-honest-limitations)). These scores show the pipeline works. They are **not** evidence of real-world lending accuracy.

## Score design

```
credit_score = (1 − risk_probability) × 1000
```

| Score | Risk category | Suggested action |
|---|---|---|
| 750 – 1000 | 🟢 Low risk | Approve |
| 500 – 749 | 🟠 Medium risk | Manual review |
| 0 – 499 | 🔴 High risk | Decline |

## Features

| Input | Description |
|---|---|
| `monthly_income`, `monthly_expense` | Applicant's income and spending |
| `age` | Applicant age |
| `has_smartphone`, `has_wallet` | Digital access (0/1) |
| `avg_wallet_balance` | Average digital-wallet balance |
| `on_time_payment_ratio` | Share of past payments made on time |
| `num_loans_taken` | Number of previous loans |

Four engineered ratio features are added: `expense_ratio`, `disposable_income`, `wallet_income_ratio` and `saving_ratio`. On this data, `wallet_income_ratio`, `num_loans_taken` and `on_time_payment_ratio` carry the most SHAP weight overall.

## Data and honest limitations

I treat these as part of the result, not a footnote.

- **Synthetic proxy data.** The 2,019 records are not real Easypaisa, JazzCash or bureau data.
- **Leakage found and corrected.** Early models scored 98 to 99%. Single-feature tests showed the labels were almost deterministic (`on_time_payment_ratio` alone reached 94%). Controlled noise was added to the dominant features and a small share of labels was flipped, which brought accuracy down to a realistic 81 to 89%. This means the final accuracy reflects the *noisy synthetic* data, not real-world performance.
- **Age disparity (open fairness issue).** Applicants aged 25 and under are predicted high-risk about **87%** of the time, against about **34 to 42%** for older groups. The labels in the dataset show the same pattern (about 85% high-risk for the youngest group), so the gap comes from the data and is not created by the model. Removing `age` changes cross-validated ROC-AUC by almost nothing (92.2% → 92.2%), so dropping it is the planned fix.
- **No regulatory review.** No State Bank of Pakistan fintech review has been done.
- **No production security.** There is no authentication, encryption or audit logging.

**This is an academic and portfolio prototype. Do not use it for real lending decisions.**

## Run it locally

```bash
git clone https://github.com/farhan-ml/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

`xgboost_model.pkl` must sit in the same folder as `app.py`. The model was saved with `joblib`, so install the same `xgboost` version you trained with.

## Project structure

```
├── app.py                         # Streamlit app (form, score gauge, SHAP, PDF report)
├── Alternative_Credit_Scoring_System_for_Unbanked_People.ipynb   # EDA, features, training, evaluation
├── data_for_training.csv          # Training data (2,019 rows, 9 columns)
├── xgboost_model.pkl              # Trained final model
├── CreditLens_Documentation.pdf   # Full project documentation
├── requirements.txt
├── LICENSE
└── README.md
```

## Tech stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn · Streamlit · ReportLab · Joblib · Git/GitHub

Hosting: Streamlit Community Cloud (free, no card, no server setup). Render, Replit, Railway and Vercel were evaluated first. Details are in the documentation PDF.

## Roadmap

- [ ] Drop `age` and re-run the fairness audit
- [ ] Validate on real mobile-wallet transaction data
- [ ] Add hyperparameter tuning and probability calibration
- [ ] Add authentication and audit logging
- [ ] Extend fairness testing to more attributes when data allows

## Team

**Team 55:** M Farhan · Annum Nisar · Sheeraz Ahmad Ansari · Abrish Rizwan

## License

[MIT](LICENSE)

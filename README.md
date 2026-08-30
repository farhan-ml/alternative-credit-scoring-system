# CreditLens - Alternative Credit Scoring App

## How to run
1. pip install -r requirements.txt
2. Make sure xgboost_model.pkl is in the same folder as app.py
3. streamlit run app.py

Final model: XGBoost
Score range: 0-1000 (like FICO/credit bureau scores)
- 750-1000: Low Risk
- 500-749: Medium Risk
- 0-499: High Risk

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle
from io import BytesIO
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# STEP 1 - Page setup and colors
# ============================================================
# I picked a navy blue + gold color combo 

st.set_page_config(page_title="CreditLens", page_icon="💳", layout="wide")

NAVY = "#10263B"
GOLD = "#C08A28"
BG = "#F5F6F8"
TEXT = "#16202A"
GREY = "#65707D"
GREEN = "#1F9D66"
ORANGE = "#D98C22"
RED = "#C0392B"

# Streamlit theme.
st.markdown(f"""
<style>
    .stApp {{ background-color: {BG}; }}
    section[data-testid="stSidebar"] {{ background-color: {NAVY}; }}
    section[data-testid="stSidebar"] * {{ color: white !important; }}
    section[data-testid="stSidebar"] input {{ background-color: #1A3450 !important; color: white !important; }}
    section[data-testid="stSidebar"] button {{
        background-color: {GOLD} !important;
        color: {NAVY} !important;
        font-weight: 600;
        border: none !important;
    }}
    .factor-row {{
        display: flex;
        justify-content: space-between;
        padding: 10px 0;
        border-bottom: 1px solid #eee;
    }}
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)


# STEP 2 - Load the trained model
# ============================================================
# @st.cache_resource makes sure the model only loads once,
# not every time the user clicks a button.

@st.cache_resource
def load_model():
    model = joblib.load("xgboost_model.pkl")
    explainer = shap.TreeExplainer(model)
    return model, explainer

model, explainer = load_model()

# this list has to be in the SAME order the model was trained on
feature_names = [
    "monthly_income", "monthly_expense", "age", "has_smartphone", "has_wallet",
    "avg_wallet_balance", "on_time_payment_ratio", "num_loans_taken",
    "expense_ratio", "disposable_income", "wallet_income_ratio", "saving_ratio",
]

# nicer names to show on screen instead of raw column names
nice_names = {
    "monthly_income": "Monthly Income",
    "monthly_expense": "Monthly Expense",
    "age": "Age",
    "has_smartphone": "Has Smartphone",
    "has_wallet": "Has Digital Wallet",
    "avg_wallet_balance": "Avg. Wallet Balance",
    "on_time_payment_ratio": "On-Time Payment Ratio",
    "num_loans_taken": "Previous Loans Taken",
    "expense_ratio": "Expense Ratio",
    "disposable_income": "Disposable Income",
    "wallet_income_ratio": "Wallet-to-Income Ratio",
    "saving_ratio": "Saving Ratio",
}


# STEP 3 - Helper functions

def make_feature_row(income, expense, age, has_phone, has_wallet, wallet_bal, on_time, loans):
    expense_ratio = expense / income
    disposable_income = income - expense
    wallet_income_ratio = wallet_bal / income
    saving_ratio = disposable_income / income

    row = {
        "monthly_income": income,
        "monthly_expense": expense,
        "age": age,
        "has_smartphone": int(has_phone),
        "has_wallet": int(has_wallet),
        "avg_wallet_balance": wallet_bal,
        "on_time_payment_ratio": on_time,
        "num_loans_taken": loans,
        "expense_ratio": expense_ratio,
        "disposable_income": disposable_income,
        "wallet_income_ratio": wallet_income_ratio,
        "saving_ratio": saving_ratio,
    }
    # put the columns in the same order the model expects
    return pd.DataFrame([row])[feature_names]


def probability_to_score(risk_probability):
    # higher score = lower risk, on a 0-1000 scale 
    risk_probability = float(risk_probability)
    return round((1 - risk_probability) * 1000, 1)


def score_to_risk_label(score):
    if score >= 750:
        return "Low Risk", GREEN
    elif score >= 500:
        return "Medium Risk", ORANGE
    else:
        return "High Risk", RED


def get_recommendation(risk_label):
    # this is just a SUGGESTION based on the risk category 
    # loan officer should always make the final decision, not this app
    if risk_label == "Low Risk":
        return "Suggested action: Approve"
    elif risk_label == "Medium Risk":
        return "Suggested action: Manual Review"
    else:
        return "Suggested action: Decline"


def draw_score_gauge(score, color):
    # it's a few steps: draw 3 colored zones, then draw a needle pointing at the score.
    # score is on a 0-1000 scale, so we divide by 10 everywhere to get a 0-100 angle
    score_pct = score / 10  # convert 0-1000 score into a 0-100 percentage for the angle math

    fig, ax = plt.subplots(figsize=(4, 2.4))
    fig.patch.set_alpha(0)

    zones = [(0, 500, RED), (500, 750, ORANGE), (750, 1000, GREEN)]
    for start, end, zone_color in zones:
        angle_start = 180 - (end / 1000 * 180)
        angle_end = 180 - (start / 1000 * 180)
        wedge = Wedge((0, 0), 1, angle_start, angle_end, width=0.3, facecolor=zone_color, alpha=0.25)
        ax.add_patch(wedge)

    # needle
    needle_angle = np.radians(180 - (score_pct / 100 * 180))
    x_end = 0.8 * np.cos(needle_angle)
    y_end = 0.8 * np.sin(needle_angle)
    ax.plot([0, x_end], [0, y_end], color=NAVY, linewidth=3)
    ax.add_patch(Circle((0, 0), 0.05, facecolor=NAVY))

    ax.text(-1.05, -0.15, "0", fontsize=10, color=GREY, ha="center")
    ax.text(1.05, -0.15, "1000", fontsize=10, color=GREY, ha="center")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.3, 1.2)
    ax.axis("off")
    return fig


def make_pdf_report(customer_name, inputs, score, risk_label, risk_probability, top_factors, recommendation):
    # building the PDF line by line, this is simple but works fine
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 60

    pdf.setFillColorRGB(0.06, 0.15, 0.23)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, y, "CreditLens - Credit Scoring Report")
    y -= 20
    pdf.setFont("Helvetica", 9)
    pdf.setFillColorRGB(0.3, 0.3, 0.3)
    pdf.drawString(50, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    y -= 20
    pdf.setFont("Helvetica-Bold", 11)
    pdf.setFillColorRGB(0, 0, 0)
    pdf.drawString(50, y, f"Customer Name: {customer_name}")
    y -= 30

    pdf.setFillColorRGB(0, 0, 0)
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Applicant Details")
    y -= 20
    pdf.setFont("Helvetica", 10)
    for key, value in inputs.items():
        label = nice_names.get(key, key)
        pdf.drawString(50, y, f"{label}: {value}")
        y -= 16

    y -= 15
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Result")
    y -= 20
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, f"Credit Score: {score} / 1000")
    y -= 16
    pdf.drawString(50, y, f"Risk Category: {risk_label}")
    y -= 16
    pdf.drawString(50, y, f"Risk Probability: {risk_probability*100:.1f}%")
    y -= 16
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(50, y, recommendation)
    y -= 12
    pdf.setFont("Helvetica-Oblique", 8)
    pdf.setFillColorRGB(0.4, 0.4, 0.4)
    pdf.drawString(50, y, "(Suggestion only - a human loan officer should make the final decision)")
    pdf.setFillColorRGB(0, 0, 0)
    y -= 30

    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Top Contributing Factors")
    y -= 20
    pdf.setFont("Helvetica", 10)
    for label, direction in top_factors:
        pdf.drawString(50, y, f"- {label}: {direction}")
        y -= 16

    y -= 20
    pdf.setFont("Helvetica-Oblique", 8)
    pdf.setFillColorRGB(0.4, 0.4, 0.4)
    pdf.drawString(50, y, "This is a prototype score for an academic project, not an official credit score.")

    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()

# STEP 4 - Sidebar form (this is where the user types in details)
with st.sidebar:
    st.markdown("## Applicant Profile")
    st.caption("Fill in the details below")

    with st.form("applicant_form"):
        customer_name = st.text_input("Customer Name", placeholder="e.g. Ali Raza")
        income = st.number_input("Monthly Income (PKR)", min_value=1000, value=27000, step=500)
        expense = st.number_input("Monthly Expense (PKR)", min_value=0, value=19000, step=500)
        wallet_bal = st.number_input("Avg. Wallet Balance (PKR)", min_value=0, value=4500, step=100)
        on_time = st.slider("On-Time Payment Ratio", 0.0, 1.0, 0.85, 0.01)
        age = st.number_input("Age", min_value=18, max_value=100, value=32)
        loans = st.number_input("Previous Loans Taken", min_value=0, value=2)
        has_phone = st.checkbox("Has Smartphone", value=True)
        has_wallet = st.checkbox("Has Digital Wallet", value=True)

        submitted = st.form_submit_button("Generate Score", use_container_width=True)

    st.markdown("---")
    st.caption("CreditLens is an academic prototype for alternative credit scoring.")


# STEP 5 - Main page
st.title("💳 CreditLens")
st.write("Alternative credit scoring for unbanked applicants — built on income, wallet activity and payment behaviour instead of a bank record.")
st.markdown("---")

if not submitted:
    st.info("Fill in the applicant's details in the sidebar and click **Generate Score** to see the result.")
else:
    # build the row of features and get a prediction from the model
    input_row = make_feature_row(income, expense, age, has_phone, has_wallet, wallet_bal, on_time, loans)
    risk_probability = model.predict_proba(input_row)[0][1]
    score = probability_to_score(risk_probability)
    risk_label, risk_color = score_to_risk_label(score)

    # if the user left the name field empty, use a simple fallback
    display_name = customer_name.strip() if customer_name.strip() else "Applicant"

    st.subheader(f"Result for: {display_name}")

    col1, col2 = st.columns([1, 1.2])

    with col1:
        # st.container(border=True) draws a clean box around everything
        # inside it - this is simpler and safer than writing raw <div> tags,
        # which don't actually wrap other Streamlit elements properly.
        with st.container(border=True):
            st.caption("CREDIT SCORE")
            fig = draw_score_gauge(score, risk_color)
            st.pyplot(fig, use_container_width=True)
            st.markdown(
                f"<h1 style='color:{risk_color}; margin:0;'>{score}<span style='font-size:20px; color:{GREY};'>/1000</span></h1>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<span style='background:{risk_color}22; color:{risk_color}; padding:5px 15px; border-radius:20px; font-weight:600;'>{risk_label}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Estimated risk probability: {risk_probability*100:.1f}%")

            recommendation = get_recommendation(risk_label)
            st.markdown(
                f"<p style='margin-top:14px; padding-top:14px; border-top:1px solid #eee; "
                f"font-weight:600; color:{NAVY};'>{recommendation}</p>",
                unsafe_allow_html=True,
            )
            st.caption("This is a suggestion only - a human loan officer should make the final decision.")

    with col2:
        with st.container(border=True):
            st.caption("TOP CONTRIBUTING FACTORS")

            # SHAP tells us which features pushed the prediction up or down
            shap_values = explainer.shap_values(input_row)
            if isinstance(shap_values, list):
                values = shap_values[1][0]
            elif shap_values.ndim == 3:
                values = shap_values[0, :, 1]
            else:
                values = shap_values[0]

            factor_series = pd.Series(values, index=feature_names)
            factor_series = factor_series.reindex(factor_series.abs().sort_values(ascending=False).index)
            top_5 = factor_series.head(5)

            top_factors_list = []
            for feature, value in top_5.items():
                label = nice_names.get(feature, feature)
                if value > 0:
                    direction = "Increases risk"
                    color = RED
                else:
                    direction = "Reduces risk"
                    color = GREEN
                st.markdown(
                    f"<div class='factor-row'><span>{label}</span>"
                    f"<span style='color:{color}; font-weight:600;'>{direction}</span></div>",
                    unsafe_allow_html=True,
                )
                top_factors_list.append((label, direction))

    st.markdown("<br>", unsafe_allow_html=True)

    # build a downloadable PDF report
    input_summary = {
        "monthly_income": income,
        "monthly_expense": expense,
        "age": age,
        "has_smartphone": "Yes" if has_phone else "No",
        "has_wallet": "Yes" if has_wallet else "No",
        "avg_wallet_balance": wallet_bal,
        "on_time_payment_ratio": on_time,
        "num_loans_taken": loans,
    }
    pdf_bytes = make_pdf_report(display_name, input_summary, score, risk_label, risk_probability, top_factors_list, recommendation)

    st.download_button(
        " Download PDF Report",
        data=pdf_bytes,
        file_name=f"creditlens_report_{display_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
        mime="application/pdf",
    )

    st.markdown("---")
    st.caption(
        "This is a prototype score for an academic/portfolio project. "
        "It is not an official bank, credit-bureau, or regulatory credit score."
    )
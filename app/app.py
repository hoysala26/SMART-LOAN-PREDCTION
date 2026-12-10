import streamlit as st
import pandas as pd
import joblib
import shap
import os
import numpy as np
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.ensemble import RandomForestClassifier
import io
import yagmail
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime
import tempfile
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIG (MUST BE FIRST)
# ==========================================
st.set_page_config(
    page_title="AgriMitra | Overview Your Loans",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    from streamlit_option_menu import option_menu
except ImportError:
    st.error("Module 'streamlit_option_menu' not found. Please run 'pip install streamlit-option-menu'")
    st.stop()

# ==========================================
# 2. TRANSLATIONS (ENGLISH, KANNADA, HINDI)
# ==========================================
TRANSLATIONS = {
    "English": {
        "app_title": "Overview Your Loans",
        "app_subtitle": "Simple, clear loan eligibility checks, credit tips, and government schemes for farmers.",
        "sidebar_title": "AgriMitra",
        "sidebar_slogan": "Farmer Loan Assistant",
        "sidebar_upload_header": "Upload Farmer List (CSV)",
        "sidebar_info": "Upload a CSV file to check multiple farmers at once.",
        "sidebar_translation_note": "Kannada and Hindi translations are machine-generated.",
        "upload_file_to_start": "Please upload a farmer CSV file in the left menu to view this section.",
        "metric_total_farmers": "Farmers Checked",
        "metric_approved": "Likely Approved",
        "metric_not_approved": "Needs Improvement",
        "metric_avg_score": "Avg Credit Score",
        "nav_predictions": "Dashboard",
        "nav_try_details": "Check Your Loan",
        "nav_fairness": "Group Check",
        "nav_data_insights": "Farm Overview",
        "nav_ai_suggestions": "Helpful Tips",
        "nav_download": "Download PDF",
        "nav_email": "Email Report",
        "nav_admin": "Admin",
        "page_pred_title": "Loan Eligibility Results",
        "page_pred_table_header": "All Farmer Applications",
        "page_pred_individual_header": "Farmer Report Card",
        "page_pred_factors_helping": "What Helps Your Loan",
        "page_pred_factors_hurting": "What Needs Attention",
        "page_pred_no_factors": "No major negative factors found.",
        "page_pred_scheme_header": "Government Schemes You Can Apply For",
        "page_pred_scheme_note": "Click a scheme link to check official application details.",
        "page_pred_no_schemes": "No specific schemes matched.",
        "page_fairness_title": "Equal Opportunity Check Across Groups",
        "page_fairness_by": "Approval Rate by {feature}",
        "page_fairness_explanation": "Shows approval percentages across different {feature} groups to ensure fairness.",
        "page_try_details_title": "Check Your Own Loan Eligibility",
        "page_try_details_slider": "Load starting values from an uploaded farmer:",
        "page_try_details_profile": "1. Basic Details",
        "page_try_details_financials": "2. Income & Loan Details",
        "page_try_details_farm": "3. Farm & Crop Details",
        "page_try_details_result_header": "Your Loan Eligibility Result",
        "page_try_details_approved": "Good News! You Are Likely Eligible for This Loan",
        "page_try_details_not_approved": "Needs Attention — Loan Approval May Be Difficult Right Now",
        "page_data_insights_title": "Farmer & Crop Breakdown",
        "pie_chart_gender_title": "Farmers by Gender",
        "pie_chart_region_title": "Farmers by Region",
        "pie_chart_crop_type_title": "Crops Grown",
        "pie_chart_previous_loan_title": "Previous Loan History",
        "pie_chart_subsidy_access_title": "Government Subsidy Access",
        "page_suggestions_title": "Simple Tips to Improve Loan Approval",
        "page_suggestions_features": "What Banks Look At Most",
        "page_suggestions_recommendations": "Practical Next Steps",
        "page_download_title": "Download Your Loan Report (PDF)",
        "page_download_desc": "Save a clean, easy-to-read PDF summary to share with your bank or family.",
        "page_download_button": "Download PDF Report",
        "page_email_title": "Send Report to Email",
        "page_email_desc": "Email the PDF loan report directly to yourself or an advisor.",
        "page_email_note": "Note: If using Gmail with 2-Step Verification, use a Google [App Password](https://myaccount.google.com/apppasswords).",
        "page_email_form_sender": "Your Gmail Address",
        "page_email_form_password": "Gmail App Password",
        "page_email_form_recipient": "Send To Email Address",
        "page_email_form_button": "Send PDF Report",
        "page_email_warn_fill_fields": "Please fill in all three email fields.",
        "page_email_spinner": "Preparing PDF and sending to {recipient}...",
        "page_email_success": "Report sent successfully to {recipient}.",
        "page_email_fail": "Could not send email: {e}",
        "page_admin_title": "Admin Activity Log",
        "page_admin_password_prompt": "Enter admin password:",
        "page_admin_wrong_password": "Incorrect password.",
        "page_admin_log_header": "Recent Portal Usage",
        "page_admin_log_empty": "No activity logged yet.",
        "rec_eligible_low": "Eligible (Strong)",
        "rec_eligible_med": "Eligible",
        "rec_not_eligible": "Needs Review",
        "error_csv_read": "Could not read CSV file: {e}",
        "error_no_feature_names": "Model file needs retraining.",
        "error_fairness_skipped": "Cannot compare groups for {feature}: {e}",
        "error_pdf_fail": "Cannot generate PDF report: {e}",
        "advice_Credit_Score_pos": "Your good credit score strongly supports loan approval.",
        "advice_Credit_Score_neg": "Paying existing EMIs on time to raise your credit score will help.",
        "advice_Annual_Income_pos": "Your annual farm income shows healthy repayment capacity.",
        "advice_Annual_Income_neg": "Lower annual income makes larger loans harder to approve.",
        "advice_Current_Debt_pos": "Keeping existing debt low helps your application.",
        "advice_Current_Debt_neg": "High existing debt lowers eligibility—try paying down smaller loans first.",
        "advice_Land_Size_pos": "Your farm land size provides strong support for the loan.",
        "advice_Land_Size_neg": "Smaller land holding limits maximum loan size; check small-farmer schemes.",
        "advice_Previous_Loan_True": "Your prior loan track record works in your favor.",
        "advice_Previous_Loan_False": "First-time borrowers can start with a Kisan Credit Card (KCC).",
        "advice_Subsidy_Access_True": "Receiving government subsidies strengthens your profile.",
        "advice_Subsidy_Access_False": "Registering for state/central agri subsidies can lower your costs.",
        "advice_Gender_Male": "Applicant profile recorded.",
        "advice_Region_North": "North region agricultural profile factored.",
        "advice_Region_South": "South region agricultural profile factored.",
        "advice_Region_East": "East region agricultural profile factored.",
        "advice_Region_West": "West region agricultural profile factored.",
        "advice_Crop_Type_Wheat": "Wheat crop cycle factored.",
        "advice_Crop_Type_Rice": "Rice crop cycle factored.",
        "advice_Crop_Type_Cotton": "Cotton crop cycle factored.",
        "advice_default": "Evaluated in your overall farm profile.",
        "suggestion_dominant_feature": "Credit score and existing debt are the biggest factors in approval.",
        "suggestion_clear_docs": "Keep your land ownership papers (RTC/Pahani) and bank passbook ready.",
        "suggestion_govt_schemes": "Apply for a Kisan Credit Card (KCC) for low-interest crop loans.",
        "suggestion_check_fairness": "Check the Group Check tab to compare approval rates across regions.",
        "scheme_kcc_name": "Kisan Credit Card (KCC)",
        "scheme_kcc_desc": "Low-interest short-term loan for seeds, fertilizers, and crop expenses.",
        "scheme_pmkmy_name": "PM KISAN Maan Dhan Yojana",
        "scheme_pmkmy_desc": "Monthly pension and financial security for small and marginal farmers.",
        "scheme_agri_infra_name": "Agriculture Infrastructure Fund",
        "scheme_agri_infra_desc": "Support for building storage sheds, cold storage, and farm equipment.",
        "scheme_state_subsidy_name": "State Agriculture Subsidies",
        "scheme_state_subsidy_desc": "Subsidies on drip irrigation, seeds, and tractors via the Agriculture Dept.",
        "Credit_Score": "Credit Score (300 - 850)",
        "Annual_Income": "Yearly Income (₹)",
        "Current_Debt": "Existing Loan / Debt (₹)",
        "Land_Size": "Farm Land Size (Acres)",
        "Gender": "Gender",
        "Region": "Region",
        "Crop_Type": "Main Crop Grown",
        "Previous_Loan": "Taken a Bank Loan Before?",
        "Subsidy_Access": "Receiving Govt Subsidy?",
        "Male": "Male", "Female": "Female",
        "North": "North", "South": "South", "East": "East", "West": "West",
        "Rice": "Rice", "Wheat": "Wheat", "Cotton": "Cotton", "Sugarcane": "Sugarcane", "Other": "Other",
        "True": "Yes", "False": "No"
    },
    "Kannada": {
        "app_title": "Overview Your Loans",
        "app_subtitle": "ರೈತರಿಗಾಗಿ ಸರಳ ಸಾಲ ಅರ್ಹತೆ ಪರಿಶೀಲನೆ, ಸಲಹೆಗಳು ಮತ್ತು ಸರ್ಕಾರಿ ಯೋಜನೆಗಳು.",
        "sidebar_title": "AgriMitra",
        "sidebar_slogan": "ರೈತ ಸಾಲ ಸಹಾಯಕ",
        "sidebar_upload_header": "ರೈತರ ಪಟ್ಟಿ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (CSV)",
        "sidebar_info": "ಹಲವು ರೈತರ ವಿವರಗಳನ್ನು ಒಮ್ಮೆಲೇ ಪರಿಶೀಲಿಸಲು CSV ಫೈಲ್ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "sidebar_translation_note": "ಕನ್ನಡ ಮತ್ತು ಹಿಂದಿ ಅನುವಾದಗಳು ಯಂತ್ರ-ರಚಿತವಾಗಿವೆ.",
        "upload_file_to_start": "ಈ ವಿಭಾಗವನ್ನು ನೋಡಲು ಎಡ ಮೆನುವಿನಲ್ಲಿ CSV ಫೈಲ್ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "metric_total_farmers": "ಪರಿಶೀಲಿಸಿದ ರೈತರು",
        "metric_approved": "ಅನುಮೋದನೆ ಸಾಧ್ಯತೆ",
        "metric_not_approved": "ಸುಧಾರಣೆ ಅಗತ್ಯವಿದೆ",
        "metric_avg_score": "ಸರಾಸರಿ ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್",
        "nav_predictions": "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್",
        "nav_try_details": "ನಿಮ್ಮ ಸಾಲ ಪರಿಶೀಲಿಸಿ",
        "nav_fairness": "ಗುಂಪು ಹೋಲಿಕೆ",
        "nav_data_insights": "ಕೃಷಿ ಅವಲೋಕನ",
        "nav_ai_suggestions": "ಉಪಯುಕ್ತ ಸಲಹೆಗಳು",
        "nav_download": "PDF ಡೌನ್‌ಲೋಡ್",
        "nav_email": "ಇಮೇಲ್ ವರದಿ",
        "nav_admin": "ನಿರ್ವಾಹಕರು",
        "page_pred_title": "ಸಾಲ ಅರ್ಹತೆಯ ಫಲಿತಾಂಶಗಳು",
        "page_pred_table_header": "ಎಲ್ಲಾ ರೈತರ ಅರ್ಜಿಗಳು",
        "page_pred_individual_header": "ರೈತರ ವರದಿ ಕಾರ್ಡ್",
        "page_pred_factors_helping": "ಸಾಲಕ್ಕೆ ಸಹಾಯ ಮಾಡುವ ಅಂಶಗಳು",
        "page_pred_factors_hurting": "ಗಮನಹರಿಸಬೇಕಾದ ಅಂಶಗಳು",
        "page_pred_no_factors": "ಯಾವುದೇ ದೊಡ್ಡ ನಕಾರಾತ್ಮಕ ಅಂಶಗಳಿಲ್ಲ.",
        "page_pred_scheme_header": "ನೀವು ಅರ್ಜಿ ಸಲ್ಲಿಸಬಹುದಾದ ಸರ್ಕಾರಿ ಯೋಜನೆಗಳು",
        "page_pred_scheme_note": "ಅಧಿಕೃತ ವಿವರಗಳಿಗಾಗಿ ಲಿಂಕ್ ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "page_pred_no_schemes": "ಯಾವುದೇ ನಿರ್ದಿಷ್ಟ ಯೋಜನೆಗಳಿಲ್ಲ.",
        "page_fairness_title": "ಗುಂಪುಗಳ ನಡುವಿನ ಸಮಾನ ಅವಕಾಶ ಪರಿಶೀಲನೆ",
        "page_fairness_by": "{feature} ಮೂಲಕ ಅನುಮೋದನೆ ದರ",
        "page_fairness_explanation": "ವಿವಿಧ {feature} ಗುಂಪುಗಳ ಅನುಮೋದನೆ ಶೇಕಡಾವಾರು ತೋರಿಸುತ್ತದೆ.",
        "page_try_details_title": "ನಿಮ್ಮ ಸ್ವಂತ ಸಾಲದ ಅರ್ಹತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ",
        "page_try_details_slider": "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ರೈತರ ವಿವರಗಳಿಂದ ಪ್ರಾರಂಭಿಸಿ:",
        "page_try_details_profile": "1. ಮೂಲ ವಿವರಗಳು",
        "page_try_details_financials": "2. ಆದಾಯ ಮತ್ತು ಸಾಲದ ವಿವರಗಳು",
        "page_try_details_farm": "3. ಜಮೀನು ಮತ್ತು ಬೆಳೆ ವಿವರಗಳು",
        "page_try_details_result_header": "ನಿಮ್ಮ ಸಾಲ ಅರ್ಹತೆಯ ಫಲಿತಾಂಶ",
        "page_try_details_approved": "ಶುಭ ಸುದ್ದಿ! ಈ ಸಾಲಕ್ಕೆ ನೀವು ಅರ್ಹರಾಗುವ ಸಾಧ್ಯತೆ ಇದೆ",
        "page_try_details_not_approved": "ಗಮನಿಸಿ — ಪ್ರಸ್ತುತ ಸಾಲ ಅನುಮೋದನೆ ಕಷ್ಟವಾಗಬಹುದು",
        "page_data_insights_title": "ರೈತರು ಮತ್ತು ಬೆಳೆಗಳ ವಿವರ",
        "pie_chart_gender_title": "ಲಿಂಗ ಆಧಾರಿತ ರೈತರು",
        "pie_chart_region_title": "ಪ್ರದೇಶ ಆಧಾರಿತ ರೈತರು",
        "pie_chart_crop_type_title": "ಬೆಳೆದ ಬೆಳೆಗಳು",
        "pie_chart_previous_loan_title": "ಹಿಂದಿನ ಸಾಲದ ಇತಿಹಾಸ",
        "pie_chart_subsidy_access_title": "ಸರ್ಕಾರಿ ಸಬ್ಸಿಡಿ ಲಭ್ಯತೆ",
        "page_suggestions_title": "ಸಾಲ ಅನುಮೋದನೆ ಹೆಚ್ಚಿಸಲು ಸರಳ ಸಲಹೆಗಳು",
        "page_suggestions_features": "ಬ್ಯಾಂಕುಗಳು ಮುಖ್ಯವಾಗಿ ಗಮನಿಸುವ ಅಂಶಗಳು",
        "page_suggestions_recommendations": "ಮುಂದಿನ ಹಂತಗಳು",
        "page_download_title": "ನಿಮ್ಮ ಸಾಲದ ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ (PDF)",
        "page_download_desc": "ಬ್ಯಾಂಕ್ ಅಥವಾ ಕುಟುಂಬದೊಂದಿಗೆ ಹಂಚಿಕೊಳ್ಳಲು ಸರಳ PDF ವರದಿಯನ್ನು ಉಳಿಸಿ.",
        "page_download_button": "PDF ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ",
        "page_email_title": "ಇಮೇಲ್‌ಗೆ ವರದಿ ಕಳುಹಿಸಿ",
        "page_email_desc": "PDF ಸಾಲದ ವರದಿಯನ್ನು ಇಮೇಲ್ ಮೂಲಕ ಕಳುಹಿಸಿ.",
        "page_email_note": "ಗಮನಿಸಿ: Gmail 2-ಹಂತದ ಲಾಗಿನ್ ಇದ್ದರೆ [App Password](https://myaccount.google.com/apppasswords) ಬಳಸಿ.",
        "page_email_form_sender": "ನಿಮ್ಮ Gmail ವಿಳಾಸ",
        "page_email_form_password": "Gmail App Password",
        "page_email_form_recipient": "ಸ್ವೀಕರಿಸುವವರ ಇಮೇಲ್",
        "page_email_form_button": "PDF ವರದಿ ಕಳುಹಿಸಿ",
        "page_email_warn_fill_fields": "ಎಲ್ಲಾ ಮೂರು ಇಮೇಲ್ ಬಾಕ್ಸ್‌ಗಳನ್ನು ಭರ್ತಿ ಮಾಡಿ.",
        "page_email_spinner": "PDF ಸಿದ್ಧಪಡಿಸಿ {recipient} ಗೆ ಕಳುಹಿಸಲಾಗುತ್ತಿದೆ...",
        "page_email_success": "{recipient} ಗೆ ವರದಿ ಕಳುಹಿಸಲಾಗಿದೆ.",
        "page_email_fail": "ಇಮೇಲ್ ಕಳುಹಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: {e}",
        "page_admin_title": "ನಿರ್ವಾಹಕ ಪ್ಯಾನೆಲ್",
        "page_admin_password_prompt": "ನಿರ್ವಾಹಕ ಪಾಸ್‌ವರ್ಡ್ ನಮೂದಿಸಿ:",
        "page_admin_wrong_password": "ತಪ್ಪು ಪಾಸ್‌ವರ್ಡ್.",
        "page_admin_log_header": "ಇತ್ತೀಚಿನ ಬಳಕೆಯ ವಿವರ",
        "page_admin_log_empty": "ಯಾವುದೇ ದಾಖಲೆಗಳಿಲ್ಲ.",
        "rec_eligible_low": "ಅರ್ಹ (ಉತ್ತಮ)",
        "rec_eligible_med": "ಅರ್ಹ",
        "rec_not_eligible": "ಪರಿಶೀಲನೆ ಅಗತ್ಯ",
        "error_csv_read": "CSV ಫೈಲ್ ಓದಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: {e}",
        "error_no_feature_names": "ಮಾದರಿ ಫೈಲ್ ಅಪ್‌ಡೇಟ್ ಅಗತ್ಯವಿದೆ.",
        "error_fairness_skipped": "ಹೋಲಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: {e}",
        "error_pdf_fail": "PDF ವರದಿ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ: {e}",
        "advice_Credit_Score_pos": "ನಿಮ್ಮ ಉತ್ತಮ ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ ಸಾಲ ಅನುಮೋದನೆಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
        "advice_Credit_Score_neg": "ಕಂತುಗಳನ್ನು ಸಮಯಕ್ಕೆ ಸರಿಯಾಗಿ ಪಾವತಿಸಿ ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ ಹೆಚ್ಚಿಸಿಕೊಳ್ಳಿ.",
        "advice_Annual_Income_pos": "ನಿಮ್ಮ ವಾರ್ಷಿಕ ಕೃಷಿ ಆದಾಯ ಸಾಲ ಮರುಪಾವತಿ ಸಾಮರ್ಥ್ಯವನ್ನು ತೋರಿಸುತ್ತದೆ.",
        "advice_Annual_Income_neg": "ಕಡಿಮೆ ವಾರ್ಷಿಕ ಆದಾಯದಿಂದ ದೊಡ್ಡ ಸಾಲ ಪಡೆಯುವುದು ಕಷ್ಟವಾಗಬಹುದು.",
        "advice_Current_Debt_pos": "ಕಡಿಮೆ ಸಾಲ ಹೊಂದಿರುವುದು ನಿಮ್ಮ ಅರ್ಜಿಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
        "advice_Current_Debt_neg": "ಹೆಚ್ಚಿನ ಹಳೆಯ ಸಾಲವಿದೆ—ಮೊದಲು ಸಣ್ಣ ಸಾಲಗಳನ್ನು ತೀರಿಸಲು ಪ್ರಯತ್ನಿಸಿ.",
        "advice_Land_Size_pos": "ನಿಮ್ಮ ಜಮೀನಿನ ವಿಸ್ತೀರ್ಣ ಸಾಲಕ್ಕೆ ಉತ್ತಮ ಆಧಾರವಾಗಿದೆ.",
        "advice_Land_Size_neg": "ಚಿಕ್ಕ ಜಮೀನಿಗೆ ಸಣ್ಣ ರೈತರ ವಿಶೇಷ ಯೋಜನೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.",
        "advice_Previous_Loan_True": "ಹಿಂದಿನ ಸಾಲದ ಉತ್ತಮ ಇತಿಹಾಸ ನಿಮಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
        "advice_Previous_Loan_False": "ಮೊದಲ ಬಾರಿ ಸಾಲ ಪಡೆಯುವವರು ಕಿಸಾನ್ ಕ್ರೆಡಿಟ್ ಕಾರ್ಡ್ (KCC) ಮೂಲಕ ಪ್ರಾರಂಭಿಸಬಹುದು.",
        "advice_Subsidy_Access_True": "ಸರ್ಕಾರಿ ಸಬ್ಸಿಡಿ ಪಡೆಯುತ್ತಿರುವುದು ನಿಮ್ಮ ಅರ್ಜಿಯನ್ನು ಬಲಪಡಿಸುತ್ತದೆ.",
        "advice_Subsidy_Access_False": "ಕೃಷಿ ಸಬ್ಸಿಡಿಗಳಿಗೆ ನೋಂದಾಯಿಸುವುದರಿಂದ ಖರ್ಚು ಕಡಿಮೆಯಾಗುತ್ತದೆ.",
        "advice_Gender_Male": "ಅರ್ಜಿದಾರರ ವಿವರ ದಾಖಲಾಗಿದೆ.",
        "advice_Region_North": "ಉತ್ತರ ಪ್ರದೇಶದ ಕೃಷಿ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Region_South": "ದಕ್ಷಿಣ ಪ್ರದೇಶದ ಕೃಷಿ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Region_East": "ಪೂರ್ವ ಪ್ರದೇಶದ ಕೃಷಿ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Region_West": "ಪಶ್ಚಿಮ ಪ್ರದೇಶದ ಕೃಷಿ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Crop_Type_Wheat": "ಗೋಧಿ ಬೆಳೆ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Crop_Type_Rice": "ಭತ್ತ ಬೆಳೆ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_Crop_Type_Cotton": "ಹತ್ತಿ ಬೆಳೆ ವಿವರ ಪರಿಗಣಿಸಲಾಗಿದೆ.",
        "advice_default": "ನಿಮ್ಮ ಕೃಷಿ ವಿವರಗಳಲ್ಲಿ ಪರಿಶೀಲಿಸಲಾಗಿದೆ.",
        "suggestion_dominant_feature": "ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ ಮತ್ತು ಹಳೆಯ ಸಾಲ ಅನುಮೋದನೆಯಲ್ಲಿ ಪ್ರಮುಖ ಪಾತ್ರ ವಹಿಸುತ್ತವೆ.",
        "suggestion_clear_docs": "ನಿಮ್ಮ ಜಮೀನಿನ ಪಹಣಿ (RTC) ಮತ್ತು ಬ್ಯಾಂಕ್ ಪಾಸ್‌ಬುಕ್ ಸಿದ್ಧವಾಗಿಡಿ.",
        "suggestion_govt_schemes": "ಕಡಿಮೆ ಬಡ್ಡಿಯ ಬೆಳೆ ಸಾಲಕ್ಕಾಗಿ ಕಿಸಾನ್ ಕ್ರೆಡಿಟ್ ಕಾರ್ಡ್ (KCC) ಗೆ ಅರ್ಜಿ ಸಲ್ಲಿಸಿ.",
        "suggestion_check_fairness": "ವಿವಿಧ ಪ್ರದೇಶಗಳ ಅನುಮೋದನೆ ದರ ನೋಡಲು ಗುಂಪು ಹೋಲಿಕೆ ಟ್ಯಾಬ್ ಪರಿಶೀಲಿಸಿ.",
        "scheme_kcc_name": "ಕಿಸಾನ್ ಕ್ರೆಡಿಟ್ ಕಾರ್ಡ್ (KCC)",
        "scheme_kcc_desc": "ಬೀಜ, ಗೊಬ್ಬರ ಮತ್ತು ಕೃಷಿ ವೆಚ್ಚಗಳಿಗೆ ಕಡಿಮೆ ಬಡ್ಡಿಯ ಅಲ್ಪಾವಧಿ ಸಾಲ.",
        "scheme_pmkmy_name": "ಪಿಎಂ ಕಿಸಾನ್ ಮಾನ್ ಧನ್ ಯೋಜನೆ",
        "scheme_pmkmy_desc": "ಸಣ್ಣ ಮತ್ತು ಅತಿ ಸಣ್ಣ ರೈತರಿಗೆ ಮಾಸಿಕ ಪಿಂಚಣಿ ಮತ್ತು ಆರ್ಥಿಕ ಭದ್ರತೆ.",
        "scheme_agri_infra_name": "ಕೃಷಿ ಮೂಲಸೌಕರ್ಯ ನಿಧಿ",
        "scheme_agri_infra_desc": "ಗೋದಾಮು, ಶೀತಲ ಗೃಹ ಮತ್ತು ಕೃಷಿ ಉಪಕರಣಗಳಿಗೆ ಆರ್ಥಿಕ ನೆರವು.",
        "scheme_state_subsidy_name": "ರಾಜ್ಯ ಕೃಷಿ ಸಬ್ಸಿಡಿಗಳು",
        "scheme_state_subsidy_desc": "ಕೃಷಿ ಇಲಾಖೆಯ ಮೂಲಕ ಹನಿ ನೀರಾವರಿ, ಬೀಜ ಮತ್ತು ಟ್ರ್ಯಾಕ್ಟರ್ ಸಬ್ಸಿಡಿ.",
        "Credit_Score": "ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ (300 - 850)",
        "Annual_Income": "ವಾರ್ಷಿಕ ಆದಾಯ (₹)",
        "Current_Debt": "ಪ್ರಸ್ತುತ ಸಾಲ (₹)",
        "Land_Size": "ಜಮೀನು ಅಳತೆ (ಎಕರೆ)",
        "Gender": "ಲಿಂಗ",
        "Region": "ಪ್ರದೇಶ",
        "Crop_Type": "ಮುಖ್ಯ ಬೆಳೆ",
        "Previous_Loan": "ಹಿಂದೆ ಬ್ಯಾಂಕ್ ಸಾಲ ಪಡೆದಿದ್ದೀರಾ?",
        "Subsidy_Access": "ಸರ್ಕಾರಿ ಸಬ್ಸಿಡಿ ಪಡೆಯುತ್ತಿದ್ದೀರಾ?",
        "Male": "ಪುರುಷ", "Female": "ಮಹಿಳೆ",
        "North": "ಉತ್ತರ", "South": "ದಕ್ಷಿಣ", "East": "ಪೂರ್ವ", "West": "ಪಶ್ಚಿಮ",
        "Rice": "ಭತ್ತ", "Wheat": "ಗೋಧಿ", "Cotton": "ಹತ್ತಿ", "Sugarcane": "ಕಬ್ಬು", "Other": "ಇತರೆ",
        "True": "ಹೌದು", "False": "ಇಲ್ಲ"
    },
    "Hindi": {
        "app_title": "Overview Your Loans",
        "app_subtitle": "किसानों के लिए सरल ऋण पात्रता जांच, सुझाव और सरकारी योजनाएं।",
        "sidebar_title": "AgriMitra",
        "sidebar_slogan": "किसान ऋण सहायक",
        "sidebar_upload_header": "किसान सूची अपलोड करें (CSV)",
        "sidebar_info": "एक साथ कई किसानों की जांच के लिए CSV फ़ाइल अपलोड करें।",
        "sidebar_translation_note": "कन्नड़ और हिंदी अनुवाद मशीन-जनित हैं।",
        "upload_file_to_start": "इस अनुभाग को देखने के लिए बाएं मेनू में CSV फ़ाइल अपलोड करें।",
        "metric_total_farmers": "जांचे गए किसान",
        "metric_approved": "स्वीकृत होने की संभावना",
        "metric_not_approved": "सुधार की आवश्यकता",
        "metric_avg_score": "औसत क्रेडिट स्कोर",
        "nav_predictions": "डैशबोर्ड",
        "nav_try_details": "अपना ऋण जांचें",
        "nav_fairness": "समूह जांच",
        "nav_data_insights": "कृषि अवलोकन",
        "nav_ai_suggestions": "उपयोगी सुझाव",
        "nav_download": "PDF डाउनलोड",
        "nav_email": "ईमेल रिपोर्ट",
        "nav_admin": "एडमिन",
        "page_pred_title": "ऋण पात्रता परिणाम",
        "page_pred_table_header": "सभी किसान आवेदन",
        "page_pred_individual_header": "किसान रिपोर्ट कार्ड",
        "page_pred_factors_helping": "ऋण में मदद करने वाले कारक",
        "page_pred_factors_hurting": "ध्यान देने योग्य कारक",
        "page_pred_no_factors": "कोई बड़ा नकारात्मक कारक नहीं मिला।",
        "page_pred_scheme_header": "सरकारी योजनाएं जिनके लिए आप आवेदन कर सकते हैं",
        "page_pred_scheme_note": "आधिकारिक विवरण के लिए लिंक पर क्लिक करें।",
        "page_pred_no_schemes": "कोई विशिष्ट योजना नहीं मिली।",
        "page_fairness_title": "समूहों के बीच समान अवसर जांच",
        "page_fairness_by": "{feature} के अनुसार अनुमोदन दर",
        "page_fairness_explanation": "विभिन्न {feature} समूहों में अनुमोदन प्रतिशत दिखाता है।",
        "page_try_details_title": "अपनी स्वयं की ऋण पात्रता जांचें",
        "page_try_details_slider": "अपलोड किए गए किसान से प्रारंभिक मान लें:",
        "page_try_details_profile": "1. मूल विवरण",
        "page_try_details_financials": "2. आय और ऋण विवरण",
        "page_try_details_farm": "3. खेत और फसल विवरण",
        "page_try_details_result_header": "आपका ऋण पात्रता परिणाम",
        "page_try_details_approved": "अच्छी खबर! आप इस ऋण के लिए पात्र हो सकते हैं",
        "page_try_details_not_approved": "ध्यान दें — अभी ऋण स्वीकृति कठिन हो सकती है",
        "page_data_insights_title": "किसान और फसल विवरण",
        "pie_chart_gender_title": "लिंग के अनुसार किसान",
        "pie_chart_region_title": "क्षेत्र के अनुसार किसान",
        "pie_chart_crop_type_title": "उगाई गई फसलें",
        "pie_chart_previous_loan_title": "पिछला ऋण इतिहास",
        "pie_chart_subsidy_access_title": "सरकारी सब्सिडी पहुंच",
        "page_suggestions_title": "ऋण स्वीकृति बढ़ाने के सरल सुझाव",
        "page_suggestions_features": "बैंक सबसे अधिक क्या देखते हैं",
        "page_suggestions_recommendations": "अगले कदम",
        "page_download_title": "अपनी ऋण रिपोर्ट डाउनलोड करें (PDF)",
        "page_download_desc": "बैंक या परिवार के साथ साझा करने के लिए सरल PDF रिपोर्ट सहेजें।",
        "page_download_button": "PDF रिपोर्ट डाउनलोड करें",
        "page_email_title": "ईमेल पर रिपोर्ट भेजें",
        "page_email_desc": "PDF ऋण रिपोर्ट सीधे ईमेल पर भेजें।",
        "page_email_note": "नोट: Gmail 2-स्टेप लॉगिन के लिए [App Password](https://myaccount.google.com/apppasswords) उपयोग करें।",
        "page_email_form_sender": "आपका Gmail पता",
        "page_email_form_password": "Gmail App Password",
        "page_email_form_recipient": "प्राप्तकर्ता का ईमेल",
        "page_email_form_button": "PDF रिपोर्ट भेजें",
        "page_email_warn_fill_fields": "कृपया तीनों ईमेल बॉक्स भरें।",
        "page_email_spinner": "PDF तैयार कर {recipient} को भेजा जा रहा है...",
        "page_email_success": "रिपोर्ट {recipient} को भेज दी गई है।",
        "page_email_fail": "ईमेल विफल: {e}",
        "page_admin_title": "एडमिन गतिविधि लॉग",
        "page_admin_password_prompt": "एडमिन पासवर्ड दर्ज करें:",
        "page_admin_wrong_password": "गलत पासवर्ड।",
        "page_admin_log_header": "हालिया पोर्टल उपयोग",
        "page_admin_log_empty": "अभी तक कोई गतिविधि दर्ज नहीं है।",
        "rec_eligible_low": "पात्र (मजबूत)",
        "rec_eligible_med": "पात्र",
        "rec_not_eligible": "समीक्षा आवश्यक",
        "error_csv_read": "CSV फ़ाइल नहीं पढ़ सका: {e}",
        "error_no_feature_names": "मॉडल फ़ाइल अपडेट करें।",
        "error_fairness_skipped": "तुलना उपलब्ध नहीं: {e}",
        "error_pdf_fail": "PDF नहीं बन सका: {e}",
        "advice_Credit_Score_pos": "आपका अच्छा क्रेडिट स्कोर ऋण स्वीकृति में मदद करता है।",
        "advice_Credit_Score_neg": "समय पर किस्तें चुकाकर क्रेडिट स्कोर बढ़ाने से मदद मिलेगी।",
        "advice_Annual_Income_pos": "आपकी वार्षिक कृषि आय अच्छी भुगतान क्षमता दिखाती है।",
        "advice_Annual_Income_neg": "कम वार्षिक आय के कारण बड़े ऋण मिलना कठिन हो सकता है।",
        "advice_Current_Debt_pos": "कम पुराना कर्ज आपके आवेदन में मदद करता है।",
        "advice_Current_Debt_neg": "अधिक पुराना कर्ज पात्रता कम करता है—पहले छोटे कर्ज चुकाएं।",
        "advice_Land_Size_pos": "आपकी कृषि भूमि ऋण के लिए मजबूत आधार देती है।",
        "advice_Land_Size_neg": "छोटी भूमि के लिए लघु किसान योजनाओं की जांच करें।",
        "advice_Previous_Loan_True": "पिछले ऋण का अच्छा रिकॉर्ड आपके पक्ष में काम करता है।",
        "advice_Previous_Loan_False": "पहली बार ऋण लेने वाले किसान क्रेडिट कार्ड (KCC) से शुरू कर सकते हैं।",
        "advice_Subsidy_Access_True": "सरकारी सब्सिडी मिलना आपकी प्रोफ़ाइल को मजबूत करता है।",
        "advice_Subsidy_Access_False": "कृषि सब्सिडी के लिए पंजीकरण करने से लागत कम होती है।",
        "advice_Gender_Male": "आवेदक विवरण दर्ज किया गया।",
        "advice_Region_North": "उत्तर क्षेत्र कृषि प्रोफ़ाइल पर विचार किया गया।",
        "advice_Region_South": "दक्षिण क्षेत्र कृषि प्रोफ़ाइल पर विचार किया गया।",
        "advice_Region_East": "पूर्व क्षेत्र कृषि प्रोफ़ाइल पर विचार किया गया।",
        "advice_Region_West": "पश्चिम क्षेत्र कृषि प्रोफ़ाइल पर विचार किया गया।",
        "advice_Crop_Type_Wheat": "गेहूं फसल चक्र पर विचार किया गया।",
        "advice_Crop_Type_Rice": "चावल फसल चक्र पर विचार किया गया।",
        "advice_Crop_Type_Cotton": "कपास फसल चक्र पर विचार किया गया।",
        "advice_default": "आपकी समग्र कृषि प्रोफ़ाइल में मूल्यांकन किया गया।",
        "suggestion_dominant_feature": "क्रेडिट स्कोर और पुराना कर्ज स्वीकृति में सबसे बड़े कारक हैं।",
        "suggestion_clear_docs": "अपनी भूमि के कागजात (खतौनी/पहाणी) और बैंक पासबुक तैयार रखें।",
        "suggestion_govt_schemes": "कम ब्याज पर फसल ऋण के लिए किसान क्रेडिट कार्ड (KCC) के लिए आवेदन करें।",
        "suggestion_check_fairness": "विभिन्न क्षेत्रों की अनुमोदन दर देखने के लिए समूह जांच टैब देखें।",
        "scheme_kcc_name": "किसान क्रेडिट कार्ड (KCC)",
        "scheme_kcc_desc": "बीज, खाद और फसल खर्चों के लिए कम ब्याज पर अल्पकालिक ऋण।",
        "scheme_pmkmy_name": "पीएम किसान मान धन योजना",
        "scheme_pmkmy_desc": "छोटे और सीमांत किसानों के लिए मासिक पेंशन और वित्तीय सुरक्षा।",
        "scheme_agri_infra_name": "कृषि अवसंरचना कोष",
        "scheme_agri_infra_desc": "गोदाम, कोल्ड स्टोरेज और कृषि उपकरणों के लिए वित्तीय सहायता।",
        "scheme_state_subsidy_name": "राज्य कृषि सब्सिडी",
        "scheme_state_subsidy_desc": "कृषि विभाग के माध्यम से ड्रिप सिंचाई, बीज और ट्रैक्टर पर सब्सिडी।",
        "Credit_Score": "क्रेडिट स्कोर (300 - 850)",
        "Annual_Income": "वार्षिक आय (₹)",
        "Current_Debt": "वर्तमान ऋण / कर्ज (₹)",
        "Land_Size": "खेत का आकार (एकड़)",
        "Gender": "लिंग",
        "Region": "क्षेत्र",
        "Crop_Type": "मुख्य फसल",
        "Previous_Loan": "क्या पहले बैंक ऋण लिया है?",
        "Subsidy_Access": "क्या सरकारी सब्सिडी मिल रही है?",
        "Male": "पुरुष", "Female": "महिला",
        "North": "उत्तर", "South": "दक्षिण", "East": "पूर्व", "West": "पश्चिम",
        "Rice": "चावल", "Wheat": "गेहूं", "Cotton": "कपास", "Sugarcane": "गन्ना", "Other": "अन्य",
        "True": "हाँ", "False": "नहीं"
    }
}

SCHEME_INFO = {
    "kcc": {"name_key": "scheme_kcc_name", "desc_key": "scheme_kcc_desc", "link": "https://agricoop.nic.in/en/PolicyDivisions/Credit", "conditions": lambda farmer: True},
    "pmkmy": {"name_key": "scheme_pmkmy_name", "desc_key": "scheme_pmkmy_desc", "link": "https://pmkmy.gov.in/", "conditions": lambda farmer: pd.to_numeric(farmer.get('Land_Size'), errors='coerce') <= 5.0},
    "agri_infra": {"name_key": "scheme_agri_infra_name", "desc_key": "scheme_agri_infra_desc", "link": "https://agriinfra.dac.gov.in/", "conditions": lambda farmer: pd.to_numeric(farmer.get('Land_Size'), errors='coerce') > 5.0 or pd.to_numeric(farmer.get('Annual_Income'), errors='coerce') > 600000},
    "state_subsidy": {"name_key": "scheme_state_subsidy_name", "desc_key": "scheme_state_subsidy_desc", "link": "https://raitamitra.karnataka.gov.in/english", "conditions": lambda farmer: True}
}

DEFAULT_INPUTS = {
    "Credit_Score": {"min": 300, "max": 850, "default": 680, "step": 10},
    "Annual_Income": {"min": 50000, "max": 2000000, "default": 450000, "step": 10000},
    "Current_Debt": {"min": 0, "max": 1000000, "default": 100000, "step": 5000},
    "Land_Size": {"min": 0.5, "max": 25.0, "default": 4.5, "step": 0.5},
    "Gender": {"options": ["Male", "Female"], "default": "Male"},
    "Region": {"options": ["North", "South", "East", "West"], "default": "South"},
    "Crop_Type": {"options": ["Rice", "Wheat", "Cotton", "Sugarcane", "Other"], "default": "Rice"},
    "Previous_Loan": {"options": ["True", "False"], "default": "True"},
    "Subsidy_Access": {"options": ["True", "False"], "default": "True"}
}

if "lang" not in st.session_state:
    st.session_state.lang = "English"

def t(key):
    try:
        return TRANSLATIONS[st.session_state.lang][key]
    except KeyError:
        return TRANSLATIONS["English"].get(key, f"_{key}_")

# ==========================================
# 3. BRIGHT, HIGH-CONTRAST COLORFUL STYLESHEET
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #EEF5F0 !important;
    color: #0F172A !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
[data-testid="stHeader"] { background-color: transparent !important; }

.block-container {
    max-width: 1400px !important;
    padding-top: 1.25rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Vibrant Forest-Emerald Sidebar with High-Contrast Cards */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14532D 0%, #166534 100%) !important;
    border-right: 2px solid #15803D !important;
    min-width: 265px !important;
    max-width: 265px !important;
}

/* Fix Selectbox inside Sidebar: Crisp White Box + Bold Dark Text */
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSelectbox label p {
    color: #FEF08A !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 2px solid #FACC15 !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] span,
[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: #0F172A !important;
    font-weight: 700 !important;
}

/* Fix File Uploader inside Sidebar: Crisp White Box + Bold Dark Filename & Bright Gold Button */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 2px dashed #16A34A !important;
    border-radius: 12px !important;
    padding: 0.75rem !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    padding: 0.25rem !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] span,
[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
[data-testid="stSidebar"] [data-testid="stFileUploader"] div,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
    color: #0F172A !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background-color: #F59E0B !important;
    color: #0F172A !important;
    border-radius: 9999px !important;
    font-weight: 800 !important;
    border: none !important;
    padding: 0.35rem 0.95rem !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button:hover {
    background-color: #D97706 !important;
    color: #FFFFFF !important;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.25rem 0.2rem 1rem 0.2rem;
}
.sb-logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #FACC15 0%, #F59E0B 100%);
    color: #14532D;
    font-weight: 800;
    font-size: 1.25rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(250, 204, 21, 0.35);
}
.sb-name { font-size: 1.15rem; font-weight: 800; color: #FFFFFF !important; line-height: 1.15; }
.sb-sub { font-size: 0.76rem; font-weight: 600; color: #FEF08A !important; }

/* Top Header Banner */
.top-title {
    font-size: 1.95rem;
    font-weight: 800;
    color: #14532D !important;
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.2;
}
.top-sub {
    font-size: 0.92rem;
    font-weight: 500;
    color: #334155 !important;
    margin: 0.25rem 0 0 0;
}
.top-actions {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 0.6rem;
    padding-top: 0.25rem;
}
.pill-badge-green {
    background-color: #16A34A;
    color: #FFFFFF !important;
    border-radius: 9999px;
    padding: 0.45rem 1rem;
    font-size: 0.8rem;
    font-weight: 700;
    box-shadow: 0 2px 6px rgba(22, 163, 74, 0.25);
}
.pill-badge-gold {
    background-color: #F59E0B;
    color: #0F172A !important;
    border-radius: 9999px;
    padding: 0.45rem 1rem;
    font-size: 0.8rem;
    font-weight: 800;
    box-shadow: 0 2px 6px rgba(245, 158, 11, 0.25);
}

/* Search Input */
[data-testid="stMain"] div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border-radius: 9999px !important;
    border: 2px solid #CBD5E1 !important;
    padding-left: 0.75rem !important;
}
[data-testid="stMain"] div[data-baseweb="input"] input {
    color: #0F172A !important;
    font-weight: 500 !important;
}

/* 4 Bright Colorful KPI Cards */
.kpi-card-gold {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    border-top: 5px solid #F59E0B;
    border-left: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.kpi-card-green {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    border-top: 5px solid #16A34A;
    border-left: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.kpi-card-coral {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    border-top: 5px solid #EA580C;
    border-left: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.kpi-card-blue {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    border-top: 5px solid #0284C7;
    border-left: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.kpi-head {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 0.85rem;
}
.kpi-ico-gold {
    width: 38px; height: 38px; border-radius: 10px;
    background-color: #F59E0B; color: #FFFFFF !important;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; font-weight: 800;
}
.kpi-ico-green {
    width: 38px; height: 38px; border-radius: 10px;
    background-color: #16A34A; color: #FFFFFF !important;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; font-weight: 800;
}
.kpi-ico-coral {
    width: 38px; height: 38px; border-radius: 10px;
    background-color: #EA580C; color: #FFFFFF !important;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; font-weight: 800;
}
.kpi-ico-blue {
    width: 38px; height: 38px; border-radius: 10px;
    background-color: #0284C7; color: #FFFFFF !important;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; font-weight: 800;
}
.kpi-title { font-size: 0.88rem; font-weight: 700; color: #334155 !important; }
.kpi-row { display: flex; align-items: baseline; gap: 0.6rem; }
.kpi-num { font-size: 1.9rem; font-weight: 800; color: #0F172A !important; letter-spacing: -0.02em; line-height: 1; }
.kpi-delta-green { font-size: 0.78rem; color: #FFFFFF !important; font-weight: 700; background: #16A34A; padding: 0.2rem 0.55rem; border-radius: 9999px; }
.kpi-delta-amber { font-size: 0.78rem; color: #0F172A !important; font-weight: 700; background: #FDE047; padding: 0.2rem 0.55rem; border-radius: 9999px; }
.kpi-delta-coral { font-size: 0.78rem; color: #FFFFFF !important; font-weight: 700; background: #EA580C; padding: 0.2rem 0.55rem; border-radius: 9999px; }
.kpi-delta-blue { font-size: 0.78rem; color: #FFFFFF !important; font-weight: 700; background: #0284C7; padding: 0.2rem 0.55rem; border-radius: 9999px; }

/* White Bento Cards */
.bento {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 1.3rem 1.45rem;
    border: 1px solid #CBD5E1;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}
.bento-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.9rem;
}
.bento-h { font-size: 1.05rem; font-weight: 800; color: #14532D !important; margin: 0; }
.bento-pill {
    font-size: 0.75rem;
    font-weight: 700;
    color: #FFFFFF !important;
    background-color: #16A34A;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
}

/* 2x2 Bright Colorful Crop Category Tiles */
.cat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.65rem; }
.cat-tile-0 { background: #DCFCE7; border: 1.5px solid #22C55E; border-radius: 12px; padding: 0.7rem 0.8rem; }
.cat-tile-1 { background: #FEF3C7; border: 1.5px solid #F59E0B; border-radius: 12px; padding: 0.7rem 0.8rem; }
.cat-tile-2 { background: #E0F2FE; border: 1.5px solid #0EA5E9; border-radius: 12px; padding: 0.7rem 0.8rem; }
.cat-tile-3 { background: #FCE7F3; border: 1.5px solid #EC4899; border-radius: 12px; padding: 0.7rem 0.8rem; }
.cat-lbl { font-size: 0.88rem; font-weight: 800; color: #0F172A !important; }
.cat-val { font-size: 0.76rem; font-weight: 700; color: #334155 !important; margin-top: 0.15rem; }

/* Scheme Action Card */
.scheme-card {
    background: linear-gradient(135deg, #15803D 0%, #0D9488 100%);
    border-radius: 16px;
    padding: 1.3rem 1.45rem;
    color: #FFFFFF !important;
    box-shadow: 0 6px 18px rgba(21, 128, 61, 0.22);
}
.scheme-tag {
    display: inline-block;
    background-color: #FACC15;
    color: #0F172A !important;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 0.22rem 0.65rem;
    border-radius: 9999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.5rem;
}
.scheme-title { font-size: 1.08rem; font-weight: 800; color: #FFFFFF !important; margin: 0 0 0.3rem 0; }
.scheme-desc { font-size: 0.84rem; font-weight: 500; color: #F0FDF4 !important; line-height: 1.45; margin: 0; }

/* Vibrant Pill Buttons */
[data-testid="stMain"] div.stButton > button,
[data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button,
[data-testid="stMain"] div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #16A34A 0%, #15803D 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9999px !important;
    padding: 0.62rem 1.8rem !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    box-shadow: 0 4px 12px rgba(22, 163, 74, 0.28) !important;
}
[data-testid="stMain"] div.stButton > button:hover,
[data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stMain"] div[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(135deg, #15803D 0%, #14532D 100%) !important;
    color: #FFFFFF !important;
}

/* Main Canvas Selectboxes & Form Cards */
[data-testid="stMain"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    border: 2px solid #CBD5E1 !important;
}
[data-testid="stMain"] div[data-baseweb="select"] span,
[data-testid="stMain"] div[data-baseweb="select"] div {
    color: #0F172A !important;
    font-weight: 600 !important;
}
[data-testid="stMain"] [data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border-radius: 16px !important;
    border: 1.5px solid #CBD5E1 !important;
    padding: 1.5rem !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. MODEL LOADING & HELPER FUNCTIONS
# ==========================================
def train_dummy_models():
    n_samples = 1000
    data = {
        "Credit_Score": np.random.randint(300, 850, n_samples),
        "Annual_Income": np.random.randint(50000, 1000000, n_samples),
        "Current_Debt": np.random.randint(0, 500000, n_samples),
        "Land_Size": np.random.uniform(0.5, 20.0, n_samples),
        "Gender": np.random.choice(["Male", "Female"], n_samples),
        "Region": np.random.choice(["North", "South", "East", "West"], n_samples),
        "Crop_Type": np.random.choice(["Rice", "Wheat", "Cotton", "Sugarcane"], n_samples),
        "Previous_Loan": np.random.choice(["True", "False"], n_samples),
        "Subsidy_Access": np.random.choice(["True", "False"], n_samples),
        "Loan_Status": np.random.choice([0, 1], n_samples)
    }
    df = pd.DataFrame(data)
    categorical_cols = ["Gender", "Region", "Crop_Type", "Previous_Loan", "Subsidy_Access"]
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    X = df_encoded.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]
    base_model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
    base_model.fit(X, y)
    fair_model = base_model
    try:
        explainer = shap.TreeExplainer(base_model)
    except Exception:
        explainer = None
    return base_model, fair_model, explainer

@st.cache_resource
def load_models():
    try:
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        BASE_DIR = os.path.dirname(SCRIPT_DIR)
        model_base_path = os.path.join(BASE_DIR, "models", "base_model.pkl")
        model_fair_path = os.path.join(BASE_DIR, "models", "fair_model.pkl")

        if not os.path.exists(model_base_path) or not os.path.exists(model_fair_path):
            BASE_DIR = SCRIPT_DIR
            model_base_path = os.path.join(BASE_DIR, "models", "base_model.pkl")
            model_fair_path = os.path.join(BASE_DIR, "models", "fair_model.pkl")
            if not os.path.exists(model_base_path):
                return train_dummy_models()

        base_model = joblib.load(model_base_path)
        fair_model = joblib.load(model_fair_path)
        explainer = None

        if hasattr(base_model, 'feature_names_in_'):
            st.session_state.training_cols = base_model.feature_names_in_
        else:
            st.error(t("error_no_feature_names"))
            st.stop()

        if hasattr(base_model, 'predict'):
            try:
                explainer = shap.TreeExplainer(base_model)
            except Exception:
                pass
        return base_model, fair_model, explainer
    except Exception:
        return train_dummy_models()

def generate_pdf_bytes(total_farmers, approved, approved_pct, denied, denied_pct, suggestions):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()
    elements.append(Paragraph(f"<b>{t('app_title')} — Farmer Loan Summary</b>", styles["Title"]))
    elements.append(Spacer(1, 12))
    summary_data = [
        ["Metric", "Value"],
        [t("metric_total_farmers"), str(total_farmers)],
        [t("metric_approved"), f"{approved} ({approved_pct}%)"],
        [t("metric_not_approved"), f"{denied} ({denied_pct}%)"]
    ]
    table = Table(summary_data)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
    ]))
    elements.append(table)
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"<b>{t('page_suggestions_recommendations')}</b>", styles["Heading2"]))
    for s in suggestions:
        elements.append(Paragraph(f"• {s}", styles["Normal"]))
    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

def get_advice(feature_name, shap_value):
    base_feature = feature_name
    value_suffix = ""
    known_suffixes = ['True', 'False', 'Male', 'North', 'South', 'East', 'West', 'Yes', 'No', 'Rice', 'Wheat', 'Cotton']
    if '_' in feature_name:
        parts = feature_name.split('_')
        if parts[-1] in known_suffixes or parts[-1].isdigit():
            base_feature = '_'.join(parts[:-1])
            value_suffix = "_" + parts[-1]
        elif base_feature.startswith("Crop_Type") and len(parts) > 1:
            base_feature = "Crop_Type"
            value_suffix = "_" + parts[-1]
    direction = "pos" if shap_value > 0 else "neg"
    specific_advice_key = f"advice_{base_feature}{value_suffix}_{direction}"
    advice = t(specific_advice_key)
    if advice == f"_{specific_advice_key}_":
        base_advice_key = f"advice_{base_feature}_{direction}"
        advice = t(base_advice_key)
        if advice == f"_{base_advice_key}_":
            advice = t("advice_default")
    return advice

def suggest_schemes(farmer_data):
    suggested = []
    local_farmer_data = farmer_data.copy()
    for col in ['Land_Size', 'Annual_Income', 'Age']:
        if col in local_farmer_data:
            local_farmer_data[col] = pd.to_numeric(local_farmer_data[col], errors='coerce')
        else:
            local_farmer_data[col] = np.nan
    for scheme_id, info in SCHEME_INFO.items():
        try:
            if info["conditions"](local_farmer_data):
                suggested.append(scheme_id)
        except Exception:
            pass
    return suggested

def log_usage(log_type, info_dict):
    try:
        with open("loan_app_log.txt", "a", encoding="utf-8") as f:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"TIMESTAMP: {timestamp}, TYPE: {log_type}, INFO: {info_dict}\n")
    except Exception:
        pass

# ==========================================
# 5. HIGH-CONTRAST COLORFUL SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown(f"""
<div class="sb-brand">
<div class="sb-logo">🌾</div>
<div>
<div class="sb-name">{t('sidebar_title')}</div>
<div class="sb-sub">{t('sidebar_slogan')}</div>
</div>
</div>
""", unsafe_allow_html=True)

    base_model, fair_model, explainer = load_models()
    if hasattr(base_model, 'feature_names_in_'):
        st.session_state.training_cols = base_model.feature_names_in_
    elif hasattr(base_model, 'n_features_in_'):
        st.session_state.training_cols = [
            "Credit_Score", "Annual_Income", "Current_Debt", "Land_Size",
            "Gender_Male", "Region_North", "Region_South", "Region_East",
            "Region_West", "Crop_Type_Rice", "Crop_Type_Sugarcane",
            "Crop_Type_Wheat", "Previous_Loan_True", "Subsidy_Access_True"
        ]

    menu_options = [
        t("nav_predictions"),
        t("nav_try_details"),
        t("nav_fairness"),
        t("nav_data_insights"),
        t("nav_ai_suggestions"),
        t("nav_download"),
        t("nav_email"),
        t("nav_admin"),
    ]
    menu_icons = [
        "grid-fill",
        "check2-circle",
        "people",
        "pie-chart",
        "lightbulb",
        "file-earmark-arrow-down",
        "envelope",
        "shield-lock",
    ]

    # Crisp White Card Menu with Bold Dark Text & Vibrant Green Active Pill
    selected = option_menu(
        menu_title=None,
        options=menu_options,
        icons=menu_icons,
        default_index=0,
        orientation="vertical",
        styles={
            "container": {
                "padding": "0.45rem !important",
                "background-color": "#FFFFFF",
                "border-radius": "14px",
            },
            "icon": {"color": "#16A34A", "font-size": "16px"},
            "nav-link": {
                "font-size": "14.5px",
                "font-weight": "700",
                "color": "#0F172A",
                "border-radius": "10px",
                "padding": "0.6rem 0.85rem",
                "margin": "3px 0",
                "background-color": "#FFFFFF",
            },
            "nav-link-selected": {
                "background-color": "#15803D",
                "color": "#FFFFFF",
                "font-weight": "800",
            },
        },
    )

    st.markdown("<hr style='border-color:#22C55E; margin:0.9rem 0;'>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.84rem; font-weight:800; color:#FEF08A; margin-bottom:0.4rem;'>{t('sidebar_upload_header')}</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
    if uploaded_file is None:
        st.session_state.data_processed = False

    st.markdown("<hr style='border-color:#22C55E; margin:0.9rem 0;'>", unsafe_allow_html=True)
    lang_options = ["English", "Kannada", "Hindi"]
    default_ix = lang_options.index(st.session_state.lang) if st.session_state.lang in lang_options else 0
    lang_choice = st.selectbox("Language / ಭಾಷೆ / भाषा", lang_options, index=default_ix)
    if st.session_state.lang != lang_choice:
        st.session_state.lang = lang_choice
        st.rerun()

# ==========================================
# 6. CSV PROCESSING LOGIC
# ==========================================
required_numeric = ["Credit_Score", "Annual_Income", "Current_Debt", "Land_Size"]
required_categorical = ["Gender", "Crop_Type", "Previous_Loan", "Region", "Subsidy_Access"]

if uploaded_file is not None and not st.session_state.get('data_processed', False):
    try:
        df_orig = pd.read_csv(uploaded_file)
        df = df_orig.copy()

        if "Land_Area_Acres" in df.columns and "Land_Size" not in df.columns:
            df["Land_Size"] = df["Land_Area_Acres"]
            df_orig["Land_Size"] = df_orig["Land_Area_Acres"]
        if "Loan_Amount" in df.columns and "Current_Debt" not in df.columns:
            df["Current_Debt"] = df["Loan_Amount"]
            df_orig["Current_Debt"] = df_orig["Loan_Amount"]

        st.session_state.df_orig = df_orig
        log_usage("File Upload", {"filename": uploaded_file.name, "farmers": len(df_orig)})

        categorical_cols = [f for f in required_categorical if f in df.columns]
        for col in categorical_cols:
            df[col] = df[col].astype(str)
        df_encoded_temp = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dummy_na=False)

        training_cols = st.session_state.training_cols
        df_encoded_aligned = df_encoded_temp.copy()
        for col in set(training_cols) - set(df_encoded_aligned.columns):
            df_encoded_aligned[col] = 0
        extra_in_df = list(set(df_encoded_aligned.columns) - set(training_cols))
        df_encoded_aligned = df_encoded_aligned.drop(columns=extra_in_df)[training_cols]
        st.session_state.df_encoded = df_encoded_aligned

        predictions = fair_model.predict(st.session_state.df_encoded)
        st.session_state.df_orig["Loan_Prediction_Result"] = predictions
        st.session_state.base_preds = base_model.predict(st.session_state.df_encoded)
        st.session_state.data_processed = True

        def recommend(row):
            if row["Loan_Prediction_Result"] == 1:
                cs = pd.to_numeric(row.get("Credit_Score"), errors='coerce')
                return t("rec_eligible_low") if pd.notna(cs) and cs >= 700 else t("rec_eligible_med")
            return t("rec_not_eligible")

        st.session_state.df_orig["Recommendation_Result"] = st.session_state.df_orig.apply(recommend, axis=1)
        st.rerun()
    except Exception as e:
        st.error(t("error_csv_read").format(e=e))
        st.session_state.data_processed = False
        st.stop()

# ==========================================
# 7. TOP HEADER ROW (PRESERVING "Overview Your Loans")
# ==========================================
hdr1, hdr2, hdr3 = st.columns([2.4, 1.3, 1.0])
with hdr1:
    st.markdown(f"""
<h1 class="top-title">{t('app_title')}</h1>
<p class="top-sub">{t('app_subtitle')}</p>
""", unsafe_allow_html=True)
with hdr2:
    search_query = st.text_input("Search", placeholder="Search farmer ID, crop, or region...", label_visibility="collapsed")
with hdr3:
    status_label = "Live CSV Data" if (uploaded_file is not None and st.session_state.get('data_processed', False)) else "Sample View"
    st.markdown(f"""
<div class="top-actions">
<span class="pill-badge-gold">{st.session_state.lang}</span>
<span class="pill-badge-green">{status_label}</span>
</div>
""", unsafe_allow_html=True)

st.write("")

# ==========================================
# 8. DATA PREPARATION (LIVE CSV OR SAMPLE PREVIEW)
# ==========================================
data_ready = st.session_state.get('data_processed', False) and uploaded_file is not None

if data_ready:
    df_display = st.session_state.df_orig
    numeric_features = [f for f in required_numeric if f in df_display.columns]
    categorical_cols = [f for f in required_categorical if f in df_display.columns]

    total_farmers = len(df_display)
    approved = int(df_display["Loan_Prediction_Result"].sum())
    denied = total_farmers - approved
    approved_pct = round((approved / total_farmers) * 100, 1) if total_farmers > 0 else 0.0
    denied_pct = round(100 - approved_pct, 1)

    if "Credit_Score" in df_display.columns:
        cs_s = pd.to_numeric(df_display["Credit_Score"], errors="coerce").dropna()
        avg_cs = int(cs_s.mean()) if not cs_s.empty else 680
        min_cs = int(cs_s.min()) if not cs_s.empty else 520
        max_cs = int(cs_s.max()) if not cs_s.empty else 810
    else:
        avg_cs, min_cs, max_cs = 680, 520, 810

    feature_importance = None
    if explainer and hasattr(base_model, "feature_importances_") and 'training_cols' in st.session_state:
        try:
            feature_importance = pd.DataFrame({
                "Feature": st.session_state.training_cols,
                "Importance": base_model.feature_importances_
            }).sort_values(by="Importance", ascending=False)
        except Exception:
            pass

    fairness_summary = []
    fairness_df = None
    for feature in [f for f in ["Gender", "Region"] if f in df_display.columns]:
        try:
            mf = MetricFrame(
                metrics=selection_rate,
                y_true=df_display["Loan_Prediction_Result"],
                y_pred=df_display["Loan_Prediction_Result"],
                sensitive_features=df_display[feature]
            )
            fairness_summary.append({"Feature": feature, "Fairness_Gap": mf.by_group.max() - mf.by_group.min()})
        except Exception:
            pass
    if fairness_summary:
        fairness_df = pd.DataFrame(fairness_summary)

    suggestions_keys = ["suggestion_clear_docs", "suggestion_govt_schemes"]
    if fairness_df is not None and not fairness_df.empty and (fairness_df['Fairness_Gap'] > 0.2).any():
        suggestions_keys.insert(0, "suggestion_check_fairness")
    suggestions = [t(k) for k in suggestions_keys]
else:
    df_display = pd.DataFrame({
        "Farmer_ID": ["F-101", "F-102", "F-103", "F-104", "F-105", "F-106", "F-107", "F-108"],
        "Crop_Type": ["Rice", "Wheat", "Cotton", "Sugarcane", "Rice", "Wheat", "Cotton", "Rice"],
        "Region": ["South", "North", "West", "South", "East", "North", "West", "South"],
        "Credit_Score": [735, 610, 770, 580, 705, 690, 750, 625],
        "Annual_Income": [540000, 290000, 690000, 220000, 480000, 420000, 610000, 310000],
        "Current_Debt": [80000, 210000, 95000, 260000, 110000, 130000, 75000, 195000],
        "Land_Size": [6.5, 2.5, 8.0, 2.0, 5.0, 4.5, 7.2, 3.0],
        "Loan_Prediction_Result": [1, 0, 1, 0, 1, 1, 1, 0],
        "Recommendation_Result": ["Eligible (Strong)", "Needs Review", "Eligible (Strong)", "Needs Review", "Eligible (Strong)", "Eligible", "Eligible (Strong)", "Needs Review"]
    })
    numeric_features = ["Credit_Score", "Annual_Income", "Current_Debt", "Land_Size"]
    categorical_cols = ["Crop_Type", "Region"]
    total_farmers, approved, denied = 8, 5, 3
    approved_pct, denied_pct = 62.5, 37.5
    avg_cs, min_cs, max_cs = 683, 580, 770
    feature_importance, fairness_df = None, None
    suggestions = [t("suggestion_clear_docs"), t("suggestion_govt_schemes")]

# ==========================================
# 9. TOP 4 BRIGHT COLORFUL KPI CARDS
# ==========================================
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
<div class="kpi-card-gold">
<div class="kpi-head">
<div class="kpi-ico-gold">👨‍🌾</div>
<div class="kpi-title">{t('metric_total_farmers')}</div>
</div>
<div class="kpi-row">
<div class="kpi-num">{total_farmers:,}</div>
<span class="kpi-delta-amber">Total Profiles</span>
</div>
</div>
""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
<div class="kpi-card-green">
<div class="kpi-head">
<div class="kpi-ico-green">✓</div>
<div class="kpi-title">{t('metric_approved')}</div>
</div>
<div class="kpi-row">
<div class="kpi-num">{approved:,}</div>
<span class="kpi-delta-green">{approved_pct}% Eligible</span>
</div>
</div>
""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
<div class="kpi-card-coral">
<div class="kpi-head">
<div class="kpi-ico-coral">!</div>
<div class="kpi-title">{t('metric_not_approved')}</div>
</div>
<div class="kpi-row">
<div class="kpi-num">{denied:,}</div>
<span class="kpi-delta-coral">{denied_pct}% Review</span>
</div>
</div>
""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
<div class="kpi-card-blue">
<div class="kpi-head">
<div class="kpi-ico-blue">★</div>
<div class="kpi-title">{t('metric_avg_score')}</div>
</div>
<div class="kpi-row">
<div class="kpi-num">{avg_cs}</div>
<span class="kpi-delta-blue">Range {min_cs}–{max_cs}</span>
</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 10. MAIN VIEWS
# ==========================================
if selected == t("nav_predictions"):
    col_l, col_m, col_r = st.columns([1.05, 1.55, 1.1], gap="medium")

    # --- LEFT COLUMN: Colorful Crop Categories + Approval Donut ---
    with col_l:
        cat_col = "Crop_Type" if "Crop_Type" in df_display.columns else ("Region" if "Region" in df_display.columns else None)
        if cat_col:
            counts = df_display[cat_col].astype(str).value_counts().head(4)
            tiles_html = ""
            for idx_t, (k, v) in enumerate(counts.items()):
                tiles_html += f'<div class="cat-tile-{idx_t % 4}"><div class="cat-lbl">{k}</div><div class="cat-val">{v} farmers</div></div>'
        else:
            tiles_html = '<div class="cat-tile-0"><div class="cat-lbl">All Farms</div><div class="cat-val">Active</div></div>'

        st.markdown(f"""
<div class="bento">
<div class="bento-top">
<div class="bento-h">Crops &amp; Categories</div>
<span class="bento-pill">{cat_col or 'Portfolio'}</span>
</div>
<div class="cat-grid">{tiles_html}</div>
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div class="bento" style="padding-bottom:0.4rem;">
<div class="bento-top">
<div class="bento-h">Approval Progress</div>
<span class="bento-pill">{approved_pct}% Ready</span>
</div>
""", unsafe_allow_html=True)

        donut_fig = go.Figure(
            data=[
                go.Pie(
                    labels=[t("metric_approved"), t("metric_not_approved")],
                    values=[max(approved, 0), max(denied, 0)],
                    hole=0.62,
                    marker=dict(colors=["#16A34A", "#F97316"]),
                    textinfo="percent",
                    textfont=dict(size=13, color="#FFFFFF"),
                )
            ]
        )
        donut_fig.update_layout(
            height=205,
            margin=dict(t=5, b=28, l=5, r=5),
            paper_bgcolor="#FFFFFF",
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.25,
                xanchor="center",
                x=0.5,
                font=dict(size=12, color="#0F172A"),
            ),
        )
        st.plotly_chart(donut_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # --- CENTER COLUMN: Bright Credit Score Chart + Interactive Farmer Inspector ---
    with col_m:
        st.markdown("""
<div class="bento" style="padding-bottom:0.35rem;">
<div class="bento-top">
<div class="bento-h">Farmer Credit Score Overview</div>
<span class="bento-pill">Green = Eligible · Orange = Needs Review</span>
</div>
""", unsafe_allow_html=True)

        chart_df = df_display.head(10).copy()
        x_lbls = chart_df["Farmer_ID"].astype(str) if "Farmer_ID" in chart_df.columns else [f"Farmer {i+1}" for i in range(len(chart_df))]
        y_scores = pd.to_numeric(chart_df["Credit_Score"], errors="coerce").fillna(650) if "Credit_Score" in chart_df.columns else [680]*len(chart_df)
        bar_cols = ["#16A34A" if v == 1 else "#F97316" for v in chart_df["Loan_Prediction_Result"]]

        bar_fig = go.Figure(
            data=[
                go.Bar(
                    x=x_lbls,
                    y=y_scores,
                    marker_color=bar_cols,
                    marker_line_width=0,
                    width=0.48,
                    hovertemplate="<b>%{x}</b><br>Credit Score: %{y}<extra></extra>",
                )
            ]
        )
        bar_fig.update_layout(
            height=220,
            margin=dict(t=10, b=20, l=25, r=15),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis=dict(range=[300, 860], showgrid=True, gridcolor="#E2E8F0", title=None, tickfont=dict(color="#0F172A")),
            xaxis=dict(showgrid=False, title=None, tickfont=dict(color="#0F172A")),
        )
        st.plotly_chart(bar_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Interactive Farmer Report Card
        st.markdown(f"""
<div class="bento" style="margin-bottom:0.5rem;">
<div class="bento-top">
<div class="bento-h">{t('page_pred_individual_header')}</div>
<span class="bento-pill">Select Farmer Below</span>
</div>
</div>
""", unsafe_allow_html=True)

        farmer_options = [
            f"{df_display.iloc[i].get('Farmer_ID', f'Farmer #{i+1}')} — {df_display.iloc[i].get('Crop_Type', 'Farm')} ({df_display.iloc[i].get('Recommendation_Result', '')})"
            for i in range(len(df_display))
        ]
        chosen_idx = st.selectbox("Select farmer", range(len(farmer_options)), format_func=lambda i: farmer_options[i], label_visibility="collapsed")
        selected_farmer = df_display.iloc[chosen_idx]

        is_elig = int(selected_farmer.get("Loan_Prediction_Result", 0)) == 1
        fid_str = selected_farmer.get('Farmer_ID', f'Farmer #{chosen_idx+1}')
        if is_elig:
            st.markdown(f"""
<div style="background:#DCFCE7; border:2px solid #16A34A; border-radius:12px; padding:1rem 1.2rem; margin:0.4rem 0 0.8rem 0; color:#14532D;">
<div style="font-weight:800; font-size:1rem;">✅ {fid_str}: {t('page_try_details_approved')}</div>
<div style="font-weight:600; font-size:0.88rem; margin-top:0.2rem;">
Credit Score: <strong>{selected_farmer.get('Credit_Score', 'N/A')}</strong> &nbsp;|&nbsp; Land: <strong>{selected_farmer.get('Land_Size', 'N/A')} acres</strong>
</div>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div style="background:#FEF3C7; border:2px solid #F59E0B; border-radius:12px; padding:1rem 1.2rem; margin:0.4rem 0 0.8rem 0; color:#78350F;">
<div style="font-weight:800; font-size:1rem;">⚠️ {fid_str}: {t('page_try_details_not_approved')}</div>
<div style="font-weight:600; font-size:0.88rem; margin-top:0.2rem;">
Credit Score: <strong>{selected_farmer.get('Credit_Score', 'N/A')}</strong> &nbsp;|&nbsp; Existing Debt: <strong>₹{selected_farmer.get('Current_Debt', 'N/A')}</strong>
</div>
</div>
""", unsafe_allow_html=True)

        if data_ready and explainer:
            try:
                shap_out = explainer.shap_values(st.session_state.df_encoded)
                feat_names = st.session_state.df_encoded.columns
                if isinstance(shap_out, list) and len(shap_out) >= 2:
                    ind_shap = shap_out[1][chosen_idx]
                elif isinstance(shap_out, np.ndarray) and shap_out.ndim == 3:
                    ind_shap = shap_out[chosen_idx, :, 1]
                else:
                    ind_shap = shap_out[chosen_idx]

                sdf = pd.DataFrame({'feature': feat_names, 'shap': np.array(ind_shap).flatten()})
                h_col1, h_col2 = st.columns(2)
                with h_col1:
                    st.markdown(f"**✅ {t('page_pred_factors_helping')}**")
                    pos_df = sdf[sdf['shap'] > 0.01].sort_values(by='shap', ascending=False).head(2)
                    if not pos_df.empty:
                        for _, r in pos_df.iterrows():
                            st.write(f"• {get_advice(r['feature'], r['shap'])}")
                    else:
                        st.write(t("page_pred_no_factors"))
                with h_col2:
                    st.markdown(f"**⚠️ {t('page_pred_factors_hurting')}**")
                    neg_df = sdf[sdf['shap'] < -0.01].sort_values(by='shap', ascending=True).head(2)
                    if not neg_df.empty:
                        for _, r in neg_df.iterrows():
                            st.write(f"• {get_advice(r['feature'], r['shap'])}")
                    else:
                        st.write(t("page_pred_no_factors"))
            except Exception:
                pass

    # --- RIGHT COLUMN: Credit Score Health + Matching Government Schemes ---
    with col_r:
        score_status = "Strong Standing" if avg_cs >= 670 else "Fair Standing"
        st.markdown(f"""
<div class="bento" style="text-align:center;">
<div class="bento-top">
<div class="bento-h">Credit Score Health</div>
<span class="bento-pill">{score_status}</span>
</div>
<div style="width:102px; height:102px; border-radius:50%; background:linear-gradient(135deg, #22C55E 0%, #15803D 100%);
border:4px solid #FACC15; margin:0.5rem auto 0.9rem auto; display:flex; flex-direction:column; align-items:center; justify-content:center;
box-shadow: 0 6px 14px rgba(22, 163, 74, 0.25);">
<span style="font-size:1.55rem; font-weight:800; color:#FFFFFF; line-height:1;">{avg_cs}</span>
<span style="font-size:0.68rem; font-weight:800; color:#FEF08A; margin-top:2px;">AVERAGE</span>
</div>
<div style="display:flex; justify-content:space-around; border-top:1.5px solid #E2E8F0; padding-top:0.8rem;">
<div>
<div style="font-size:0.74rem; font-weight:600; color:#475569;">Minimum</div>
<div style="font-size:1.02rem; font-weight:800; color:#EA580C;">{min_cs}</div>
</div>
<div>
<div style="font-size:0.74rem; font-weight:600; color:#475569;">Average</div>
<div style="font-size:1.02rem; font-weight:800; color:#16A34A;">{avg_cs}</div>
</div>
<div>
<div style="font-size:0.74rem; font-weight:600; color:#475569;">Maximum</div>
<div style="font-size:1.02rem; font-weight:800; color:#0284C7;">{max_cs}</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div class="scheme-card">
<span class="scheme-tag">Recommended Scheme</span>
<div class="scheme-title">{t('scheme_kcc_name')}</div>
<p class="scheme-desc">{t('scheme_kcc_desc')}</p>
</div>
""", unsafe_allow_html=True)

        st.write("")
        matched_schemes = suggest_schemes(selected_farmer)
        if matched_schemes:
            with st.expander(f"📋 {t('page_pred_scheme_header')} ({len(matched_schemes)})", expanded=True):
                for sid in matched_schemes:
                    sc = SCHEME_INFO[sid]
                    st.markdown(f"**{t(sc['name_key'])}** — {t(sc['desc_key'])} ([Apply / Info]({sc['link']}))")

    # --- FULL SEARCHABLE TABLE BELOW BENTO GRID ---
    filtered_df = df_display.copy()
    if search_query.strip():
        mask = filtered_df.astype(str).apply(lambda col: col.str.contains(search_query.strip(), case=False, na=False)).any(axis=1)
        filtered_df = filtered_df[mask]

    st.markdown(f"""
<div class="bento" style="margin-top:0.5rem; padding-bottom:0.5rem;">
<div class="bento-top">
<div class="bento-h">{t('page_pred_table_header')}</div>
<span class="bento-pill">{len(filtered_df)} Farmers</span>
</div>
</div>
""", unsafe_allow_html=True)

    disp_cols = ["Farmer_ID", "Recommendation_Result"] + numeric_features + categorical_cols
    disp_cols = [c for c in disp_cols if c in filtered_df.columns]
    st.dataframe(filtered_df[disp_cols], use_container_width=True, height=240)

elif selected == t("nav_try_details"):
    st.markdown(f"""
<div class="bento">
<div class="bento-top">
<div class="bento-h">{t('page_try_details_title')}</div>
<span class="bento-pill">Instant Check</span>
</div>
<p style="font-size:0.9rem; font-weight:500; color:#334155; margin:0;">
Move the sliders below to match your farm details and instantly see your loan eligibility and matching government schemes.
</p>
</div>
""", unsafe_allow_html=True)

    new_input = {}
    col1, col2 = st.columns(2, gap="large")

    if data_ready:
        idx = st.slider(t("page_try_details_slider"), 0, len(df_display) - 1, 0)
        base = df_display.iloc[idx].to_dict()
        with col1:
            st.subheader(t("page_try_details_profile"))
            for f in ["Gender", "Region"]:
                if f in df_display.columns:
                    opts = sorted([str(x) for x in df_display[f].unique() if pd.notna(x)])
                    b_str = str(base.get(f, ''))
                    new_input[f] = st.selectbox(t(f), opts, index=opts.index(b_str) if b_str in opts else 0, key=f"wi_{f}", format_func=lambda x: t(str(x)))
            st.subheader(t("page_try_details_financials"))
            for f in ["Credit_Score", "Annual_Income", "Current_Debt"]:
                if f in df_display.columns:
                    ncol = pd.to_numeric(df_display[f], errors='coerce').dropna()
                    if not ncol.empty:
                        mn, mx = float(ncol.min()), float(ncol.max())
                        bv = pd.to_numeric(base.get(f), errors='coerce')
                        dv = max(mn, min(mx, float(bv) if pd.notna(bv) else mn))
                        stp = 10.0 if f == "Credit_Score" else 5000.0
                        new_input[f] = st.slider(t(f), mn, mx, dv, step=stp, key=f"wi_{f}")
        with col2:
            st.subheader(t("page_try_details_farm"))
            for f in ["Land_Size"]:
                if f in df_display.columns:
                    ncol = pd.to_numeric(df_display[f], errors='coerce').dropna()
                    if not ncol.empty:
                        mn, mx = float(ncol.min()), float(ncol.max())
                        bv = pd.to_numeric(base.get(f), errors='coerce')
                        dv = max(mn, min(mx, float(bv) if pd.notna(bv) else mn))
                        new_input[f] = st.slider(t(f), mn, mx, dv, step=0.5, key=f"wi_{f}")
            for f in ["Crop_Type", "Previous_Loan", "Subsidy_Access"]:
                if f in df_display.columns:
                    opts = sorted([str(x) for x in df_display[f].unique() if pd.notna(x)])
                    b_str = str(base.get(f, ''))
                    new_input[f] = st.selectbox(t(f), opts, index=opts.index(b_str) if b_str in opts else 0, key=f"wi_{f}", format_func=lambda x: t(str(x)))
    else:
        with col1:
            st.subheader(t("page_try_details_profile"))
            for f in ["Gender", "Region"]:
                new_input[f] = st.selectbox(t(f), DEFAULT_INPUTS[f]["options"], index=DEFAULT_INPUTS[f]["options"].index(DEFAULT_INPUTS[f]["default"]), key=f"wid_{f}", format_func=lambda x: t(str(x)))
            st.subheader(t("page_try_details_financials"))
            for f in ["Credit_Score", "Annual_Income", "Current_Debt"]:
                new_input[f] = st.slider(t(f), DEFAULT_INPUTS[f]["min"], DEFAULT_INPUTS[f]["max"], DEFAULT_INPUTS[f]["default"], step=DEFAULT_INPUTS[f]["step"], key=f"wid_{f}")
        with col2:
            st.subheader(t("page_try_details_farm"))
            for f in ["Land_Size"]:
                new_input[f] = st.slider(t(f), DEFAULT_INPUTS[f]["min"], DEFAULT_INPUTS[f]["max"], DEFAULT_INPUTS[f]["default"], step=DEFAULT_INPUTS[f]["step"], key=f"wid_{f}")
            for f in ["Crop_Type", "Previous_Loan", "Subsidy_Access"]:
                new_input[f] = st.selectbox(t(f), DEFAULT_INPUTS[f]["options"], index=DEFAULT_INPUTS[f]["options"].index(DEFAULT_INPUTS[f]["default"]), key=f"wid_{f}", format_func=lambda x: t(str(x)))

    whatif_df = pd.DataFrame([new_input])
    avail_cat = [c for c in required_categorical if c in whatif_df.columns]
    whatif_enc = pd.get_dummies(whatif_df, columns=avail_cat, drop_first=True, dummy_na=False)
    t_cols = st.session_state.training_cols
    for col in set(t_cols) - set(whatif_enc.columns):
        whatif_enc[col] = 0
    whatif_enc = whatif_enc.reindex(columns=t_cols, fill_value=0)

    pred = fair_model.predict(whatif_enc)[0]
    if pred == 1:
        st.markdown(f"""
<div style="background:#DCFCE7; border:2px solid #16A34A; border-left:8px solid #15803D; border-radius:14px; padding:1.25rem 1.5rem; margin-top:1rem;">
<div style="font-size:0.78rem; font-weight:800; color:#15803D; text-transform:uppercase; letter-spacing:0.05em;">{t('page_try_details_result_header')}</div>
<div style="font-size:1.35rem; font-weight:800; color:#14532D; margin-top:0.2rem;">✅ {t('page_try_details_approved')}</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div style="background:#FEF3C7; border:2px solid #F59E0B; border-left:8px solid #D97706; border-radius:14px; padding:1.25rem 1.5rem; margin-top:1rem;">
<div style="font-size:0.78rem; font-weight:800; color:#B45309; text-transform:uppercase; letter-spacing:0.05em;">{t('page_try_details_result_header')}</div>
<div style="font-size:1.35rem; font-weight:800; color:#78350F; margin-top:0.2rem;">⚠️ {t('page_try_details_not_approved')}</div>
</div>
""", unsafe_allow_html=True)

    sim_schemes = suggest_schemes(new_input)
    if sim_schemes:
        st.write("")
        st.subheader(f"🌾 {t('page_pred_scheme_header')}")
        for sid in sim_schemes:
            sc = SCHEME_INFO[sid]
            st.markdown(f"- **{t(sc['name_key'])}:** {t(sc['desc_key'])} ([Official Portal]({sc['link']}))")

elif selected == t("nav_fairness"):
    if not data_ready:
        st.info(t("upload_file_to_start"))
    else:
        st.markdown(f'<div class="bento"><div class="bento-h">{t("page_fairness_title")}</div><p style="font-size:0.88rem; color:#334155; margin:0.25rem 0 0 0;">{t("page_fairness_explanation").format(feature="Gender & Region")}</p></div>', unsafe_allow_html=True)
        for feature in ["Gender", "Region"]:
            if feature in df_display.columns:
                try:
                    mf = MetricFrame(metrics=selection_rate, y_true=df_display["Loan_Prediction_Result"], y_pred=df_display["Loan_Prediction_Result"], sensitive_features=df_display[feature])
                    st.markdown(f"**{t('page_fairness_by').format(feature=feature)}**")
                    mf_df = mf.by_group.reset_index()
                    mf_df.columns = [feature, 'Approval Rate']
                    fig_f = px.bar(mf_df, x=feature, y='Approval Rate', color=feature, color_discrete_sequence=["#16A34A", "#F59E0B", "#0284C7", "#EC4899"], template="plotly_white")
                    fig_f.update_layout(showlegend=False, height=280)
                    st.plotly_chart(fig_f, use_container_width=True)
                except Exception as e:
                    st.warning(t("error_fairness_skipped").format(feature=feature, e=e))

elif selected == t("nav_data_insights"):
    if not data_ready:
        st.info(t("upload_file_to_start"))
    else:
        st.markdown(f'<div class="bento"><div class="bento-h">{t("page_data_insights_title")}</div></div>', unsafe_allow_html=True)
        pie_charts = {
            'Gender': t("pie_chart_gender_title"),
            'Region': t("pie_chart_region_title"),
            'Crop_Type': t("pie_chart_crop_type_title"),
            'Previous_Loan': t("pie_chart_previous_loan_title"),
            'Subsidy_Access': t("pie_chart_subsidy_access_title")
        }
        agri_palette = ["#16A34A", "#F59E0B", "#0284C7", "#EC4899", "#8B5CF6"]
        col1, col2 = st.columns(2)
        cols = [col1, col2]
        idx_c = 0
        for col_name, title in pie_charts.items():
            if col_name in df_display.columns:
                vc = df_display[col_name].astype(str).value_counts().reset_index()
                vc.columns = [col_name, 'Count']
                fig = px.pie(vc, names=col_name, values='Count', title=title, hole=0.45, color_discrete_sequence=agri_palette)
                fig.update_traces(textposition='inside', textinfo='percent+label', textfont=dict(color="#FFFFFF", size=12))
                fig.update_layout(showlegend=False, paper_bgcolor="#FFFFFF", margin=dict(t=45, b=15, l=15, r=15))
                with cols[idx_c % 2]:
                    st.plotly_chart(fig, use_container_width=True)
                idx_c += 1

elif selected == t("nav_ai_suggestions"):
    st.markdown(f'<div class="bento"><div class="bento-h">{t("page_suggestions_title")}</div></div>', unsafe_allow_html=True)
    if feature_importance is not None:
        st.subheader(t("page_suggestions_features"))
        for factor in feature_importance.head(5)['Feature']:
            st.write(f"• {t(factor) if t(factor) != f'_{factor}_' else factor.replace('_', ' ')}")
    st.subheader(t("page_suggestions_recommendations"))
    for s in suggestions:
        st.success(f"💡 {s}")

elif selected == t("nav_download"):
    if not data_ready:
        st.info(t("upload_file_to_start"))
    else:
        st.markdown(f'<div class="bento"><div class="bento-h">{t("page_download_title")}</div><p style="color:#334155;">{t("page_download_desc")}</p></div>', unsafe_allow_html=True)
        try:
            pdf_bytes = generate_pdf_bytes(total_farmers, approved, approved_pct, denied, denied_pct, suggestions)
            st.download_button(label=t("page_download_button"), data=pdf_bytes, file_name="farmer_loan_report.pdf", mime="application/pdf")
        except Exception as e:
            st.error(t("error_pdf_fail").format(e=e))

elif selected == t("nav_email"):
    if not data_ready:
        st.info(t("upload_file_to_start"))
    else:
        st.markdown(f'<div class="bento"><div class="bento-h">{t("page_email_title")}</div><p style="color:#334155;">{t("page_email_desc")}</p></div>', unsafe_allow_html=True)
        st.markdown(t("page_email_note"), unsafe_allow_html=True)
        with st.form("email_form"):
            email_user = st.text_input(t("page_email_form_sender"))
            email_pass = st.text_input(t("page_email_form_password"), type="password")
            recipient = st.text_input(t("page_email_form_recipient"))
            submitted = st.form_submit_button(t("page_email_form_button"))
        if submitted:
            if not email_user or not email_pass or not recipient:
                st.warning(t("page_email_warn_fill_fields"))
            else:
                temp_pdf_path = None
                try:
                    with st.spinner(t("page_email_spinner").format(recipient=recipient)):
                        pdf_data = generate_pdf_bytes(total_farmers, approved, approved_pct, denied, denied_pct, suggestions)
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
                            temp_pdf.write(pdf_data)
                            temp_pdf_path = temp_pdf.name
                        yag = yagmail.SMTP(email_user, email_pass)
                        yag.send(to=recipient, subject="Farmer Loan Eligibility Report", contents="Please find attached your farmer loan eligibility report.", attachments=temp_pdf_path)
                    st.success(t("page_email_success").format(recipient=recipient))
                except Exception as e:
                    st.error(t("page_email_fail").format(e=e))
                finally:
                    if temp_pdf_path and os.path.exists(temp_pdf_path):
                        os.remove(temp_pdf_path)

elif selected == t("nav_admin"):
    st.markdown(f'<div class="bento"><div class="bento-h">{t("page_admin_title")}</div></div>', unsafe_allow_html=True)
    password = st.text_input(t("page_admin_password_prompt"), type="password", key="admin_password")
    if password == "admin1button":
        if not st.session_state.get('admin_logged_in', False):
            log_usage("Admin Access", {"user": "admin"})
            st.session_state.admin_logged_in = True
        st.subheader(t("page_admin_log_header"))
        try:
            with open("loan_app_log.txt", "r", encoding="utf-8") as f:
                st.text_area("Log Data:", "".join(reversed(f.readlines())), height=300)
        except FileNotFoundError:
            st.info(t("page_admin_log_empty"))
    elif password != "":
        st.error(t("page_admin_wrong_password"))
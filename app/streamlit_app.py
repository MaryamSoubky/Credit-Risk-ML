"""Streamlit demo that sends a loan application to the FastAPI service."""
import os
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Credit Risk Demo", page_icon="💳", layout="centered")
st.title("Credit Risk Demo")
st.caption("Enter a loan application and the model scores how likely it is to default.")


@st.cache_data(ttl=10)
def api_status():
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        info = requests.get(f"{API_URL}/model-info", timeout=3).json() if health["model_loaded"] else {}
        return health, info
    except requests.RequestException:
        return None, {}


health, info = api_status()
if health is None:
    st.error(f"Cannot reach the API at {API_URL}. Start it first (see the README).")
    st.stop()
if not health["model_loaded"]:
    st.error("The API is running but no model is loaded. Run the training script first.")
    st.stop()

with st.form("loan"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", 18, 100, 30)
        income = st.number_input("Annual income", 1000, 1_000_000, 55_000, step=1000)
        home = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
        emp = st.number_input("Years employed", 0.0, 60.0, 4.0, step=1.0)
        hist = st.number_input("Credit history (years)", 0, 60, 5)
        prior = st.selectbox("Past default on file", ["N", "Y"])
    with right:
        amount = st.number_input("Loan amount", 500, 100_000, 10_000, step=500)
        rate = st.number_input("Interest rate (%)", 0.0, 40.0, 11.0, step=0.1)
        grade = st.selectbox("Loan grade", list("ABCDEFG"), index=2)
        intent = st.selectbox(
            "Loan purpose",
            ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        )
    submitted = st.form_submit_button("Score this loan", type="primary")

if submitted:
    payload = {
        "person_age": age, "person_income": income, "person_home_ownership": home,
        "person_emp_length": emp, "loan_intent": intent, "loan_grade": grade,
        "loan_amnt": amount, "loan_int_rate": rate,
        "cb_person_default_on_file": prior, "cb_person_cred_hist_length": hist,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as err:
        st.error(f"Request failed: {err}")
    else:
        score = result["risk_score"]
        c1, c2 = st.columns(2)
        c1.metric("Risk score", f"{score:.1%}")
        c2.metric("Loan to income", f"{amount / income:.1%}")
        st.progress(min(score, 1.0))
        if result["predicted_default"]:
            st.error(f"Flagged as high risk (score at or above the {result['threshold']:.0%} cutoff).")
        else:
            st.success(f"Not flagged (score below the {result['threshold']:.0%} cutoff).")
        st.caption("The score is not a calibrated probability: the model was trained with class "
                   "weights, which push scores up. Use it to rank applications.")

with st.expander("About the model"):
    st.json(info)

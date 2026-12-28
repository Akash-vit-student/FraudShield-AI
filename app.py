import uuid

from src.llm_analyst import analyse_transaction

import pandas as pd
import streamlit as st

from src.explanation_formatter import format_transaction_explanation
from src.risk_engine import assess_transaction
from src.simulator import SimulationConfig, TransactionSimulator


st.set_page_config(
    page_title="FraudShield AI 2.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stMetric"] {
        background-color: #172033;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
    }

    h1, h2, h3 {
        color: #f1f5f9;
    }

    .hero {
        background: linear-gradient(
            120deg, #172554, #164e63
        );
        padding: 30px;
        border-radius: 15px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin: 0;
    }

    .hero p {
        color: #cbd5e1;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


if "history" not in st.session_state:
    st.session_state.history = []

if "latest_explanation" not in st.session_state:
    st.session_state.latest_explanation = None


def save_to_history(assessment):

    st.session_state.history.append({
        "Transaction ID": assessment.transaction_id,
        "Type": assessment.transaction.type,
        "Amount": assessment.transaction.amount,
        "ML Score": assessment.prediction.fraud_score,
        "ML Classification": assessment.prediction.predicted_class,
        "Risk Score": assessment.risk_score,
        "Decision": assessment.decision,
        "Processing Time (ms)": round(
            assessment.total_processing_time_ms, 2
        )
    })


def show_decision(decision):

    if decision == "BLOCK":
        st.error("BLOCK — High-risk transaction")

    elif decision == "REVIEW":
        st.warning("REVIEW — Manual investigation recommended")

    else:
        st.success("ALLOW — Low risk under the demonstration policy")


def show_overview():

    st.header("Risk Monitoring Dashboard")

    history = pd.DataFrame(st.session_state.history)

    total = len(history)

    allowed = 0
    review = 0
    blocked = 0
    average_risk = 0.0

    if not history.empty:

        allowed = int(
            (history["Decision"] == "ALLOW").sum()
        )

        review = int(
            (history["Decision"] == "REVIEW").sum()
        )

        blocked = int(
            (history["Decision"] == "BLOCK").sum()
        )

        average_risk = history["Risk Score"].mean()

    columns = st.columns(5)

    columns[0].metric("Transactions", total)
    columns[1].metric("Allowed", allowed)
    columns[2].metric("Under Review", review)
    columns[3].metric("Blocked", blocked)
    columns[4].metric("Average Risk", f"{average_risk:.1f}/100")

    st.divider()

    if history.empty:

        st.info(
            "No transactions assessed yet. "
            "Use Transaction Assessment or Transaction Simulator."
        )

    else:

        left, right = st.columns(2)

        with left:

            st.subheader("Decision Distribution")

            counts = (
                history["Decision"]
                .value_counts()
                .reindex(
                    ["ALLOW", "REVIEW", "BLOCK"],
                    fill_value=0
                )
            )

            st.bar_chart(counts)

        with right:

            st.subheader("Transaction Risk Trend")

            st.line_chart(
                history["Risk Score"]
            )

        st.subheader("Recent Transactions")

        st.dataframe(
            history.tail(10),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Independent Model Evaluation")

    st.caption(
        "Results from the held-out synthetic PaySim test dataset. "
        "These are XGBoost model metrics, not hybrid policy metrics."
    )

    metrics = st.columns(4)

    metrics[0].metric("Accuracy", "99.9985%")
    metrics[1].metric("Precision", "100.00%")
    metrics[2].metric("Recall", "99.6505%")
    metrics[3].metric("F1 Score", "99.8250%")

    st.info(
        "Evaluated on 918,617 synthetic test transactions, "
        "including 4,006 fraud-labelled transactions."
    )


def show_transaction_assessment():

    st.header("Transaction Risk Assessment")

    st.caption(
        "Enter synthetic transaction details only. "
        "No real payments are processed."
    )

    with st.form("transaction_form"):

        left, right = st.columns(2)

        with left:

            transaction_type = st.selectbox(
                "Transaction Type",
                [
                    "PAYMENT",
                    "TRANSFER",
                    "CASH_OUT",
                    "CASH_IN",
                    "DEBIT"
                ]
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                max_value=1000000000.0,
                value=1500.0,
                step=100.0
            )

            sender_balance = st.number_input(
                "Sender Balance",
                min_value=0.0,
                max_value=1000000000.0,
                value=50000.0,
                step=1000.0
            )

        with right:

            receiver_balance = st.number_input(
                "Receiver Balance",
                min_value=0.0,
                max_value=1000000000.0,
                value=20000.0,
                step=1000.0
            )

            transaction_step = st.number_input(
                "Simulation Time Step",
                min_value=1,
                max_value=1000000,
                value=25,
                step=1
            )

            st.caption(
                "Time step represents a synthetic hourly interval."
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        transaction = {
            "transaction_id": f"WEB-{uuid.uuid4().hex}",
            "step": int(transaction_step),
            "type": transaction_type,
            "amount": float(amount),
            "oldbalanceOrg": float(sender_balance),
            "oldbalanceDest": float(receiver_balance)
        }

        st.session_state.latest_explanation = None

        try:

            with st.spinner("Analyzing transaction..."):

                assessment = assess_transaction(
                    transaction
                )

                explanation = format_transaction_explanation(
                    transaction
                )

                save_to_history(assessment)

                st.session_state.latest_explanation = {
                    "assessment": assessment.to_dict(),
                    "explanation": explanation
                }

        except Exception as error:

            st.error(
                f"Transaction assessment failed: {type(error).__name__}"
            )

    latest = st.session_state.latest_explanation

    if latest is not None:

        assessment = latest["assessment"]
        explanation = latest["explanation"]
        prediction = assessment["prediction"]

        st.divider()

        show_decision(assessment["decision"])

        columns = st.columns(4)

        columns[0].metric(
            "Model Score",
            f"{prediction['fraud_score']:.6f}"
        )

        columns[1].metric(
            "Risk Score",
            f"{assessment['risk_score']}/100"
        )

        columns[2].metric(
            "ML Classification",
            prediction["predicted_class"]
        )

        columns[3].metric(
            "Risk Level",
            assessment["risk_level"]
        )

        st.progress(
            assessment["risk_score"] / 100
        )

        st.caption(
            "The model score is not a calibrated fraud probability. "
            "The hybrid risk score is a separate policy score."
        )

        st.subheader("Decision Reasons")

        for reason in assessment["decision_reasons"]:

            st.write("•", reason)

        st.subheader("SHAP Feature Contributions")

        contributions = pd.DataFrame(
            explanation["all_feature_contributions"]
        )

        st.dataframe(
            contributions,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Human-Readable Explanation")

        st.write(
            explanation["human_readable_explanation"]
        )


        st.divider()
        st.subheader("Generative AI Fraud Analyst")
        st.caption("Optional Gemini analysis of synthetic transactions. AI cannot change the original risk decision.")
        if st.button("Generate AI Fraud Analysis", type="primary"):
            with st.spinner("Generating fraud analysis..."):
                latest["ai_result"] = analyse_transaction(explanation["transaction"], use_gemini=True)
        if "ai_result" in latest:
            ai = latest["ai_result"]
            if ai["generative_ai_used"]:
                st.success("Gemini AI analysis generated")
                st.warning("AI-generated explanation is not independently verified.")
            else:
                st.info("Deterministic fallback explanation")
                st.caption(str(ai["fallback_reason"]))
            st.write(ai["ai_analysis"])
            st.caption("Analysis source: " + ai["analysis_source"])
            st.caption("Processing time: " + str(ai["total_analysis_time_ms"]) + " ms")
            st.caption("Original model prediction and risk decision remain unchanged.")

        with st.expander("Complete Risk Assessment"):

            st.json(assessment)

        with st.expander("Complete SHAP Explanation"):

            st.json(explanation)


def show_simulator():

    st.header("Transaction Simulator")

    st.caption(
        "Generate synthetic transactions and evaluate them "
        "using the frozen model and hybrid risk engine."
    )

    left, right = st.columns(2)

    with left:

        count = st.slider(
            "Number of Transactions",
            min_value=5,
            max_value=100,
            value=20,
            step=5
        )

    with right:

        risk_rate = st.slider(
            "Risk Scenario Selection Rate",
            min_value=0,
            max_value=100,
            value=30,
            step=5
        )

    st.caption(
        "Risk scenario selection rate is not actual fraud prevalence."
    )

    if st.button(
        "Start Simulation",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0.0)
        status = st.empty()
        results = []

        try:

            config = SimulationConfig(
                transaction_count=count,
                interval_seconds=0.0,
                risk_scenario_rate=risk_rate / 100,
                random_seed=42
            )

            simulator = TransactionSimulator(config)

            for index, event in enumerate(
                simulator.stream_transactions(),
                start=1
            ):

                assessment = event.assessment

                save_to_history(assessment)

                results.append({
                    "Transaction ID": assessment.transaction_id,
                    "Scenario": event.simulated_transaction.scenario,
                    "Type": assessment.transaction.type,
                    "Amount": assessment.transaction.amount,
                    "Risk Score": assessment.risk_score,
                    "Decision": assessment.decision
                })

                progress.progress(index / count)

                status.write(
                    f"Processed {index} of {count} transactions"
                )

            st.session_state.simulation_results = results

            st.success("Simulation completed successfully.")

        except Exception as error:

            st.error(
                f"Simulation failed: {type(error).__name__}"
            )

    if "simulation_results" in st.session_state:

        results = pd.DataFrame(
            st.session_state.simulation_results
        )

        st.subheader("Simulation Results")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            results["Decision"].value_counts()
        )


def show_history():

    st.header("Transaction History")

    if not st.session_state.history:

        st.info("No transactions available.")

        return

    history = pd.DataFrame(
        st.session_state.history
    )

    selected = st.selectbox(
        "Filter by Decision",
        ["ALL", "ALLOW", "REVIEW", "BLOCK"]
    )

    if selected != "ALL":

        history = history[
            history["Decision"] == selected
        ]

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Transaction Report",
        data=history.to_csv(index=False),
        file_name="fraudshield_transactions.csv",
        mime="text/csv"
    )

    if st.button("Clear Session History"):

        st.session_state.history = []
        st.session_state.latest_explanation = None
        st.session_state.pop("simulation_results", None)

        st.rerun()


def show_model_information():

    st.header("Model and Project Information")

    st.subheader("Selected Machine Learning Model")

    st.table(
        pd.DataFrame({
            "Property": [
                "Model",
                "Model Version",
                "Dataset",
                "Total Dataset Records",
                "Independent Test Records",
                "Engineered Features",
                "Classification Threshold",
                "Explainability",
                "Model Status"
            ],
            "Value": [
                "XGBoost",
                "1.0.0",
                "PaySim",
                "6,362,620",
                "918,617",
                "16",
                "0.548647403717041",
                "SHAP",
                "Frozen"
            ]
        })
    )

    st.subheader("Independent Test Confusion Matrix")

    st.table(
        pd.DataFrame(
            [
                [914611, 0],
                [14, 3992]
            ],
            index=[
                "Actual Legitimate",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Legitimate",
                "Predicted Fraud"
            ]
        )
    )

    st.subheader("Technology Stack")

    st.write(
        "Python · XGBoost · Scikit-learn · Pandas · "
        "NumPy · SHAP · FastAPI · SQLite · Streamlit · Gemini"
    )

    st.subheader("System Architecture")

    st.code(
        """
Synthetic Transaction
        |
Transaction Validation
        |
Feature Engineering
        |
Frozen XGBoost Model
        |
Machine Learning Prediction
        |
Business Rule Engine
        |
Hybrid Risk Assessment
        |
SHAP Explainability
        |
Human-Readable Explanation
        |
Streamlit Dashboard
        """,
        language="text"
    )

    st.warning(
        "Educational prototype using synthetic data. "
        "Not a production banking or payment system. "
        "Model outputs do not establish actual fraud."
    )


with st.sidebar:

    st.title("🛡️ FraudShield")

    st.caption("AI Risk Intelligence Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Transaction Assessment",
            "Transaction Simulator",
            "Transaction History",
            "Model Information"
        ]
    )

    st.divider()

    st.success("XGBoost model: Frozen")

    st.info("SHAP Explainability Enabled")

    st.caption("Version 2.0.0")
    st.caption("Educational Research Prototype")


st.markdown(
    """
    <div class="hero">
        <h1>🛡️ FraudShield AI 2.0</h1>
        <p>
            Real-Time Payment Fraud Detection &
            Intelligent Risk Assessment Engine
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


if page == "Dashboard":

    show_overview()

elif page == "Transaction Assessment":

    show_transaction_assessment()

elif page == "Transaction Simulator":

    show_simulator()

elif page == "Transaction History":

    show_history()

elif page == "Model Information":

    show_model_information()


st.divider()

st.caption(
    "FraudShield AI 2.0 | Machine Learning, "
    "Explainable AI and Hybrid Risk Intelligence"
)
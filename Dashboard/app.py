"""Streamlit UI only. The logic is in core/."""

from datetime import datetime

import pandas as pd
import streamlit as st

from core.classifier import load_model_file
from core.pipeline import TicketError, process_ticket
from core.sla import check_sla

MONITOR_EVERY = "30s"  # how often the SLA monitor re-checks every ticket
QUEUE_ORDER = {"overdue": 0, "near_deadline": 1, "on_track": 2}

st.set_page_config(layout="wide")
st.title("🎟️Support Ticket Dashboard")


# Sidebar: settings

confidence_threshold = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.1, format="%.1f")
llm_fallback = st.sidebar.toggle("LLM fallback")
llm_model = st.sidebar.selectbox("LLM model", ("gpt-6-luna", "gpt-5", "gpt-6"))  # only gpt-6-luna is tested


# Sidebar: two classifiers, one per task (Problem Type, Urgent level)

@st.cache_resource
def load_model(data):
    """Cached, so each weights file is loaded once."""
    return load_model_file(data)


def classifier_section(title, options):
    """Sidebar block: pick a model, upload its weights. Returns (classifier, vectorizer)."""
    st.sidebar.divider()
    name = st.sidebar.selectbox(f"Classifier model ({title})", options)
    uploaded = st.sidebar.file_uploader(
        f"Upload weights for {name}",
        type=["pkl", "pt", "joblib"],
        key=f"{title}_{name}",  # switching model clears the uploaded file
        help="One file with the classifier and its fitted vectorizer (sklearn Pipeline, dict or tuple).",
    )
    if uploaded is None:
        return None, None
    try:
        model, vectorizer = load_model(uploaded.getvalue())
    except Exception as e:
        st.sidebar.error(f"Could not load '{uploaded.name}': {e}")
        return None, None
    if model is None:
        st.sidebar.error("No classifier (with predict) found in the file.")
    else:
        st.sidebar.success(f"✅ {title} model loaded")
    return model, vectorizer


problem_model, problem_vectorizer = classifier_section(
    "Problem Type", ["Logistic Regression", "SVM (Support Vector Machine)", "Random Forest"])
urgency_model, urgency_vectorizer = classifier_section(
    "Urgent level", ["Decision Tree", "CatBoost"])


# All tickets are kept here (lost when the browser tab is refreshed)
if "tickets" not in st.session_state:
    st.session_state.tickets = []
tickets = st.session_state.tickets


def show_result(content, tier, time_at):
    """Run the pipeline on one message and show what happened."""
    try:
        with st.spinner("Processing ticket..."):
            ticket, outcome = process_ticket(
                tickets, content, tier, time_at,
                problem=(problem_model, problem_vectorizer),
                urgent=(urgency_model, urgency_vectorizer),
                threshold=confidence_threshold,
                llm_model=llm_model if llm_fallback else None,
            )
    except TicketError as e:
        st.error(str(e))
        return

    if outcome == "merged":
        st.info(f"🔁 Duplicate → merged into {ticket['ticket_id']}.")
        return
    if outcome == "llm_failed":
        st.warning("LLM fallback failed → keeping the models' labels.")
    st.success(f"{ticket['ticket_id']}: {ticket['priority']} · {ticket['category']} → {ticket['assigned_to']}")
    st.json({**ticket, "created_at": str(ticket["created_at"]), "sla_deadline": str(ticket["sla_deadline"])})


# Main dashboard

col_input, col_result = st.columns(2)

with col_input:
    with st.container(border=True):
        st.subheader("Classify ticket")
        content = st.text_area("Ticket content", placeholder="Paste the customer's message here...", height=160)
        col_tier, col_time, col_button = st.columns(3, vertical_alignment="bottom")
        tier = col_tier.selectbox("Customer tier", ["enterprise", "standard", "free"])
        time_at = col_time.text_input(
            "Received at (time_at)",
            placeholder="empty = now",
            help="e.g. 2026-12-09 14:30 or 09/12/2026 14:30. Leave empty to use the current time.",
        )
        clicked = col_button.button("Classify ticket", type="primary", width="stretch")

with col_result:
    with st.container(border=True):
        st.subheader("Prioritized ticket")
        if not clicked:
            st.info("No tickets classified yet")
        elif not content.strip():
            st.warning("Please enter ticket content.")
        elif problem_model is None or urgency_model is None:
            missing = [name for name, m in (("Problem Type", problem_model), ("Urgent level", urgency_model))
                       if m is None]
            st.warning(f"Please upload the {' and '.join(missing)} model first.")
        else:
            show_result(content, tier, time_at)


@st.fragment(run_every=MONITOR_EVERY)
def queue_and_sla_monitor():
    """IV. Re-runs on its own every MONITOR_EVERY: check SLAs, then redraw the numbers and the queue."""
    for alert in check_sla(tickets):
        st.toast(alert)
    df = pd.DataFrame(tickets)

    total = len(df)
    overdue = 0 if df.empty else int((df["sla_status"] == "overdue").sum())
    near = 0 if df.empty else int((df["sla_status"] == "near_deadline").sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Open tickets", total, border=True)
    col2.metric("Near deadline", near, border=True)
    col3.metric("Overdue (escalated)", overdue, border=True)
    col4.metric("SLA compliance", "—" if df.empty else f"{(total - overdue) / total:.0%}", border=True)

    col_priority, col_sla = st.columns(2)
    with col_priority:
        with st.container(border=True):
            st.subheader("Tickets by priority")
            if df.empty:
                st.info("No tickets classified yet")
            else:
                st.bar_chart(df["priority"].value_counts().sort_index())
    with col_sla:
        with st.container(border=True):
            st.subheader("SLA status")
            if df.empty:
                st.info("No tickets classified yet")
            else:
                st.bar_chart(df["sla_status"].value_counts())

    # Team queue: overdue and near-deadline tickets on top, then priority, then earliest deadline
    with st.container(border=True):
        st.subheader("Team queue")
        st.caption(f"SLA monitor re-checks every {MONITOR_EVERY} · last check {datetime.now():%H:%M:%S}")
        if df.empty:
            st.info("Classified tickets will be listed here.")
        else:
            df["order"] = df["sla_status"].map(QUEUE_ORDER)
            queue = df.sort_values(["order", "priority", "sla_deadline"])[
                ["ticket_id", "priority", "sla_status", "status", "assigned_to", "category",
                 "customer_tier", "content", "created_at", "sla_deadline", "confidence",
                 "classified_by", "merged"]
            ]
            st.dataframe(queue, hide_index=True, width="stretch")


queue_and_sla_monitor()

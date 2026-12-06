import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import io
from datetime import datetime, timedelta

st.set_page_config(layout="wide")

# Title of the system
st.title("🎟️Support Ticket Dashboard")

# Sidebar
st.sidebar.write("🎟️Ticket Prioritization")
st.sidebar.write("SETTINGS")

model_confidence_threshold = st.sidebar.slider(
    "Confidence Threshold", 
    min_value=0.1,
    max_value=0.9,
    value=0.5, # default value
    step=0.1,
    format="%.1f",  
)


llm_fallback = st.sidebar.toggle("LLM fallback")

choose_switch_llm_models = st.sidebar.selectbox(
    "LLM models",
    ("gpt-6-luna", "gpt-5", "gpt-6") # only gpt-6-lina is real, others are still not tested
)

# Classifier selection 

CLASSIFIERS = {
    "Decision Tree": ("DecisionTreeClassifier",),
    "Logistic Regression": ("LogisticRegression",),
    "CatBoost": ("CatBoostClassifier",),
    "SVM (Support Vector Machine)": ("SVC", "LinearSVC", "NuSVC", "CalibratedClassifierCV"),
    "Random Forest": ("RandomForestClassifier",),
}

selected_classifier = st.sidebar.selectbox(
    "Classifier model",
    list(CLASSIFIERS.keys()),
    help="Pick one model, then upload its weights. "
         "Switching model clears the previous weights.",
)

# Model weights file: must contain both the classifier and its fitted vectorizer

upload_model_file = st.sidebar.file_uploader(
    f"Upload weights for {selected_classifier}",
    type=["pkl", "pt", ".joblib"],
    key=f"model_file_{selected_classifier}",
    help="One file containing the classifier and its fitted vectorizer "
         "(sklearn Pipeline, dict, or tuple).",
)


def load_uploaded(uploaded, state_key, label):
    if uploaded is None:
        st.session_state.pop(state_key, None)
        return None

    file_id = (uploaded.name, uploaded.size)
    cached = st.session_state.get(state_key)
    if cached is not None and cached[0] == file_id:
        return cached[1]  # same file as before -> no upload bar on reruns

    my_bar = st.progress(0, text=f"{label} is uploading. Please wait.")
    try:
        obj = joblib.load(io.BytesIO(uploaded.getvalue()))
    except Exception as e:
        my_bar.empty()
        st.sidebar.error(f"Could not load {label.lower()} '{uploaded.name}': {e}")
        return None
    my_bar.progress(1.0, text=f"{label} uploaded")
    time.sleep(1)
    my_bar.empty()

    st.session_state[state_key] = (file_id, obj)
    return obj


def accepts_raw_text(classifier):
    """A Pipeline whose first step is a text vectorizer can take raw strings."""
    steps = getattr(classifier, "steps", None)
    return bool(steps) and hasattr(steps[0][1], "transform")


def unpack_model_file(obj):
    if isinstance(obj, dict):
        parts = list(obj.values())
    elif isinstance(obj, (tuple, list)):
        parts = list(obj)
    else:
        parts = [obj]

    classifier = None
    vectorizer = None
    for part in parts:
        if hasattr(part, "predict"):
            classifier = part
        elif hasattr(part, "transform"):
            vectorizer = part
    return classifier, vectorizer


def final_estimator(classifier):
    steps = getattr(classifier, "steps", None)
    return steps[-1][1] if steps else classifier


def predict_with_confidence(classifier, X):
    if hasattr(classifier, "predict_proba"):
        return np.asarray(classifier.predict_proba(X))[0], classifier.classes_

    scores = np.asarray(classifier.decision_function(X), dtype=float)[0]
    if scores.ndim == 0:  # binary case: one score -> [negative class, positive class]
        scores = np.array([-scores, scores])
    exp = np.exp(scores - scores.max())
    return exp / exp.sum(), classifier.classes_


# Store loaded weights under a key per model, so a file from one model is never used by another
loaded_obj = load_uploaded(upload_model_file, f"loaded_model_{selected_classifier}", "Model")
for key in [k for k in st.session_state if str(k).startswith("loaded_model_")]:
    if key != f"loaded_model_{selected_classifier}":
        del st.session_state[key]  # drop weights of the previously selected model
model, vectorizer = unpack_model_file(loaded_obj) if loaded_obj is not None else (None, None)

# Sanity checks so problems show up right after upload, not at classify time
if loaded_obj is not None:
    found_name = type(final_estimator(model)).__name__ if model is not None else None
    if model is not None and found_name not in CLASSIFIERS[selected_classifier]:
        st.sidebar.warning(
            f"⚠️ You selected **{selected_classifier}** but the file contains "
            f"**{found_name}**. Check that you uploaded the right weights."
        )

    if model is None:
        st.sidebar.error(f"No classifier (with predict) found in the file "
                         f"(got {type(loaded_obj).__name__}).")
    elif vectorizer is None and not accepts_raw_text(model):
        st.sidebar.warning(f"{selected_classifier} model upload completed, but no vectorizer "
                           "was found in the file. Classification will fail on raw text.")
    else:
        st.sidebar.success("✅ Model upload completed")


# Ticket storage & SLA rules 

# All classified tickets are kept here (lost when the browser tab is refreshed)
if "tickets" not in st.session_state:
    st.session_state.tickets = []

# How many hours the team has to handle a ticket, by priority.
# Priorities not in this list get 24h.
SLA_HOURS = {"critical": 1, "high": 4, "medium": 24, "low": 72}


def sla_status(ticket):
    """Overdue if past the deadline, Near deadline if less than 20% of the SLA time is left."""
    time_left = (ticket["Deadline"] - datetime.now()).total_seconds() / 3600  # hours
    if time_left < 0:
        return "Overdue"
    if time_left < 0.2 * SLA_HOURS.get(ticket["Priority"], 24):
        return "Near deadline"
    return "On track"


# Main dashboard 

# Empty box for the 4 numbers at the top. It is filled at the end of the script,
# so a ticket classified in this run is already counted.
top_metrics = st.container()


# Classify ticket (left) and Result (right)
col_left_ticket_content, col_right_result = st.columns(2)

with col_left_ticket_content:
    with st.container(border=True):
        st.subheader("Classify ticket")

        content = st.text_area(
            "Ticket content",
            placeholder="Paste the customer's message here...",
            height=160,
        )

        customer_tier, classify_ticket_button = st.columns([2, 1], vertical_alignment="bottom")
        with customer_tier:
            text_box_customer_tier = st.selectbox("Customer tier", ["enterprise", "standard", "free"])
        with classify_ticket_button:
            ticket_button = st.button("Classify ticket", type="primary", width="stretch")

with col_right_result:
    with st.container(border=True):
        st.subheader("Result")

        if not ticket_button:
            st.info("No tickets classified yet")
        elif not content.strip():
            st.warning("Please enter ticket content.")
        elif model is None:
            st.warning("Please upload a model first.")
        elif vectorizer is None and not accepts_raw_text(model):
            st.error(
                f"The model ({type(model).__name__}) needs numeric features, not raw text. "
                "The uploaded file has no vectorizer: save the classifier together with "
                "its fitted vectorizer (Pipeline, dict or tuple) in the model file."
            )
        else:
            try:
                with st.spinner("Processing ticket..."):
                    start = time.perf_counter()
                    X = vectorizer.transform([content]) if vectorizer is not None else [content]
                    proba, classes = predict_with_confidence(model, X)
                    latency_ms = (time.perf_counter() - start) * 1000
                    confidence = proba.max()
                    priority = str(np.ravel(classes)[proba.argmax()])
            except Exception as e:
                st.error(f"Prediction failed: {e}")
            else:
                # Low confidence + LLM fallback on -> the ticket is sent to the LLM
                sent_to_llm = bool(llm_fallback and confidence < model_confidence_threshold)
                if sent_to_llm:
                    st.info(f"Low confidence ({confidence:.2f}) → send to {choose_switch_llm_models}")
                else:
                    st.success(f"Priority: {priority} (confidence {confidence:.2f})")

                # Save the ticket so the other sections can use it
                now = datetime.now()
                st.session_state.tickets.append({
                    "Ticket": content[:50],
                    "Priority": priority,
                    "Model": selected_classifier,
                    "Tier": text_box_customer_tier,
                    "Confidence": round(float(confidence), 2),
                    "Sent to LLM": sent_to_llm,
                    "Latency (ms)": round(latency_ms, 1),
                    "Created": now,
                    "Deadline": now + timedelta(hours=SLA_HOURS.get(priority, 24)),
                })


# One table with every ticket + its SLA status; all sections below read from it
df = pd.DataFrame(st.session_state.tickets)
if not df.empty:
    df["SLA status"] = [sla_status(t) for t in st.session_state.tickets]


# 4 numbers at the top (drawn into the empty box created earlier)
with top_metrics:
    total = len(df)
    overdue = 0 if df.empty else int((df["SLA status"] == "Overdue").sum())
    near = 0 if df.empty else int((df["SLA status"] == "Near deadline").sum())
    compliance = "—" if df.empty else f"{(total - overdue) / total:.0%}"  # % not overdue

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Open tickets", total, border=True)
    col2.metric("Near deadline", near, border=True)
    col3.metric("Overdue", overdue, border=True)
    col4.metric("SLA compliance ( simulated )", compliance, border=True)


# Ticket by priority (left) and SLA status (right): simple bar charts
tickets_priority_cols, SLA_status_cols = st.columns(2)

with tickets_priority_cols:
    with st.container(border=True):
        st.subheader("Ticket by priority")
        if df.empty:
            st.info("No tickets classified yet")
        else:
            st.bar_chart(df["Priority"].value_counts())

with SLA_status_cols:
    with st.container(border=True):
        st.subheader("SLA status")
        if df.empty:
            st.info("No tickets classified yet")
        else:
            st.bar_chart(df["SLA status"].value_counts())


# Team queue: most urgent first (earliest deadline on top)
with st.container(border=True):
    st.subheader("Team queue")
    if df.empty:
        st.info("Classified tickets will be listed here.")
    else:
        queue = df.sort_values("Deadline")[
            ["Ticket", "Priority", "Model", "Tier", "SLA status", "Deadline", "Confidence", "Sent to LLM"]
        ]
        st.dataframe(queue, hide_index=True, width="stretch")


# Model performance: measured on the tickets classified in this session
# (Macro-F1 / recall need true labels, which live tickets don't have, so they are not shown)
with st.container(border=True):
    st.subheader("Model performance")
    if df.empty:
        st.info("Classify a ticket to see model performance.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tickets classified", len(df))
        col2.metric("Avg confidence", f"{df['Confidence'].mean():.2f}")
        col3.metric("Sent to LLM", f"{df['Sent to LLM'].mean():.0%}")
        col4.metric("Latency p50 / p95",
                    f"{df['Latency (ms)'].quantile(0.5):.0f} / {df['Latency (ms)'].quantile(0.95):.0f} ms")
  
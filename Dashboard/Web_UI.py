"""Giao diện Streamlit. Chỉ hiển thị; logic nằm trong thư mục ticket_system."""
import json
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ticket_system import config  # noqa: E402
from ticket_system.classifiers import ProblemTypeClassifier, UrgencyClassifier  # noqa: E402
from ticket_system.pipeline import TicketPipeline  # noqa: E402
from ticket_system.report import build_ticket_table, to_csv  # noqa: E402
from ticket_system.storage import TicketStore  # noqa: E402


@st.cache_resource  # nạp model một lần
def load_pipeline():
    return TicketPipeline(ProblemTypeClassifier(), UrgencyClassifier(), TicketStore())


def render_sidebar(pipeline):
    st.sidebar.header("🎟️ Settings")
    settings = {
        "problem_threshold": st.sidebar.slider("Problem type threshold", 0.1, 0.9,
                                               config.PROBLEM_TYPE_THRESHOLD, 0.05),
        "urgency_threshold": st.sidebar.slider("Urgency threshold", 0.1, 0.9,
                                               config.URGENCY_THRESHOLD, 0.05),
        "use_llm": st.sidebar.toggle("LLM fallback", value=True),
    }
    if os.environ.get("OPENAI_API_KEY"):
        st.sidebar.success("API LLM: đã tích hợp ✅")
    else:
        st.sidebar.warning("API LLM: thiếu OPENAI_API_KEY")
    if not pipeline.urgency_model.is_integrated:
        st.sidebar.warning("Model urgency chưa tích hợp: chưa tính được priority và SLA.")
    return settings


def read_ticket():
    """Trả về dict ticket khi người dùng bấm nút, ngược lại None.

    Không return sớm bên trong tab, vì như vậy tab còn lại sẽ không được vẽ.
    """
    ticket = None
    manual_tab, json_tab = st.tabs(["Manual", "JSON file"])
    with manual_tab:
        with st.form("manual_ticket"):
            content = st.text_area("Ticket content", height=150)
            tier = st.selectbox("Customer tier", config.CUSTOMER_TIERS)
            if st.form_submit_button("Classify ticket", type="primary"):
                ticket = {"content": content, "customer_tier": tier}
    with json_tab:
        uploaded = st.file_uploader("One ticket (.json)", type="json")
        if st.button("Classify file", disabled=uploaded is None):
            ticket = parse_ticket_file(uploaded)
    return ticket


def parse_ticket_file(uploaded):
    try:
        ticket = json.loads(uploaded.getvalue().decode("utf-8-sig"))
    except ValueError:
        st.error("File JSON không hợp lệ.")
        return None
    if not isinstance(ticket, dict):
        st.error("File phải chứa một object JSON.")
        return None
    return ticket


def render_result(result):
    if result is None:
        st.info("No tickets classified yet")
    elif result["status"] == "spam":
        st.warning("Ticket bị đánh dấu là spam, không đưa vào hàng đợi.")
    elif result["status"] == "duplicate":
        st.warning(f"Ticket trùng, đã gộp vào ticket #{result['id']}.")
    else:
        priority = result["priority"] or "Chưa có priority"
        st.success(f"#{result['id']}  {priority} → team {result['team']}")
        for name, key in [("Problem type", "problem"), ("Urgency", "urgency")]:
            label = result["problem_type" if key == "problem" else "urgency"]
            st.write(f"**{name}:** {label} (confidence {result[f'{key}_confidence']:.2f}, "
                     f"nguồn: {result[f'{key}_source']})")
        if result["needs_review"]:
            st.warning("Nhân viên cần kiểm tra: confidence thấp hoặc thiếu urgency.")


def render_overview(table):
    open_tickets = table[table["status"] == "open"] if not table.empty else table
    total = len(open_tickets)
    with_sla = int(open_tickets["deadline"].notna().sum()) if total else 0
    overdue = int((open_tickets["sla_status"] == "Overdue").sum()) if total else 0
    near = int((open_tickets["sla_status"] == "Near deadline").sum()) if total else 0

    columns = st.columns(4)
    columns[0].metric("Open tickets", total, border=True)
    columns[1].metric("Near deadline", near, border=True)
    columns[2].metric("Overdue", overdue, border=True)
    columns[3].metric("Open within SLA",
                      f"{(with_sla - overdue) / with_sla:.0%}" if with_sla else "—",
                      border=True)
    if with_sla:
        left, right = st.columns(2)
        left.subheader("Ticket by priority")
        left.bar_chart(open_tickets["priority"].value_counts())
        right.subheader("SLA status")
        right.bar_chart(open_tickets["sla_status"].value_counts())


def render_queue(pipeline, table):
    st.subheader("Team queue")
    st.caption("Giờ hiển thị theo UTC.")
    open_tickets = table[table["status"] == "open"] if not table.empty else table
    if open_tickets.empty:
        st.info("Classified tickets will be listed here.")
        return

    team = st.selectbox("Team", ["All"] + sorted(open_tickets["team"].unique()))
    if team != "All":
        open_tickets = open_tickets[open_tickets["team"] == team]
    st.dataframe(
        open_tickets.sort_values(["deadline", "priority"])[
            ["id", "content", "problem_type", "priority", "team", "customer_tier",
             "waiting_hours", "deadline", "sla_status", "needs_review", "duplicate_count"]],
        hide_index=True, width="stretch")

    with st.form("feedback"):
        st.write("**Xác nhận nhãn đúng**")
        ticket_id = st.selectbox("Ticket id", open_tickets["id"].tolist())
        problem_type = st.selectbox("Correct problem type", config.PROBLEM_TYPES, index=None)
        urgency = st.selectbox("Correct urgency", config.URGENCY_LEVELS, index=None)
        close_ticket = st.checkbox("Close ticket")
        if st.form_submit_button("Save"):
            if problem_type or urgency:
                pipeline.store.save_feedback(int(ticket_id), problem_type, urgency)
            if close_ticket:
                pipeline.store.close(int(ticket_id))
            st.rerun()


def render_performance(table):
    if table.empty or table["latency_ms"].dropna().empty:
        return
    scored = table.dropna(subset=["latency_ms"])
    st.subheader("Model performance")
    columns = st.columns(4)
    columns[0].metric("Tickets classified", len(scored))
    columns[1].metric("Avg problem confidence", f"{scored['problem_confidence'].mean():.2f}")
    used_llm = (scored["problem_source"] == "llm") | (scored["urgency_source"] == "llm")
    columns[2].metric("Used LLM", f"{used_llm.mean():.0%}")
    columns[3].metric("Latency p50 / p95",
                      f"{scored['latency_ms'].quantile(0.5):.0f} / "
                      f"{scored['latency_ms'].quantile(0.95):.0f} ms")
    st.download_button("Export report (CSV)", to_csv(table), "ticket_report.csv", "text/csv")


def main():
    st.set_page_config(page_title="Support Ticket Dashboard", layout="wide")
    st.title("🎟️ Support Ticket Dashboard")
    pipeline = load_pipeline()
    settings = render_sidebar(pipeline)

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Classify ticket")
        ticket = read_ticket()
    if ticket is not None:
        try:
            st.session_state.result = pipeline.process(ticket, **settings)
        except ValueError as error:
            st.session_state.pop("result", None)
            right.error(str(error))
    with right, st.container(border=True):
        st.subheader("Result")
        render_result(st.session_state.get("result"))

    table = build_ticket_table(pipeline.store.list_all())
    render_overview(table)
    render_queue(pipeline, table)
    render_performance(table)


main()

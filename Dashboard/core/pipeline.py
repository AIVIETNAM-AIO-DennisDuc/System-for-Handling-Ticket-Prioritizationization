"""Full pipeline for one message: I. preprocessing -> II. classification -> III. SLA."""

from datetime import datetime

from core.classifier import predict
from core.llm_fallback import llm_classify
from core.preprocessing import create_ticket, find_duplicate, parse_time, preprocess_ticket
from core.sla import apply_sla_rules, sla_status, team_for


class TicketError(Exception):
    """The ticket could not be processed; the message can be shown to the user."""


def process_ticket(tickets, content, tier, time_at, problem, urgent, threshold, llm_model=None):
    """Process one message and save the result in the `tickets` list.

    problem, urgent: (classifier, vectorizer) of each task.
    llm_model: LLM to ask when confidence < threshold, or None to turn the fallback off.
    Returns (ticket, outcome); outcome is "created", "merged", or "llm_failed"
    (created, but the LLM fallback failed so the models' labels were kept).
    """
    # I. Ingestion & preprocessing
    try:
        clean = preprocess_ticket(create_ticket(content, tier, time_at.strip()))
    except ValueError as e:
        raise TicketError(f"Invalid ticket: {e}") from e
    text = clean["content"]

    # Same issue as an old ticket -> merge into it instead of creating a new one
    duplicate = find_duplicate(text, tickets)
    if duplicate is not None:
        old = tickets[duplicate]
        old["merged"] += 1
        return old, "merged"

    # II. AI classification: two models, each returns label + confidence
    try:
        category, category_conf = predict(*problem, text)
        urgency, urgency_conf = predict(*urgent, text)
    except Exception as e:
        raise TicketError(f"Prediction failed: {e}. The weights file must contain the classifier "
                          "and its fitted vectorizer.") from e

    confidence = min(category_conf, urgency_conf)
    classified_by, outcome = "model", "created"
    if llm_model and confidence < threshold:
        result = llm_classify(text, llm_model)
        if result:
            category, urgency, classified_by = result["category"], result["urgency"], "llm"
        else:
            outcome = "llm_failed"

    # III. SLA & prioritization
    created_at = parse_time(clean["time_at"])
    priority, deadline = apply_sla_rules(urgency, clean["customer_tier"], created_at)
    team = team_for(category)
    ticket = {
        "ticket_id": f"TK-{1001 + len(tickets)}",
        "content": text,
        "customer_tier": clean["customer_tier"],
        "created_at": created_at,
        "category": category,
        "urgency": urgency,
        "priority": priority,
        "confidence": round(confidence, 2),
        "classified_by": classified_by,
        "sla_deadline": deadline,
        "team": team,
        "assigned_to": f"{team} team",
        "first_response_at": None,
        "sla_status": None,
        "status": "open",
        "notified": False,
        "merged": 0,
    }
    ticket["sla_status"] = sla_status(ticket, datetime.now())
    tickets.append(ticket)
    return ticket, outcome

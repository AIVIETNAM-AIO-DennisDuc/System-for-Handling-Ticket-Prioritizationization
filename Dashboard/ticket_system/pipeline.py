"""Full pipeline for one message: I. preprocessing -> II. classification -> III. SLA."""

from ticket_system.classifier import predict
from ticket_system.llm_fallback import llm_classify
from ticket_system.preprocessing import create_ticket, find_duplicate, parse_time, preprocess_ticket
from ticket_system.sla import apply_sla_rules, team_for


class TicketError(Exception):
    """The ticket could not be processed; the message can be shown to the user."""


def process_ticket(tickets, content, tier, time_at, problem, urgent, threshold, use_llm=False):
    """Process one message and save the result in the `tickets` list.

    problem, urgent: (classifier, vectorizer) of each task.
    use_llm: ask the LLM when confidence < threshold; its answer is then the final one.
    Returns (ticket, steps). steps is None if the message was merged into an old ticket, else
    {"model": the models' answer, "llm": the LLM's answer or None, "llm_error": text or None}.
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
        return tickets[duplicate], None

    # II. AI classification: two models, each returns label + confidence
    try:
        category, category_conf = predict(*problem, text)
        urgency, urgency_conf = predict(*urgent, text)
    except Exception as e:
        raise TicketError(f"Prediction failed: {e}. The weights file must contain the classifier "
                          "and its fitted vectorizer.") from e

    confidence = min(category_conf, urgency_conf)
    steps = {
        "model": {"category": category, "urgency": urgency, "confidence": round(confidence, 2)},
        "llm": None,
        "llm_error": None,
    }
    if use_llm and confidence < threshold:
        try:
            steps["llm"] = llm_classify(text)
            category, urgency = steps["llm"]["category"], steps["llm"]["urgency"]
        except Exception as e:  # keep the models' labels
            steps["llm_error"] = type(e).__name__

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
        "sla_deadline": deadline,
        "team": team,
        "assigned_to": f"{team} team",
        "first_response_at": None,
        "sla_status": "on_track",  # updated by the SLA monitor
        "status": "open",
    }
    tickets.append(ticket)
    return ticket, steps

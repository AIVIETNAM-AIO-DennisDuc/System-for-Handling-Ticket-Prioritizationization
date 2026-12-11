"""Stage III + IV - SLA rules (priority, deadline, team) and the SLA monitor."""

from datetime import datetime, timedelta

# III. SLA & prioritization

PRIORITY_BY_URGENCY = {"critical": 1, "high": 2, "medium": 3, "low": 4}
SLA_HOURS = {"P1": 1, "P2": 4, "P3": 24, "P4": 72}  # time to handle a ticket, by priority
LONG_WAIT = timedelta(hours=4)  # a ticket that has waited longer than this moves up one priority
TEAM_BY_CATEGORY = {
    "billing": "payment",
    "users_workspace": "account",
    "connectors": "infrastructure",
    "alerts": "infrastructure",
    "dashboards": "product",
    "reports": "product",
    "attribution": "product",
    "northstar": "product",
}  # anything else -> "support"


def apply_sla_rules(urgency, tier, created_at):
    """Return (priority, deadline).

    Urgency gives the base priority; enterprise customers and long waits move it up one level each.
    """
    level = PRIORITY_BY_URGENCY.get(urgency, 3)
    if tier == "enterprise":
        level -= 1
    if datetime.now() - created_at > LONG_WAIT:
        level -= 1
    priority = f"P{max(level, 1)}"
    return priority, created_at + timedelta(hours=SLA_HOURS[priority])


def team_for(category):
    return TEAM_BY_CATEGORY.get(category, "support")


# IV. SLA monitoring

NEAR_DEADLINE = 0.8  # near deadline once 80% of the SLA time has passed


def sla_status(ticket, now):
    used = (now - ticket["created_at"]) / (ticket["sla_deadline"] - ticket["created_at"])
    if used >= 1:
        return "overdue"
    if used >= NEAR_DEADLINE:
        return "near_deadline"
    return "on_track"


def check_sla(tickets):
    """One pass of the SLA monitor. Updates the tickets in place, returns the new alerts (text).

    near deadline -> notify the employee (once)
    overdue       -> escalate to team lead: reassign, raise priority, mark overdue (once)
    """
    now = datetime.now()
    alerts = []
    for t in tickets:
        before, t["sla_status"] = t["sla_status"], sla_status(t, now)
        if t["sla_status"] == before:
            continue  # nothing new, so each alert is sent only once
        if t["sla_status"] == "near_deadline":
            alerts.append(f"🔔 {t['ticket_id']} is near its deadline → notified {t['assigned_to']}")
        elif t["sla_status"] == "overdue":
            t["status"] = "overdue"
            t["priority"] = f"P{max(int(t['priority'][1]) - 1, 1)}"
            t["assigned_to"] = f"{t['team']} team lead"
            alerts.append(f"🚨 {t['ticket_id']} is overdue → escalated to {t['assigned_to']}")
    return alerts

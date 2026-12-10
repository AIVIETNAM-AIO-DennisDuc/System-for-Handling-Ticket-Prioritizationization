"""Luật SLA: priority, hạn xử lý, team."""
from datetime import datetime, timedelta, timezone

from . import config


def now_utc():
    return datetime.now(timezone.utc)


def parse_time(value):
    """Đọc chuỗi ISO 8601. Thiếu thì lấy giờ hiện tại, thiếu múi giờ thì coi là UTC."""
    if not value:
        return now_utc()
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)  # lưu thống nhất UTC để sắp xếp đúng


def sla_hours(priority, customer_tier):
    return config.SLA_HOURS[priority] * config.TIER_SLA_FACTOR.get(customer_tier, 1.0)


def apply_sla(urgency, problem_type, customer_tier, created_at):
    """Chưa có urgency thì chưa có priority và hạn xử lý (không tự đoán)."""
    priority = config.PRIORITY_BY_URGENCY.get(urgency)
    deadline = None
    if priority:
        deadline = created_at + timedelta(hours=sla_hours(priority, customer_tier))
    return {
        "priority": priority,
        "team": config.TEAM_BY_PROBLEM_TYPE.get(problem_type, config.DEFAULT_TEAM),
        "deadline": deadline,
    }


def sla_status(priority, customer_tier, deadline, now=None):
    hours_left = (deadline - (now or now_utc())).total_seconds() / 3600
    if hours_left < 0:
        return "Overdue"
    if hours_left < config.NEAR_DEADLINE_RATIO * sla_hours(priority, customer_tier):
        return "Near deadline"
    return "On track"

"""Toàn bộ cấu hình của hệ thống. Muốn đổi luật thì sửa ở đây."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROBLEM_TYPE_MODEL_DIR = ROOT_DIR / "models" / "problem_type"
DATABASE_PATH = ROOT_DIR / "tickets.db"

PROBLEM_TYPES = ["alerts", "attribution", "billing", "connectors",
                 "dashboards", "northstar", "reports", "users_workspace"]
URGENCY_LEVELS = ["critical", "high", "medium", "low"]
CUSTOMER_TIERS = ["starter", "growth", "enterprise"]

# confidence < ngưỡng thì chuyển cho LLM
PROBLEM_TYPE_THRESHOLD = 0.5
URGENCY_THRESHOLD = 0.5

PRIORITY_BY_URGENCY = {"critical": "P1", "high": "P2", "medium": "P3", "low": "P4"}

# ---- LUẬT TẠM: nhóm cần thống nhất lại các con số và tên team bên dưới ----
SLA_HOURS = {"P1": 1, "P2": 4, "P3": 24, "P4": 72}
TIER_SLA_FACTOR = {"enterprise": 0.5, "growth": 0.75, "starter": 1.0}  # càng nhỏ, hạn càng gấp
TEAM_BY_PROBLEM_TYPE = {
    "alerts": "Monitoring",
    "attribution": "Analytics",
    "billing": "Billing",
    "connectors": "Integrations",
    "dashboards": "Frontend",
    "northstar": "Analytics",
    "reports": "Analytics",
    "users_workspace": "Account Support",
}
DEFAULT_TEAM = "Triage"
NEAR_DEADLINE_RATIO = 0.2  # còn dưới 20% thời gian SLA thì cảnh báo

# Lọc spam và trùng
MAX_LINKS = 3
DUPLICATE_SIMILARITY = 0.92

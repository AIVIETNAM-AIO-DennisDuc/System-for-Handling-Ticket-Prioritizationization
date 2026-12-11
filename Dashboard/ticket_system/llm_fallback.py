"""LLM fallback: classify a ticket again when the models are not confident enough."""

import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads OPENAI_API_KEY from .env

LLM_MODEL = "gpt-6-luna"

# Same labels as the Problem Type model
CATEGORIES = {
    "alerts": "alerts that do not fire, fire too often, or how to set them up",
    "attribution": "attribution models and attribution reports",
    "billing": "plans, invoices, charges, upgrades",
    "connectors": "connecting or syncing data sources (GA4, Google Ads, HubSpot, ...), stale data",
    "dashboards": "dashboards and widgets: not loading, empty, confusing, how to build; app outages",
    "northstar": "the north star metric",
    "reports": "scheduled reports and exports (CSV, PDF)",
    "users_workspace": "inviting users, roles, permissions, login and workspace access",
}
URGENCIES = ["critical", "high", "medium", "low"]

CATEGORY_LIST = "\n".join(f"  + {name}: {meaning}" for name, meaning in CATEGORIES.items())

SYSTEM_PROMPT = f"""
You classify customer support tickets of an analytics SaaS.

- category: one of {list(CATEGORIES)}
{CATEGORY_LIST}
- urgency: one of {URGENCIES}
  + critical: system is down or there is financial loss, affecting many users
  + high: core feature is broken, no workaround available
  + medium: issue has a temporary workaround
  + low: question or feedback/suggestion

Return only JSON, no explanation:
{{"category": "...", "urgency": "..."}}
"""


def llm_classify(text):
    """Return {"category": ..., "urgency": ...}. Raises if the call fails or the answer is invalid."""
    response = OpenAI(timeout=20, max_retries=1).responses.create(
        model=LLM_MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        text={"format": {"type": "json_object"}},
    )
    result = json.loads(response.output_text)
    if result.get("category") not in CATEGORIES or result.get("urgency") not in URGENCIES:
        raise ValueError(f"unknown label in the LLM answer: {result}")
    return {"category": result["category"], "urgency": result["urgency"]}


if __name__ == "__main__":
    print(llm_classify("hey, the server is down, we need the IT team to fix this"))

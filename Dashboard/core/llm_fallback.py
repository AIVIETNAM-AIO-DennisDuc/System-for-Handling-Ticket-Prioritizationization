"""LLM fallback: classify a ticket again when the models are not confident enough."""

import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads OPENAI_API_KEY from .env

CATEGORIES = ["bug_payment", "login_issue", "server_down", "account", "feature_request", "other"]
URGENCIES = ["critical", "high", "medium", "low"]

SYSTEM_PROMPT = f"""
You classify customer support tickets.

- category: one of {CATEGORIES}
- urgency: one of {URGENCIES}
  + critical: system is down or there is financial loss, affecting many users
  + high: core feature is broken, no workaround available
  + medium: issue has a temporary workaround
  + low: question or feedback/suggestion

Return only JSON, no explanation:
{{"category": "...", "urgency": "..."}}
"""


def llm_classify(text, model="gpt-luna-6"):
    """Return {"category": ..., "urgency": ...}, or None if the call fails or the answer is invalid."""
    try:
        response = OpenAI(timeout=10).responses.create(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            text={"format": {"type": "json_object"}},
        )
        result = json.loads(response.output_text)
    except Exception:
        return None

    if result.get("category") in CATEGORIES and result.get("urgency") in URGENCIES:
        return {"category": result["category"], "urgency": result["urgency"]}
    return None


if __name__ == "__main__":
    print(llm_classify("hey, the server is down, we need the IT team to fix this"))

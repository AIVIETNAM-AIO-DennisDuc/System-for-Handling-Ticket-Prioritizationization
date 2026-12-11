"""Gọi OpenAI API khi model không đủ tự tin."""
import json
import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from . import config

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    f"Classify the support ticket into exactly one problem_type and one urgency.\n"
    f"problem_type must be one of: {config.PROBLEM_TYPES}\n"
    f"urgency must be one of: {config.URGENCY_LEVELS}\n"
    f'Reply with JSON only: {{"problem_type": "...", "urgency": "..."}}'
)

_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def llm_classify(content: str) -> dict | None:
    try:
        response = _client.chat.completions.create(
            model=_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": content[:2000]},
            ],
            response_format={"type": "json_object"},
            timeout=10,
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        logger.error("LLM error: %s", e)
        return None

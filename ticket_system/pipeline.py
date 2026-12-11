"""Luồng chính: ticket -> lọc -> 2 model song song -> LLM nếu cần -> SLA -> lưu."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, filters, sla
from .classifiers import Prediction
from .llm_fallback import llm_classify

logger = logging.getLogger(__name__)


def needs_llm(confidence, threshold):
    """Điều kiện gọi LLM. Muốn đổi công thức thì chỉ sửa ở đây."""
    return confidence < threshold


class TicketPipeline:
    def __init__(self, problem_type_model, urgency_model, store, llm=llm_classify):
        self.problem_type_model = problem_type_model
        self.urgency_model = urgency_model
        self.store = store
        self.llm = llm

    def process(self, ticket, use_llm=True,
                problem_threshold=config.PROBLEM_TYPE_THRESHOLD,
                urgency_threshold=config.URGENCY_THRESHOLD):
        """ticket là dict có "content"; có thể có customer_tier, time_at, customer_id.

        Trả về dict có "status": "open", "spam" hoặc "duplicate".
        """
        content = ticket.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ticket phải có 'content' là chuỗi không rỗng.")

        tier = str(ticket.get("customer_tier") or "starter").lower()
        if tier not in config.CUSTOMER_TIERS:
            raise ValueError(f"customer_tier phải thuộc {config.CUSTOMER_TIERS}")
        created_at = sla.parse_time(ticket.get("time_at"))
        customer_id = ticket.get("customer_id")
        record = {"content": content,
                  "customer_id": None if customer_id is None else str(customer_id),
                  "customer_tier": tier, "created_at": created_at.isoformat(),
                  "duplicate_count": 0}

        # 1. Lọc spam và trùng
        if filters.is_spam(content):
            record["status"] = "spam"
            record["id"] = self.store.add(record)
            return record

        duplicate_id = filters.find_duplicate(record, self.store.list_open())
        if duplicate_id is not None:
            self.store.add_duplicate(duplicate_id)
            return {"status": "duplicate", "id": duplicate_id}

        # 2. Chạy song song 2 model
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            problem_job = pool.submit(self.problem_type_model.predict, content)
            urgency_job = pool.submit(self.urgency_model.predict, content)
            problem, urgency = problem_job.result(), urgency_job.result()

        # 3. Gọi LLM, chỉ thay kết quả của model không đủ tự tin
        #    Model chưa tích hợp thì không gọi LLM thay cho nó.
        problem_is_weak = needs_llm(problem.confidence, problem_threshold)
        urgency_is_weak = (urgency.source != "not_integrated"
                           and needs_llm(urgency.confidence, urgency_threshold))
        if use_llm and (problem_is_weak or urgency_is_weak):
            answer = self._call_llm(content)
            if answer:
                if problem_is_weak:
                    problem = Prediction(answer["problem_type"], problem.confidence, "llm")
                    problem_is_weak = False
                if urgency_is_weak:
                    urgency = Prediction(answer["urgency"], urgency.confidence, "llm")
                    urgency_is_weak = False

        # 4. SLA rule và đưa vào hàng đợi
        rule = sla.apply_sla(urgency.label, problem.label, tier, created_at)
        record.update(
            status="open",
            problem_type=problem.label,
            problem_confidence=round(problem.confidence, 4),
            problem_source=problem.source,
            urgency=urgency.label,
            urgency_confidence=round(urgency.confidence, 4),
            urgency_source=urgency.source,
            priority=rule["priority"],
            team=rule["team"],
            deadline=rule["deadline"].isoformat() if rule["deadline"] else None,
            needs_review=int(problem_is_weak or urgency_is_weak or urgency.label is None),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        record["id"] = self.store.add(record)
        return record

    def _call_llm(self, content):
        """Gọi LLM an toàn: lỗi hoặc nhãn lạ thì bỏ qua, không làm sập hệ thống."""
        try:
            answer = self.llm(content)
            if (answer and answer["problem_type"] in config.PROBLEM_TYPES
                    and answer["urgency"] in config.URGENCY_LEVELS):
                return answer
        except Exception as error:
            logger.warning("Gọi LLM thất bại: %s", error)
        return None

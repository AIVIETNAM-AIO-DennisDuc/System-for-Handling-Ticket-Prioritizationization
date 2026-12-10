"""Chạy:  python -m pytest"""
import pytest

from ticket_system import config
from ticket_system.classifiers.urgency import MODEL_FILENAME, URGENCY_MODEL_DIR
from ticket_system.classifiers import (Classifier, Prediction, ProblemTypeClassifier,
                                       UrgencyClassifier)
from ticket_system.pipeline import TicketPipeline
from ticket_system.report import build_ticket_table, to_csv
from ticket_system.storage import TicketStore


class FakeModel(Classifier):
    def __init__(self, label, confidence):
        self.result = Prediction(label, confidence)

    def predict(self, content):
        return self.result


def make_pipeline(tmp_path, problem=0.9, urgency=0.9, llm=lambda content: None):
    return TicketPipeline(FakeModel("billing", problem), FakeModel("high", urgency),
                          TicketStore(tmp_path / "test.db"), llm=llm)


TICKET = {"content": "I was double charged", "customer_tier": "enterprise",
          "time_at": "2026-12-10T08:00:00+07:00"}


def test_sla_rule(tmp_path):
    result = make_pipeline(tmp_path).process(TICKET)
    assert (result["priority"], result["team"]) == ("P2", "Billing")
    assert result["deadline"] == "2026-12-10T03:00:00+00:00"  # 01:00 UTC + 4 giờ x 0.5
    assert result["needs_review"] == 0


def test_llm_replaces_only_weak_model(tmp_path):
    def fake_llm(content):
        return {"problem_type": "alerts", "urgency": "critical"}

    result = make_pipeline(tmp_path, urgency=0.2, llm=fake_llm).process(TICKET, use_llm=True)
    assert result["problem_type"] == "billing"
    assert (result["urgency"], result["urgency_source"]) == ("critical", "llm")


def test_llm_failure_marks_for_review(tmp_path):
    pipeline = make_pipeline(tmp_path, problem=0.2, llm=lambda content: {"bad": 1})
    assert pipeline.process(TICKET)["needs_review"] == 1


def test_duplicate_and_spam(tmp_path):
    pipeline = make_pipeline(tmp_path)
    first = pipeline.process(TICKET)
    assert pipeline.process(TICKET) == {"status": "duplicate", "id": first["id"]}
    assert pipeline.process({"content": "!!! 123"})["status"] == "spam"


@pytest.mark.parametrize("ticket", [{}, {"content": "  "}, {"content": 5},
                                    {"content": "a", "customer_tier": "gold"}])
def test_invalid_ticket(tmp_path, ticket):
    with pytest.raises(ValueError):
        make_pipeline(tmp_path).process(ticket)


def test_report_escapes_formula(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.process({"content": "=HYPERLINK(1) help"})
    assert b"'=HYPERLINK" in to_csv(build_ticket_table(pipeline.store.list_all()))


def test_real_models(tmp_path):
    if not (URGENCY_MODEL_DIR / MODEL_FILENAME).is_file():
        pytest.skip("Run python training/train_urgency.py to generate the Urgency model.")
    pipeline = TicketPipeline(ProblemTypeClassifier(), UrgencyClassifier(),
                              TicketStore(tmp_path / "real.db"))
    result = pipeline.process({"content": "I was double charged on my latest invoice."},
                              use_llm=False)
    assert result["problem_type"] == "billing"
    assert result["urgency_source"] == "model"
    assert result["urgency"] in config.URGENCY_LEVELS
    assert result["priority"] == config.PRIORITY_BY_URGENCY[result["urgency"]]
    assert result["deadline"] is not None
    assert build_ticket_table(pipeline.store.list_all())["sla_status"].tolist() == ["On track"]

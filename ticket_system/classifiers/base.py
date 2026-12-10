"""Khuôn chung cho mọi model. Model mới chỉ cần viết hàm predict()."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Prediction:
    label: str | None
    confidence: float
    source: str = "model"  # "model", "llm" hoặc "not_integrated"


class Classifier(ABC):
    @abstractmethod
    def predict(self, content: str) -> Prediction:
        """Nhận nội dung gốc của ticket, trả về nhãn và confidence."""

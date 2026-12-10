"""CHỖ TRỐNG: model 2, phân loại mức độ khẩn cấp (urgent level). Chưa tích hợp."""
from .base import Classifier, Prediction


class UrgencyClassifier(Classifier):
    is_integrated = False  # đổi thành True sau khi ghép model

    def __init__(self):
        # TODO: nạp model tại đây (nạp một lần)
        pass

    def predict(self, content):
        """Trả về Prediction(label, confidence), label thuộc config.URGENCY_LEVELS."""
        # TODO: dự đoán bằng model
        return Prediction(None, 0.0, "not_integrated")

"""Model 2: phân loại mức độ khẩn cấp (TF-IDF + Logistic Regression)."""
import pickle

from .. import config
from .base import Classifier, Prediction

URGENCY_MODEL_DIR = config.ROOT_DIR / "models" / "urgency"
MODEL_FILENAME = "LogisticRegression_UrgencyType.pkl"


class UrgencyClassifier(Classifier):
    is_integrated = True

    def __init__(self, model_dir=URGENCY_MODEL_DIR):
        path = model_dir / MODEL_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy model: {path}. Chạy python training/train_urgency.py."
            )

        with path.open("rb") as model_file:
            self.model = pickle.load(model_file)
        if set(self.model.classes_) != set(config.URGENCY_LEVELS):
            raise ValueError("File model phải chứa đủ bốn nhãn urgency.")

    def predict(self, content):
        text = content if isinstance(content, str) else ""
        if not text.strip():
            return Prediction(None, 0.0)
        probabilities = self.model.predict_proba([text])[0]
        best = int(probabilities.argmax())
        return Prediction(str(self.model.classes_[best]), float(probabilities[best]))

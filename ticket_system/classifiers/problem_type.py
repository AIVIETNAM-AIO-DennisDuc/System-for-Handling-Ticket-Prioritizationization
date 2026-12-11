"""Model 1: phân loại loại vấn đề (CatBoost)."""
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .. import config
from ..preprocessing import clean_text
from .base import Classifier, Prediction


class ProblemTypeClassifier(Classifier):
    def __init__(self, model_dir=config.PROBLEM_TYPE_MODEL_DIR):
        path = model_dir / "catboost_problem_type.cbm"
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy model: {path}")
        self.model = CatBoostClassifier()
        self.model.load_model(str(path))

    def predict(self, content):
        text = clean_text(content)
        if not text:
            return Prediction(None, 0.0)
        pool = Pool(pd.DataFrame({"text": [text]}), text_features=["text"])
        probabilities = self.model.predict_proba(pool)[0]
        best = int(probabilities.argmax())
        return Prediction(str(self.model.classes_[best]), float(probabilities[best]))

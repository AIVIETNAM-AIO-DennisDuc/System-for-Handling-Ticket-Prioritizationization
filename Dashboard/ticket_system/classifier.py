"""Stage II - AI classification: load a weights file, predict label + confidence."""

import io
import joblib
import numpy as np


def load_model_file(data):
    """Load the bytes of a weights file -> (classifier, vectorizer)."""
    if data.startswith(b"CBM1"):  # CatBoost's own format (.cbm)
        from catboost import CatBoostClassifier
        return CatBoostClassifier().load_model(blob=data), None

    obj = joblib.load(io.BytesIO(data))
    if isinstance(obj, dict):
        parts = list(obj.values())
    elif isinstance(obj, (tuple, list)):
        parts = list(obj)
    else:
        parts = [obj]  
    classifier = next((p for p in parts if hasattr(p, "predict")), None)
    vectorizer = next((p for p in parts if hasattr(p, "transform") and not hasattr(p, "predict")), None)
    return classifier, vectorizer


def predict(model, vectorizer, text):
    """Return (label, confidence) for one text."""
    if vectorizer is not None:
        X = vectorizer.transform([text])
    elif hasattr(model, "get_text_feature_indices"):  # CatBoost reads raw text as a column
        X = [[text]]
    else:  # sklearn Pipeline with its own vectorizer
        X = [text]
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))[0]
    else:  # e.g. LinearSVC has no probabilities: softmax over its decision scores
        scores = np.atleast_1d(np.asarray(model.decision_function(X), dtype=float)[0])
        if scores.size == 1:  # binary: one score -> [negative, positive]
            scores = np.array([-scores[0], scores[0]])
        proba = np.exp(scores - scores.max())
        proba /= proba.sum()
    return str(np.ravel(model.classes_)[proba.argmax()]), float(proba.max())

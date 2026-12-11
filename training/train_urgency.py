"""Train lại model urgency.

Chạy từ thư mục gốc: python training/train_urgency.py [--output models/urgency]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ticket_system import config  # noqa: E402

DATA_DIR = config.ROOT_DIR / "data" / "polaris_processed"
URGENCY_MODEL_DIR = config.ROOT_DIR / "models" / "urgency"
MODEL_FILENAME = "LogisticRegression_UrgencyType.pkl"
LABELS = config.URGENCY_LEVELS
SPLITS = ["train", "validation", "test"]


def load_data(path, label_column="priority"):
    data = pd.read_csv(path, encoding="utf-8-sig")
    data = data.rename(columns={label_column: "label"})
    data["label"] = data["label"].str.strip().str.lower()
    data["created_at"] = pd.to_datetime(data["created_at"], utc=True)
    data["key"] = (
        data["content"].fillna("").str.normalize("NFKC").str.casefold()
        .str.replace(r"[^\w]+", " ", regex=True).str.strip()
    )
    return data.sort_values("created_at")


def load_splits(data_dir):
    """Giữ bản ghi sớm và loại nội dung hoặc sự cố trùng giữa các tập."""
    parts = {}
    seen_keys, seen_events = set(), set()
    for split in SPLITS:
        rows = load_data(data_dir / f"{split}.csv")
        valid = rows["key"].ne("") & rows["label"].isin(LABELS)
        consistent = rows.groupby("key")["label"].transform("nunique").eq(1)
        fresh = ~rows["key"].isin(seen_keys) & ~rows["event_id"].isin(seen_events)
        parts[split] = rows.loc[valid & consistent & fresh].drop_duplicates("key")
        seen_keys.update(rows["key"])
        seen_events.update(rows["event_id"].dropna())
        if set(parts[split]["label"]) != set(LABELS):
            raise ValueError(f"Tập {split} phải có đủ bốn nhãn sau khi lọc.")
    return parts


def build_pipeline():
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.99, sublinear_tf=True, max_features=20_000
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        sublinear_tf=True, max_features=25_000,
    )
    features = FeatureUnion(
        [("word", word), ("char", char)],
        transformer_weights={"word": 1.0, "char": 0.65},
    )
    model = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
    return Pipeline([("features", features), ("model", model)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output", type=Path, default=URGENCY_MODEL_DIR
    )
    args = parser.parse_args()

    parts = load_splits(args.data_dir)
    train = parts["train"]
    pipeline = build_pipeline().fit(train["content"], train["label"])

    for split in ("validation", "test"):
        rows = parts[split]
        predicted = pipeline.predict(rows["content"])
        score = f1_score(rows["label"], predicted, labels=LABELS, average="macro")
        print(f"{split} | {len(rows)} ticket | Macro-F1 {score:.4f}")
        print(classification_report(rows["label"], predicted, labels=LABELS, zero_division=0))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / MODEL_FILENAME).open("wb") as model_file:
        pickle.dump(pipeline, model_file, protocol=4)
    (args.output / "config.json").write_text(json.dumps(
        {"threshold": config.URGENCY_THRESHOLD,
         "classes": [str(label) for label in pipeline.classes_]}, indent=2), encoding="utf-8")



if __name__ == "__main__":
    main()

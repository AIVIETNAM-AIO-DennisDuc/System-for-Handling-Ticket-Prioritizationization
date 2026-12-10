"""Train lại model problem type.

Chạy từ thư mục gốc:  python training/train_problem_type.py [--feedback ticket_report.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ticket_system import config  # noqa: E402
from ticket_system.preprocessing import clean_text  # noqa: E402

DATA_DIR = config.ROOT_DIR / "data" / "polaris_processed"


def load_data(path, label_column="topic"):
    data = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["content", label_column])
    data = data.assign(text=data["content"].map(clean_text), label=data[label_column])
    return data[data["text"] != ""][["text", "label"]]


def to_pool(data):
    return Pool(data[["text"]], label=data["label"], text_features=["text"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feedback", help="Báo cáo CSV xuất từ dashboard")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--output", type=Path, default=config.PROBLEM_TYPE_MODEL_DIR)
    args = parser.parse_args()

    train = load_data(DATA_DIR / "train.csv")
    if args.feedback:
        # Phản hồi đặt trước để được giữ lại khi trùng nội dung với dữ liệu cũ
        train = pd.concat([load_data(args.feedback, "correct_problem_type"), train])
    train = train.drop_duplicates(subset="text")
    validation = load_data(DATA_DIR / "validation.csv")
    test = load_data(DATA_DIR / "test.csv")

    model = CatBoostClassifier(
        loss_function="MultiClass", iterations=args.iterations, learning_rate=0.15, depth=6,
        auto_class_weights="Balanced", early_stopping_rounds=50, random_seed=42,
        verbose=50, allow_writing_files=False)
    model.fit(to_pool(train), eval_set=to_pool(validation))

    predictions = model.predict(to_pool(test)).ravel()
    print(classification_report(test["label"], predictions, digits=3))
    print("Test Macro-F1:", round(f1_score(test["label"], predictions, average="macro"), 4))

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.output / "catboost_problem_type.cbm"))
    (args.output / "config.json").write_text(json.dumps(
        {"threshold": config.PROBLEM_TYPE_THRESHOLD,
         "classes": [str(c) for c in model.classes_]}, indent=2))


if __name__ == "__main__":
    main()

"""Train and evaluate the usable six-label baseline from raw personality data."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from personality_llm.writing_style import STYLES, load_styles

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/raw/personality/train.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()
    rows, audit = load_styles(args.data)
    if len(rows) < 30 or len(audit["clean_class_counts"]) != 6:
        raise ValueError("دادهٔ کافی برای شش برچسب موجود نیست.")
    x_train, x_test, y_train, y_test = train_test_split(
        [x for x, _ in rows], [y for _, y in rows], test_size=0.2,
        stratify=[y for _, y in rows], random_state=42)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                   min_df=2, max_features=45000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    names = sorted(STYLES)
    report = {"task": "writing_style_six_classes_not_big_five", "audit": audit,
              "train_size": len(x_train), "held_out_size": len(x_test),
              "accuracy": accuracy_score(y_test, predicted),
              "macro_precision": precision_score(y_test, predicted, average="macro", zero_division=0),
              "macro_recall": recall_score(y_test, predicted, average="macro", zero_division=0),
              "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
              "weighted_f1": f1_score(y_test, predicted, average="weighted", zero_division=0),
              "labels": names, "confusion_matrix": confusion_matrix(y_test, predicted, labels=names).tolist(),
              "caveat": "The supplied test.csv has no labels; all metrics use a held-out subset of train.csv."}
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / "styles.joblib")
    (args.output / "styles_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

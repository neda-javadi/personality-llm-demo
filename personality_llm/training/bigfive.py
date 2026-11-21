"""Research path: train five score regressors only from five-dimensional labels."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from personality_llm.config import MIN_PARTICIPANTS, SEED
from personality_llm.schema import TRAITS
from personality_llm.evaluation.metrics import constant_baseline, evaluate
from personality_llm.training.labels import read_rows

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def fit(texts, targets, weights=None, encoder=None):
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                            min_df=2, max_features=50000, sublinear_tf=True)
    if encoder:
        from personality_llm.training.transformer_features import TransformerFeatures
        features = FeatureUnion([("lexical", tfidf),
                                 ("semantic", TransformerFeatures(encoder))])
    else:
        features = tfidf
    model = Pipeline([
        ("features", features),
        ("regressor", Ridge(alpha=3.0)),
    ])
    model.fit(texts, targets, regressor__sample_weight=weights)
    return model


def scores(model, texts, targets):
    pred = np.clip(model.predict(texts), 0, 1)
    evaluation = evaluate(targets, pred)
    return {"mae": evaluation["mean"]["mae"],
            "trait_mae": {key: evaluation["per_trait"][key]["mae"] for key in TRAITS},
            "mean": evaluation["mean"],
            "per_trait": evaluation["per_trait"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, required=True,
                        help="CSV with text,openness,conscientiousness,extraversion,agreeableness,neuroticism in [0,1]")
    parser.add_argument("--pseudo", type=Path, help="Optional LLM-generated CSV with the same columns plus confidence")
    parser.add_argument("--encoder", help="Optional locally cached Transformer model, e.g. HooshvareLab/bert-base-parsbert-uncased")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()
    truth = read_rows(args.labeled)
    if len(truth) < MIN_PARTICIPANTS:
        raise ValueError(f"برای ارزیابی مستقل، دست‌کم {MIN_PARTICIPANTS} متن با پنج برچسب معتبر لازم است.")
    texts = list(truth)
    train, test = train_test_split(texts, test_size=0.2, random_state=SEED)
    targets = np.asarray([truth[x][0] for x in train])
    heldout = np.asarray([truth[x][0] for x in test])
    baseline = fit(train, targets, encoder=args.encoder)
    report = {"task": "big_five_score_regression", "labeled_count": len(truth),
              "features": "TF-IDF + Transformer" if args.encoder else "TF-IDF",
              "train_count": len(train), "held_out_count": len(test),
              "primary_metrics": ["mae", "pearson"],
              "constant_mean_baseline": constant_baseline(targets, heldout)["mean"],
              "baseline": scores(baseline, test, heldout)}
    chosen = baseline
    if args.pseudo:
        pseudo = read_rows(args.pseudo, pseudo=True)
        # Exclude overlap with *all* authentic labels, including held-out data.
        pseudo = {text: row for text, row in pseudo.items() if text not in truth}
        report["accepted_pseudo_count"] = len(pseudo)
        if pseudo:
            augmented = fit(train + list(pseudo),
                            np.vstack([targets, [row[0] for row in pseudo.values()]]),
                            np.asarray([1.0] * len(train) +
                                       [0.25 * row[1] for row in pseudo.values()]),
                            encoder=args.encoder)
            report["augmented"] = scores(augmented, test, heldout)
            if report["augmented"]["mae"] < report["baseline"]["mae"]:
                chosen = augmented
    report["selected"] = "augmented" if chosen is not baseline else "baseline"
    report["warning"] = "These are text-derived estimates, not validated psychological assessments."
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen, args.output / "bigfive.joblib")
    (args.output / "bigfive_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

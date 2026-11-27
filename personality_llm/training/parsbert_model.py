"""Persian-native Big Five model on ParsBERT embeddings, fitted on the questionnaire respondents.

ParsBERT reads Persian directly, so no translation step is involved. With a
few dozen labelled respondents a full fine-tune would simply memorise them, so
the encoder stays frozen and a heavily regularised Ridge head is fitted on its
embeddings. Accuracy is the leave-one-out figure against a constant-mean
baseline; the model is flagged as better only if it actually beats that baseline.

    python -m personality_llm.training.parsbert_model
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from personality_llm.evaluation.metrics import evaluate, leave_one_out_baseline
from personality_llm.schema import PARSBERT_BASE_DIR, PARSBERT_DIR
from personality_llm.training.labels import read_participants, read_rows
from personality_llm.training.transformer_features import TransformerFeatures

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENCODER = ROOT / "models" / PARSBERT_BASE_DIR
DEFAULT_ALPHA = 10.0
PSEUDO_WEIGHT = 0.25
ALPHA_GRID = (1.0, 10.0, 100.0)


def embed(texts, encoder):
    return TransformerFeatures(str(encoder), max_length=256).fit(texts).transform(list(texts)) / 0.05


def leave_one_out(vectors, targets, alpha, extra_vectors=None, extra_targets=None, extra_weights=None):
    predictions = np.zeros_like(targets, dtype=float)
    for index in range(len(targets)):
        keep = [other for other in range(len(targets)) if other != index]
        train_x, train_y = vectors[keep], targets[keep]
        weights = np.ones(len(keep))
        if extra_vectors is not None and len(extra_vectors):
            train_x = np.vstack([train_x, extra_vectors])
            train_y = np.vstack([train_y, extra_targets])
            weights = np.concatenate([weights, extra_weights])
        model = Ridge(alpha=alpha).fit(train_x, train_y, sample_weight=weights)
        predictions[index] = np.clip(model.predict(vectors[index:index + 1])[0], 0, 1)
    return predictions


def build(labeled, pseudo_path, encoder, output, alpha=DEFAULT_ALPHA):
    groups, _ = read_participants(labeled)
    rows = [row for group in groups.values() for row in group]
    texts = [row.text for row in rows]
    targets = np.array([row.scores for row in rows], float)
    vectors = embed(texts, encoder)
    extra_vectors = extra_targets = extra_weights = None
    pseudo_count = 0
    if pseudo_path and Path(pseudo_path).is_file():
        pseudo = {text: row for text, row in read_rows(pseudo_path, pseudo=True).items()
                  if text not in set(texts)}
        if pseudo:
            pseudo_count = len(pseudo)
            extra_vectors = embed(list(pseudo), encoder)
            extra_targets = np.array([row[0] for row in pseudo.values()], float)
            extra_weights = np.array([PSEUDO_WEIGHT * row[1] for row in pseudo.values()], float)
    report = {"task": "parsbert_embeddings_ridge", "participants": len(rows),
              "encoder": "HooshvareLab/bert-base-parsbert-uncased (frozen)",
              "fine_tuning": f"full fine-tuning skipped: {len(rows)} samples would only be memorised",
              "alpha": alpha, "pseudo_rows_available": pseudo_count,
              "constant_baseline_loo": leave_one_out_baseline(targets)["mean"], "variants": {}}
    for alpha_value in ALPHA_GRID:
        loo = leave_one_out(vectors, targets, alpha_value)
        report["variants"][f"alpha_{alpha_value:g}"] = evaluate(targets, loo)["mean"]
    chosen = leave_one_out(vectors, targets, alpha)
    report["leave_one_out"] = evaluate(targets, chosen)["mean"]
    if extra_vectors is not None:
        with_pseudo = leave_one_out(vectors, targets, alpha, extra_vectors, extra_targets, extra_weights)
        report["leave_one_out_with_pseudo"] = evaluate(targets, with_pseudo)["mean"]
    report["beats_constant_baseline"] = bool(
        report["leave_one_out"]["mae"] < report["constant_baseline_loo"]["mae"])
    report["status"] = "exploratory"
    report["warning"] = f"n={len(rows)}; exploratory model, not a validated assessment."
    model = Pipeline([("features", TransformerFeatures(str(encoder), max_length=256)),
                      ("regressor", Ridge(alpha=alpha * 0.05 ** 2))])
    model.fit(texts, targets)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "bigfive.joblib")
    loo_rows = {row.participant_id: list(map(float, values)) for row, values in zip(rows, chosen)}
    saved = {"labeled_sha256": hashlib.sha256(Path(labeled).read_bytes()).hexdigest(),
             "predictions": loo_rows}
    (output / "loo_predictions.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=ROOT / "data/processed/bigfive_labeled.csv")
    parser.add_argument("--pseudo", type=Path, default=ROOT / "data/processed/pseudo_bigfive.csv")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / PARSBERT_DIR)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    args = parser.parse_args()
    print(json.dumps(build(args.labeled, args.pseudo, args.encoder, args.output, args.alpha),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

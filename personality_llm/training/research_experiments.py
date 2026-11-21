"""Five-seed baselines, pseudo-label ablation, and optional Transformer/MLP study.

The fixed, participant-level test set is evaluated only with --final after
recruitment closes. Development reports contain validation scores only.
"""

import argparse
import csv
import json
import os
import statistics
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from scipy.sparse import vstack as sparse_vstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from personality_llm.config import SEED
from personality_llm.schema import TRAITS
from personality_llm.text import normalize
from personality_llm.evaluation.metrics import evaluate
from personality_llm.training.labels import read_participants, read_rows, split_summary


ROOT = Path(__file__).resolve().parents[2]


class HazmText(BaseEstimator, TransformerMixin):
    """Optional Persian normalization and word tokenization for the study."""

    def fit(self, texts, y=None):
        return self

    def transform(self, texts):
        from hazm import Normalizer, word_tokenize
        normalizer = Normalizer()
        return [" ".join(word_tokenize(normalizer.normalize(normalize(text))))
                for text in texts]


class TorchRegressor:
    """Small two-hidden-layer regressor with dropout and validation early stop."""

    def __init__(self, seed=SEED, epochs=35, batch_size=32, learning_rate=.001,
                 dropout=.2, patience=5):
        self.seed, self.epochs = seed, epochs
        self.batch_size, self.learning_rate = batch_size, learning_rate
        self.dropout, self.patience = dropout, patience

    def fit(self, x, y, x_val, y_val, weights=None):
        import copy
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        x_val = np.asarray(x_val, dtype=np.float32)
        y_val = np.asarray(y_val, dtype=np.float32)
        weights = np.ones(len(x), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        self.net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(),
                                 nn.Dropout(self.dropout), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, 5), nn.Sigmoid())
        optim = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        inputs = torch.from_numpy(x)
        targets = torch.from_numpy(y)
        sample_weights = torch.from_numpy(weights)
        val_inputs = torch.from_numpy(x_val)
        best, stale, state = float("inf"), 0, None
        for epoch in range(self.epochs):
            self.net.train()
            indices = torch.randperm(len(x))
            for batch in indices.split(self.batch_size):
                optim.zero_grad()
                error = (self.net(inputs[batch]) - targets[batch]).square().mean(1)
                loss = (error * sample_weights[batch]).sum() / sample_weights[batch].sum()
                loss.backward()
                optim.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = (self.net(val_inputs) - torch.from_numpy(y_val)).abs().mean().item()
            if val_loss < best - 1e-5:
                best, stale, state = val_loss, 0, copy.deepcopy(self.net.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()
        self.epochs_run = epoch + 1
        return self

    def predict(self, x):
        import torch
        with torch.inference_mode():
            return self.net(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()


class ResearchPredictor:
    """Inference adapter for the selected lexical or semantic research model."""

    def __init__(self, extractor, regressor):
        self.extractor, self.regressor = extractor, regressor

    def predict(self, texts):
        x = self.extractor.transform([normalize(text) for text in texts])
        if isinstance(self.regressor, TorchRegressor) and hasattr(x, "toarray"):
            x = x.toarray()
        return np.clip(self.regressor.predict(x), 0, 1)


class BinaryLogisticBaseline:
    """Thresholded classification baseline with five probabilities as outputs."""

    def fit(self, x, y):
        self.classifiers = []
        for i in range(y.shape[1]):
            binary = (y[:, i] >= .5).astype(int)
            classifier = (LogisticRegression(max_iter=1000, class_weight="balanced")
                          if len(set(binary)) == 2 else DummyClassifier(strategy="most_frequent"))
            classifier.fit(x, binary)
            self.classifiers.append(classifier)
        return self

    def predict(self, x):
        values = []
        for classifier in self.classifiers:
            probabilities = classifier.predict_proba(x)
            classes = list(classifier.classes_)
            values.append(probabilities[:, classes.index(1)] if 1 in classes
                          else np.zeros(x.shape[0]))
        return np.column_stack(values)


def metric_report(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, 1)
    evaluation = evaluate(y_true, y_pred)
    report = {"mae": evaluation["mean"]["mae"],
              "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
              "pearson": evaluation["mean"]["pearson"],
              "spearman": evaluation["mean"]["spearman"],
              "mean": evaluation["mean"],
              "per_trait": {}}
    for i, trait in enumerate(TRAITS):
        real, predicted = y_true[:, i], y_pred[:, i]
        binary_real, binary_pred = real >= .5, predicted >= .5
        row = dict(evaluation["per_trait"][trait])
        row["rmse"] = round(float(np.sqrt(mean_squared_error(real, predicted))), 4)
        row["weighted_f1"] = round(float(f1_score(binary_real, binary_pred, average="weighted", zero_division=0)), 4)
        row["confusion_matrix"] = confusion_matrix(binary_real, binary_pred, labels=[False, True]).tolist()
        report["per_trait"][trait] = row
    return report


def _mean_or_none(values):
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 4) if values else None


def features(kind, train_text, val_text, pseudo_text, *, encoder=None, hazm=False):
    if kind == "semantic":
        if not encoder:
            raise ValueError("Transformer weights must be cached locally and --encoder supplied")
        from personality_llm.training.transformer_features import TransformerFeatures
        transformer = TransformerFeatures(encoder)
        extractor = Pipeline([("hazm", HazmText()), ("transformer", transformer)]) if hazm else transformer
        extractor.fit(train_text)
        return (extractor, extractor.transform(train_text), extractor.transform(val_text),
                extractor.transform(pseudo_text) if pseudo_text else None)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                 min_df=2, max_features=6000, sublinear_tf=True)
    extractor = Pipeline([("hazm", HazmText()), ("tfidf", vectorizer)]) if hazm else vectorizer
    x = extractor.fit_transform(train_text)
    return (extractor, x, extractor.transform(val_text),
            extractor.transform(pseudo_text) if pseudo_text else None)


def fit_candidate(name, train_text, train_y, val_text, val_y, pseudo,
                  *, encoder=None, seed=SEED, hazm=False, tune=True):
    semantic = name.startswith("transformer")
    augmented = name.endswith("_pseudo")
    extractor, x, x_val, x_pseudo = features("semantic" if semantic else "lexical",
                                            train_text, val_text,
                                            list(pseudo) if augmented else [], encoder=encoder,
                                            hazm=hazm)
    weights = None
    if augmented and pseudo:
        x = np.vstack([x, x_pseudo]) if semantic else sparse_vstack([x, x_pseudo])
        train_y = np.vstack([train_y, [row[0] for row in pseudo.values()]])
        weights = np.array([1.0] * len(train_text) + [.25 * row[1] for row in pseudo.values()])
    if name == "logistic_regression_binary":
        model = BinaryLogisticBaseline().fit(x, train_y)
    elif name.startswith("ridge") or name.startswith("transformer_ridge"):
        model = Ridge(alpha=3.0)
        model.fit(x, train_y, sample_weight=weights)
    elif name == "svr":
        model = MultiOutputRegressor(SVR(C=1.0, epsilon=.1))
        model.fit(x, train_y)
    elif name == "random_forest":
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                      random_state=seed, n_jobs=-1)
        model.fit(x, train_y)
    else:
        dense = x.toarray() if hasattr(x, "toarray") else x
        dense_val = x_val.toarray() if hasattr(x_val, "toarray") else x_val
        options = [(0.001, .2, 32), (.0005, .3, 16)] if tune else [(0.001, .2, 32)]
        fitted = [TorchRegressor(seed=seed, learning_rate=lr, dropout=dropout,
                                 batch_size=batch).fit(dense, train_y, dense_val, val_y, weights)
                  for lr, dropout, batch in options]
        model = min(fitted, key=lambda candidate: mean_absolute_error(
            val_y, candidate.predict(dense_val)))
    predictions = model.predict(x_val.toarray() if isinstance(model, TorchRegressor) and hasattr(x_val, "toarray") else x_val)
    return {"features": extractor, "regressor": model}, metric_report(val_y, predictions)


def candidates(encoder=None, pseudo=False):
    names = ["ridge", "logistic_regression_binary", "svr", "random_forest", "deep_mlp"]
    if pseudo:
        names += ["ridge_pseudo", "deep_mlp_pseudo"]
    if encoder:
        names += ["transformer_ridge", "transformer_mlp"]
        if pseudo:
            names += ["transformer_ridge_pseudo", "transformer_mlp_pseudo"]
    return names


def run(labeled, output, *, pseudo_path=None, encoder=None, seeds=5, final=False,
        deploy=False, hazm=False, tune=True, allow_small=False, allow_extra_origins=False):
    if deploy and not final:
        raise ValueError("Deployment requires a frozen final study (--final)")
    groups, metadata = read_participants(labeled, with_meta=True,
                                         allow_extra_origins=allow_extra_origins)
    questionnaire_id = metadata["questionnaire_ids"][0]
    pool = groups["train"] + groups["validation"]
    min_pool, min_test = 40, 5
    if not allow_small and (len(pool) < min_pool or len(groups["test_reserved"]) < min_test):
        raise ValueError("At least 40 training/validation users and 5 reserved test users required; "
                         "use --pilot to dry-run the pipeline before data collection closes. "
                         "A 30-person sample cannot run --final: the frozen split needs 40 in "
                         "train/validation plus 5 held out, which only 45+ participants satisfy. "
                         "With n=30, report the exploratory leave-one-out results instead.")
    if allow_small and (len(pool) < 2 or not groups["test_reserved"]):
        raise ValueError("Pilot mode still needs at least two training users and one reserved test user")
    all_texts = {row.text for group in groups.values() for row in group}
    pseudo = read_rows(pseudo_path, pseudo=True) if pseudo_path else {}
    pseudo = {text: row for text, row in pseudo.items() if normalize(text) not in all_texts}
    names = candidates(encoder, bool(pseudo))
    if allow_small:
        # Tiny pilot runs keep to the fast learners; neural and Transformer paths
        # are validated on the real study once enough participants exist.
        names = [name for name in names if "mlp" not in name and not name.startswith("transformer")]
    outcomes = {name: [] for name in names}
    secondary = {name: {"pearson": [], "f1_macro": [], "accuracy": []} for name in names}
    for seed in range(seeds):
        train_rows, val_rows = train_test_split(pool, test_size=.18, random_state=seed)
        train_text = [row.text for row in train_rows]
        train_y = np.array([row.scores for row in train_rows])
        val_text = [row.text for row in val_rows]
        val_y = np.array([row.scores for row in val_rows])
        for name in names:
            _, metrics = fit_candidate(name, train_text, train_y, val_text, val_y,
                                       pseudo, encoder=encoder, seed=seed,
                                       hazm=hazm, tune=tune)
            outcomes[name].append(metrics["mae"])
            for key in secondary[name]:
                secondary[name][key].append(metrics["mean"][key])
    summary = {name: {"mean_mae": round(statistics.mean(values), 4),
                      "std_mae": round(statistics.pstdev(values), 4),
                      "runs": values,
                      **{"mean_" + key: _mean_or_none(secondary[name][key])
                         for key in secondary[name]}}
               for name, values in outcomes.items()}
    selected = min(summary, key=lambda name: summary[name]["mean_mae"])
    report = {"questionnaire_id": questionnaire_id,
              "mode": "pilot" if allow_small else "development",
              "sample_counts": {name: len(values) for name, values in groups.items()},
              "label_origins": split_summary(groups),
              "pseudo_count": len(pseudo), "encoder": encoder,
              "hazm_preprocessing": hazm, "neural_hyperparameter_search": tune,
              "seeds": seeds, "validation": summary, "selected_by_validation": selected,
              "binary_threshold": .5,
              "descriptive": {
                  "text_length_min": min(len(text) for text in all_texts),
                  "text_length_median": statistics.median(len(text) for text in all_texts),
                  "text_length_max": max(len(text) for text in all_texts),
                  "trait_mean": {key: round(float(np.mean([row.scores[i] for group in groups.values() for row in group])), 4)
                                 for i, key in enumerate(TRAITS)},
              },
              "note": "MAE and correlation (Pearson/Spearman) are the primary metrics; "
                      "Accuracy/Precision/Recall/F1 at the prespecified 0.5 low/high threshold are secondary."
              }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.bar(list(summary), [summary[key]["mean_mae"] for key in summary],
                 yerr=[summary[key]["std_mae"] for key in summary], capsize=3)
        axis.set_ylabel("Validation MAE: five-seed mean ± standard deviation")
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        figure.savefig(output / "development_model_mae.png", dpi=160)
        plt.close(figure)
    except ImportError:
        report["plot_warning"] = "Install matplotlib for research plots."
    if final:
        # An inner split supplies early stopping for the neural model.
        fit_rows, val_rows = train_test_split(pool, test_size=.15, random_state=SEED)
        if allow_small and len(val_rows) < 1:
            val_rows = fit_rows[:1]
        model, _ = fit_candidate(selected,
                                 [row.text for row in fit_rows], np.array([row.scores for row in fit_rows]),
                                 [row.text for row in val_rows], np.array([row.scores for row in val_rows]),
                                 pseudo, encoder=encoder, hazm=hazm, tune=tune)
        test_text = [row.text for row in groups["test_reserved"]]
        test_y = np.array([row.scores for row in groups["test_reserved"]])
        predictor = ResearchPredictor(model["features"], model["regressor"])
        predicted = predictor.predict(test_text)
        report["final_test"] = metric_report(test_y, predicted)
        report["largest_errors"] = [{"sample_index": i, "mean_absolute_error": round(float(error), 4)}
                                    for i, error in sorted(enumerate(np.abs(predicted-test_y).mean(axis=1)),
                                                           key=lambda pair: pair[1], reverse=True)[:10]]
        with (output / "errors_for_private_review.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["sample_index", "text", *["true_" + key for key in TRAITS],
                             *["pred_" + key for key in TRAITS]])
            for item in report["largest_errors"]:
                i = item["sample_index"]
                writer.writerow([i, test_text[i], *test_y[i], *predicted[i]])
        joblib.dump(predictor, output / "research_model.joblib")
        if deploy:
            destination = ROOT / "models"
            destination.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix="research_", suffix=".joblib", dir=destination)
            os.close(handle)
            try:
                joblib.dump(predictor, temporary)
                os.replace(temporary, destination / "bigfive.joblib")
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            report["deployed_to_ui"] = True
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            figure, axis = plt.subplots(figsize=(9, 4))
            axes = list(report["final_test"]["per_trait"])
            axis.bar(axes, [report["final_test"]["per_trait"][key]["mae"] for key in axes])
            axis.set_ylabel("MAE")
            axis.set_title("Final held-out error by Big Five dimension")
            axis.tick_params(axis="x", rotation=25)
            figure.tight_layout()
            figure.savefig(output / "final_trait_mae.png", dpi=160)
            plt.close(figure)
        except ImportError:
            report["plot_warning"] = "Install matplotlib for a final error plot."
    (output / ("final_report.json" if final else "development_report.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=ROOT / "data/processed/bigfive_labeled.csv")
    parser.add_argument("--pseudo", type=Path)
    parser.add_argument("--encoder", help="Locally cached Persian Transformer, e.g. HooshvareLab/bert-base-parsbert-uncased")
    parser.add_argument("--hazm", action="store_true", help="Normalize and tokenize with Hazm")
    parser.add_argument("--quick", action="store_true", help="Skip neural hyperparameter comparison")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--final", action="store_true", help="Use the fixed test set once after collection is closed")
    parser.add_argument("--pilot", action="store_true",
                        help="Small-N dry run for the end-to-end pipeline; never report as a final result")
    parser.add_argument("--deploy", action="store_true", help="Deploy the selected final model to the local UI")
    parser.add_argument("--allow-extra-origins", action="store_true",
                        help="Permit mixing questionnaire versions or label origins in one study")
    parser.add_argument("--output", type=Path, default=ROOT / "models/research")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.deploy and args.pilot:
        parser.error("--deploy requires a real final study; --pilot cannot deploy")
    report = run(args.labeled, args.output, pseudo_path=args.pseudo,
                 encoder=args.encoder, seeds=args.seeds, final=args.final,
                 deploy=args.deploy, hazm=args.hazm, tune=not args.quick,
                 allow_small=args.pilot, allow_extra_origins=args.allow_extra_origins)
    print(json.dumps({"selected": report["selected_by_validation"],
                      "output": str(args.output), "final": args.final}, ensure_ascii=False))


if __name__ == "__main__":
    main()

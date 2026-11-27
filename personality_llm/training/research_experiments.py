"""Compare model families and pseudo-label ablations on a participant split.

The final study and the small-sample benchmark use separate reports. The
benchmark's fixed holdout is internal to the pilot, never an independent test.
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
from scipy.sparse import hstack as sparse_hstack, vstack as sparse_vstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from personality_llm.config import SEED
from personality_llm.schema import TRAITS
from personality_llm.text import normalize
from personality_llm.evaluation.metrics import evaluate
from personality_llm.training.labels import DEFAULT_MIN_CONFIDENCE, load_labeled, read_participants, split_summary


ROOT = Path(__file__).resolve().parents[2]
PILOT_OUTPUT = ROOT / "models" / "proposal_pilot"
PSEUDO_WEIGHT = 0.25
ABLATIONS = {
    "pseudo_effect_on_parsbert_mlp": ("transformer_mlp", "transformer_mlp_pseudo"),
    "pseudo_effect_on_parsbert_ridge": ("transformer_ridge", "transformer_ridge_pseudo"),
    "parsbert_vs_tfidf_with_reference_labels": ("deep_mlp", "transformer_mlp"),
    "parsbert_vs_tfidf_with_pseudo_labels": ("deep_mlp_pseudo", "transformer_mlp_pseudo"),
    "pseudo_effect_on_hybrid_mlp": ("hybrid_mlp", "hybrid_mlp_pseudo"),
    "tfidf_addition_to_parsbert_mlp_with_pseudo_labels": ("transformer_mlp_pseudo", "hybrid_mlp_pseudo"),
}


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
        mean_weight = sample_weights.mean()
        val_inputs = torch.from_numpy(x_val)
        best, stale, state = float("inf"), 0, None
        for epoch in range(self.epochs):
            self.net.train()
            indices = torch.randperm(len(x))
            for batch in indices.split(self.batch_size):
                optim.zero_grad()
                error = (self.net(inputs[batch]) - targets[batch]).square().mean(1)
                loss = (error * sample_weights[batch]).mean() / mean_weight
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
    report["mean"]["weighted_f1"] = _mean_or_none(
        row["weighted_f1"] for row in report["per_trait"].values())
    return report


def _mean_or_none(values):
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 4) if values else None


class FrozenFeatures:
    """Reuse fixed encoder vectors within one run; never save participant text."""

    def __init__(self, encoder, hazm):
        from personality_llm.training.transformer_features import TransformerFeatures
        transformer = TransformerFeatures(encoder)
        self.extractor = (Pipeline([("hazm", HazmText()), ("transformer", transformer)])
                          if hazm else transformer)
        self.vectors = {}

    def transform(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.vectors))
        if missing:
            if not self.vectors:
                self.extractor.fit(missing)
            self.vectors.update(zip(missing, self.extractor.transform(missing)))
        return np.vstack([self.vectors[text] for text in texts])


class HybridFeatures:
    """Use the same two feature blocks during training and later prediction."""

    def __init__(self, lexical, semantic):
        self.lexical, self.semantic = lexical, semantic

    def transform(self, texts):
        return sparse_hstack([self.lexical.transform(texts), self.semantic.transform(texts)], format="csr")


def features(kind, train_text, val_text, pseudo_text, *, encoder=None, hazm=False, frozen=None):
    if kind in {"semantic", "hybrid"}:
        if not encoder:
            raise ValueError("Transformer weights must be cached locally and --encoder supplied")
        frozen = frozen if frozen is not None else FrozenFeatures(encoder, hazm)
        if kind == "semantic":
            return (frozen.extractor, frozen.transform(train_text), frozen.transform(val_text),
                    frozen.transform(pseudo_text) if pseudo_text else None)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                 min_df=2, max_features=6000, sublinear_tf=True)
    extractor = Pipeline([("hazm", HazmText()), ("tfidf", vectorizer)]) if hazm else vectorizer
    train = extractor.fit_transform(train_text)
    validation = extractor.transform(val_text)
    pseudo = extractor.transform(pseudo_text) if pseudo_text else None
    if kind == "hybrid":
        return (HybridFeatures(extractor, frozen.extractor),
                sparse_hstack([train, frozen.transform(train_text)], format="csr"),
                sparse_hstack([validation, frozen.transform(val_text)], format="csr"),
                sparse_hstack([pseudo, frozen.transform(pseudo_text)], format="csr") if pseudo_text else None)
    return extractor, train, validation, pseudo


def fit_candidate(name, train_text, train_y, val_text, val_y, pseudo,
                  *, encoder=None, seed=SEED, hazm=False, tune=True, frozen=None):
    kind = "hybrid" if name.startswith("hybrid") else "semantic" if name.startswith("transformer") else "lexical"
    augmented = name.endswith("_pseudo")
    extractor, x, x_val, x_pseudo = features(kind,
                                            train_text, val_text,
                                            list(pseudo) if augmented else [], encoder=encoder,
                                            hazm=hazm, frozen=frozen)
    weights = None
    if augmented and pseudo:
        x = np.vstack([x, x_pseudo]) if kind == "semantic" else sparse_vstack([x, x_pseudo], format="csr")
        train_y = np.vstack([train_y, [row[0] for row in pseudo.values()]])
        weights = np.array([1.0] * len(train_text) + [PSEUDO_WEIGHT * row.confidence for row in pseudo.values()])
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
        names += ["transformer_ridge", "transformer_mlp", "hybrid_mlp"]
        if pseudo:
            names += ["transformer_ridge_pseudo", "transformer_mlp_pseudo", "hybrid_mlp_pseudo"]
    return names


def predict_candidate(name, model, texts, frozen):
    if name.startswith("transformer"):
        return model["regressor"].predict(frozen.transform(texts))
    return ResearchPredictor(model["features"], model["regressor"]).predict(texts)


def paired_ablations(validation, held_out):
    result = {}
    for key, (baseline, variant) in ABLATIONS.items():
        if baseline not in validation or variant not in validation:
            continue
        deltas = [round(v - b, 4) for b, v in zip(validation[baseline]["runs"], validation[variant]["runs"])]
        metrics = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "weighted_f1")
        result[key] = {"baseline": baseline, "variant": variant,
                       "validation_delta_mae_by_seed": deltas,
                       "validation_mean_delta_mae": _mean_or_none(deltas),
                       "held_out_delta_mae": round(held_out[variant]["mae"] - held_out[baseline]["mae"], 4),
                       "held_out_classification_deltas": {
                           metric: round(held_out[variant]["mean"][metric] - held_out[baseline]["mean"][metric], 4)
                           for metric in metrics}}
    return result


def pilot_markdown(report):
    counts = report["held_out_counts"]
    lines = ["# آزمایش مقدماتی طرح پیشنهادی", "",
             "این گزارش با داده‌های پرسش‌نامهٔ پایلوت تهیه شده است. افراد بخش آزمون در این اجرا "
             "وارد آموزش یا اعتبارسنجی نشده‌اند، اما همین نمونه قبلاً در تحلیل کنارگذاری تک‌نفره "
             "بررسی شده است. نتیجه، اعتبارسنجی مستقل یا نهایی نیست.", "",
             f"- تقسیم اجرای آزمون: {counts['train']} نفر آموزش، {counts['validation']} نفر "
             f"اعتبارسنجی، {counts['test']} نفر آزمون ثابت.",
             f"- تکرارهای اعتبارسنجی: {report['seeds']}؛ شبه‌برچسب‌های آموزش: {report['pseudo_count']}.",
             f"- انتخاب بر اساس MAE اعتبارسنجی: `{report['selected_by_validation']}`.",
             "- معیار اصلی MAE است. شاخص‌های طبقه‌بندی با آستانهٔ اکتشافی ۰٫۵ محاسبه شده‌اند.",
             "", "| مدل | MAE اعتبارسنجی (میانگین ± انحراف معیار) | MAE آزمون | صحت | Precision ماکرو | Recall ماکرو | F1 ماکرو | F1 وزنی |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, test in report["held_out"].items():
        val = report["validation"].get(name)
        summary = f"{val['mean_mae']:.4f} ± {val['std_mae']:.4f}" if val else "—"
        metrics = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "weighted_f1")
        stats = " | ".join(f"{test['mean'][metric]:.4f}" for metric in metrics)
        lines.append(f"| `{name}` | {summary} | {test['mae']:.4f} | {stats} |")
    lines.extend(["", "اختلاف MAE = نسخهٔ مورد مقایسه منهای مدل پایه؛ مقدار منفی یعنی خطای کمتر.", "",
                  "| مقایسه | اختلاف میانگین MAE اعتبارسنجی | اختلاف MAE آزمون |",
                  "|---|---:|---:|"])
    for name, row in report["ablations"].items():
        lines.append(f"| `{name}` | {row['validation_mean_delta_mae']:+.4f} | {row['held_out_delta_mae']:+.4f} |")
    lines.extend(["", "معیارها و ماتریس اغتشاشِ هر عامل در `pilot_benchmark.json` آمده‌اند.", ""])
    return "\n".join(lines)


def run(labeled, output, *, pseudo_path=None, encoder=None, seeds=5, final=False,
        deploy=False, hazm=False, tune=True, allow_small=False, allow_extra_origins=False,
        benchmark_pilot=False):
    if seeds < 1:
        raise ValueError("At least one seed is required")
    if final and (allow_small or benchmark_pilot):
        raise ValueError("The pilot cannot generate or deploy a final model")
    if deploy and not final:
        raise ValueError("Deployment requires a frozen final study (--final)")
    if benchmark_pilot and (allow_small or not encoder or not pseudo_path):
        raise ValueError("The pilot benchmark requires a local encoder and a pseudo-label CSV")
    groups, metadata = read_participants(labeled, with_meta=True,
                                         allow_extra_origins=allow_extra_origins)
    questionnaire_id = metadata["questionnaire_ids"][0]
    pool = groups["train"] + groups["validation"]
    min_pool, min_test = 40, 5
    if not (allow_small or benchmark_pilot) and (len(pool) < min_pool or len(groups["test_reserved"]) < min_test):
        raise ValueError("At least 40 training/validation users and 5 reserved test users required; "
                         "use --pilot to dry-run the pipeline before data collection closes. "
                         "A 30-person sample cannot run --final: the frozen split needs 40 in "
                         "train/validation plus 5 held out, which only 45+ participants satisfy. "
                         "With n=30, use --benchmark-pilot for a separate exploratory comparison.")
    if allow_small and (len(pool) < 2 or not groups["test_reserved"]):
        raise ValueError("Pilot mode still needs at least two training users and one reserved test user")
    if benchmark_pilot and (len(pool) < 10 or len(groups["test_reserved"]) < min_test):
        raise ValueError("The pilot benchmark requires at least 10 development and 5 held-out participants")
    if any(row.origin == "pseudo" for group in groups.values() for row in group):
        raise ValueError("Pseudo labels are only accepted through the separate training-only input")
    all_texts = {row.text for group in groups.values() for row in group}
    pseudo, pseudo_audit = load_labeled(pseudo_path, kind="pseudo") if pseudo_path else ({}, None)
    pseudo = {text: row for text, row in pseudo.items() if text not in all_texts}
    if benchmark_pilot and not pseudo:
        raise ValueError("No nonoverlapping pseudo labels passed the confidence filter")
    if final and not (encoder and pseudo):
        raise ValueError("The final study requires a local Transformer and eligible pseudo labels")
    names = candidates(encoder, bool(pseudo))
    if allow_small:
        # Tiny pilot runs keep to the fast learners; neural and Transformer paths
        # are validated on the real study once enough participants exist.
        names = [name for name in names if "mlp" not in name and not name.startswith("transformer")]
    frozen = FrozenFeatures(encoder, hazm) if encoder and not allow_small else None
    outcomes = {name: [] for name in names}
    secondary = {name: {"pearson": [], "f1_macro": [], "accuracy": []} for name in names}
    for seed in range(seeds):
        train_rows, val_rows = train_test_split(pool, test_size=.18, random_state=seed)
        if not allow_small:
            train_rows, stop_rows = train_test_split(train_rows, test_size=.2, random_state=seed)
        else:
            stop_rows = val_rows
        train_text = [row.text for row in train_rows]
        train_y = np.array([row.scores for row in train_rows])
        val_text = [row.text for row in val_rows]
        val_y = np.array([row.scores for row in val_rows])
        stop_text = [row.text for row in stop_rows]
        stop_y = np.array([row.scores for row in stop_rows])
        for name in names:
            model, metrics = fit_candidate(name, train_text, train_y, stop_text, stop_y,
                                           pseudo, encoder=encoder, seed=seed,
                                           hazm=hazm, tune=tune, frozen=frozen)
            if not allow_small:
                metrics = metric_report(val_y, predict_candidate(name, model, val_text, frozen))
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
    dev_texts = [row.text for row in pool]
    report = {"questionnaire_id": questionnaire_id,
              "mode": "final" if final else "pilot_benchmark" if benchmark_pilot else "pilot" if allow_small else "development",
              "sample_counts": {name: len(values) for name, values in groups.items()},
              "label_origins": split_summary(groups),
              "pseudo_count": len(pseudo), "encoder": encoder,
              "pseudo_policy": {"min_confidence": DEFAULT_MIN_CONFIDENCE,
                                "weight_multiplier": PSEUDO_WEIGHT,
                                "excluded_exact_overlap": pseudo_audit["accepted"] - len(pseudo) if pseudo_audit else 0,
                                "load_audit": pseudo_audit},
              "hazm_preprocessing": hazm, "neural_hyperparameter_search": tune,
              "seeds": seeds, "validation": summary, "selected_by_validation": selected,
              "validation_protocol": ("separate_fit_early_stop_score" if not allow_small else "fit_and_score"),
              "binary_threshold": .5,
              "descriptive": {
                  "scope": "development",
                  "text_length_min": min(map(len, dev_texts)),
                  "text_length_median": statistics.median(map(len, dev_texts)),
                  "text_length_max": max(map(len, dev_texts)),
                  "trait_mean": {key: round(float(np.mean([row.scores[i] for row in pool])), 4)
                                 for i, key in enumerate(TRAITS)},
              },
              "note": "MAE and correlation (Pearson/Spearman) are the primary metrics; "
                      "Accuracy/Precision/Recall/F1 at the prespecified 0.5 low/high threshold are secondary."
              }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if benchmark_pilot or final:
        fit_rows, val_rows = train_test_split(pool, test_size=.18, random_state=SEED)
        fit_text = [row.text for row in fit_rows]
        fit_y = np.array([row.scores for row in fit_rows])
        val_text = [row.text for row in val_rows]
        val_y = np.array([row.scores for row in val_rows])
        test_rows = groups["test_reserved"]
        test_text = [row.text for row in test_rows]
        test_y = np.array([row.scores for row in test_rows])
        held_out = {"constant_mean_baseline": metric_report(test_y, np.broadcast_to(fit_y.mean(axis=0), test_y.shape))}
        selected_model, selected_predictions = None, None
        for name in names:
            model, _ = fit_candidate(name, fit_text, fit_y, val_text, val_y, pseudo,
                                     encoder=encoder, seed=SEED, hazm=hazm, tune=tune, frozen=frozen)
            predicted = np.clip(predict_candidate(name, model, test_text, frozen), 0, 1)
            held_out[name] = metric_report(test_y, predicted)
            if name == selected:
                selected_model, selected_predictions = model, predicted
        report.update({"held_out": held_out, "held_out_seed": SEED,
                       "held_out_counts": {"train": len(fit_rows), "validation": len(val_rows), "test": len(test_rows)},
                       "holdout_status": "internal_pilot_not_independent" if benchmark_pilot else "reserved_split",
                       "ablations": paired_ablations(summary, held_out)})
    if benchmark_pilot:
        (output / "pilot_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (output / "pilot_benchmark.md").write_text(pilot_markdown(report), encoding="utf-8")
        return report
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.bar(list(summary), [summary[key]["mean_mae"] for key in summary],
                 yerr=[summary[key]["std_mae"] for key in summary], capsize=3)
        axis.set_ylabel(f"Validation MAE: {seeds} split(s), mean ± standard deviation")
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        figure.savefig(output / "development_model_mae.png", dpi=160)
        plt.close(figure)
    except ImportError:
        report["plot_warning"] = "Install matplotlib for research plots."
    if final:
        predictor = ResearchPredictor(selected_model["features"], selected_model["regressor"])
        predicted = selected_predictions
        report["final_test"] = held_out[selected]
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true", help="Use the fixed test set once after collection is closed")
    mode.add_argument("--pilot", action="store_true", help="Quick lexical validation dry run")
    mode.add_argument("--benchmark-pilot", action="store_true",
                      help="Run all candidates and paired ablations on an internal pilot holdout")
    parser.add_argument("--deploy", action="store_true", help="Deploy the selected final model to the local UI")
    parser.add_argument("--allow-extra-origins", action="store_true",
                        help="Permit mixing questionnaire versions or label origins in one study")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.deploy and not args.final:
        parser.error("--deploy requires --final")
    if args.benchmark_pilot and not (args.encoder and args.pseudo):
        parser.error("--benchmark-pilot requires --encoder and --pseudo")
    output = args.output or (PILOT_OUTPUT if args.benchmark_pilot else ROOT / "models/research")
    report = run(args.labeled, output, pseudo_path=args.pseudo,
                 encoder=args.encoder, seeds=args.seeds, final=args.final,
                 deploy=args.deploy, hazm=args.hazm, tune=not args.quick,
                 allow_small=args.pilot, allow_extra_origins=args.allow_extra_origins,
                 benchmark_pilot=args.benchmark_pilot)
    print(json.dumps({"selected": report["selected_by_validation"],
                      "output": str(output), "mode": report["mode"]}, ensure_ascii=False))


if __name__ == "__main__":
    from personality_llm.training.research_experiments import main

    main()

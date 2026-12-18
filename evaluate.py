"""Recalculate Project 4 classification metrics from Notebook 03 predictions.

Usage (run from the project folder):
    python evaluate.py "training_runs/20261218_031920_237919/evaluation_results/test_predictions.csv"

The same script accepts headlines_predictions.csv after the external label review.
No training, tokenization, or model selection is performed here.
"""
import sys
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

CLASSES = ["Culture", "Finance", "Medical", "Politics", "Religion", "Sports", "Tech"]


def evaluate(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    report = classification_report(y_true, y_pred, labels=CLASSES, zero_division=0)
    return metrics, report


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python evaluate.py <predictions.csv>")
    data = pd.read_csv(sys.argv[1])
    true_column = "true_category" if "true_category" in data else "label_name"
    for model, column in [
        ("TF-IDF + Logistic Regression", "baseline_prediction"),
        ("AraBERT", "arabert_prediction"),
    ]:
        y_true, y_pred = data[true_column], data[column]
        assert not y_true.isna().any() and not y_pred.isna().any()
        assert set(y_true).issubset(CLASSES) and set(y_pred).issubset(CLASSES)
        metrics, report = evaluate(y_true, y_pred)
        print(f"\n{model}")
        for name, score in metrics.items():
            print(f"{name}: {score:.4f}")
        print(report)

"""
train.py
--------
Trains a phishing email classifier combining:
  - TF-IDF features over the raw email text
  - Engineered features (URL structure, suspicious keywords, urgency language)

Usage:
    python train.py                  # uses built-in sample dataset
    python train.py --csv data.csv   # uses your own dataset (text,label columns)
"""

import argparse
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, roc_auc_score,
)

from dataset import load_dataset, load_dataset_from_csv
from features import EmailFeatureExtractor


def build_pipeline(model_name: str = "random_forest") -> Pipeline:
    """Combine TF-IDF text features with engineered structural features."""

    tfidf = TfidfVectorizer(
        max_features=1500,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    engineered = EmailFeatureExtractor()

    combined = FeatureUnion([
        ("text", tfidf),
        ("engineered", engineered),
    ])

    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            class_weight="balanced",
        )

    return Pipeline([
        ("features", combined),
        ("clf", clf),
    ])


def plot_confusion_matrix(y_true, y_pred, out_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Safe", "Phishing"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Phishing Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def main():
    parser = argparse.ArgumentParser(description="Train a phishing email classifier.")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV with text,label columns")
    parser.add_argument("--model", type=str, default="random_forest",
                         choices=["random_forest", "logistic_regression"])
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    print("Loading dataset...")
    df = load_dataset_from_csv(args.csv) if args.csv else load_dataset()
    print(f"  {len(df)} emails loaded ({df['label'].sum()} phishing / {(df['label']==0).sum()} safe)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].tolist(), df["label"].tolist(),
        test_size=args.test_size, random_state=42, stratify=df["label"],
    )

    print(f"Building pipeline (model={args.model})...")
    pipeline = build_pipeline(args.model)

    print("Training...")
    pipeline.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    if hasattr(pipeline.named_steps["clf"], "predict_proba") and len(set(y_test)) > 1:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC AUC: {auc:.4f}\n")

    # Cross-validation on the full dataset for a more robust estimate on small data
    try:
        cv_scores = cross_val_score(pipeline, df["text"].tolist(), df["label"].tolist(), cv=5)
        print(f"5-fold CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    except ValueError as e:
        print(f"(Skipping cross-validation: {e})")

    cm_path = f"{args.out_dir}/confusion_matrix.png"
    cm = plot_confusion_matrix(y_test, y_pred, cm_path)
    print(f"\nConfusion matrix:\n{cm}")
    print(f"Confusion matrix plot saved to {cm_path}")

    model_path = f"{args.out_dir}/phishing_model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()

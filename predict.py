"""
predict.py
----------
Load a trained model and classify new email text as Phishing or Safe.

Usage:
    python predict.py --model phishing_model.joblib --text "Your account will be suspended, click here..."
    python predict.py --model phishing_model.joblib --file email.txt
    python predict.py --model phishing_model.joblib   # interactive mode
"""

import argparse
import joblib
from features import extract_row_features


def classify(pipeline, text: str):
    pred = pipeline.predict([text])[0]
    label = "Phishing" if pred == 1 else "Safe"
    proba = None
    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        proba = pipeline.predict_proba([text])[0][1]  # P(phishing)
    return label, proba


def explain(text: str):
    feats = extract_row_features(text)
    reasons = []
    if feats["num_urls"] > 0:
        reasons.append(f"{feats['num_urls']} URL(s) found")
    if feats["has_suspicious_tld"]:
        reasons.append("suspicious top-level domain (.biz/.info/.xyz/etc.)")
    if feats["has_shortener"]:
        reasons.append("URL shortener detected")
    if feats["lookalike_domain_score"] > 0:
        reasons.append("look-alike domain pattern (e.g. paypa1, amaz0n)")
    if feats["keyword_hits"] >= 3:
        reasons.append(f"{feats['keyword_hits']} suspicious keyword hits")
    if feats["urgency_hits"] >= 2:
        reasons.append(f"{feats['urgency_hits']} urgency-language hits")
    if feats["exclamation_count"] >= 2:
        reasons.append("excessive exclamation marks")
    return reasons


def main():
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe.")
    parser.add_argument("--model", type=str, default="phishing_model.joblib")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()

    pipeline = joblib.load(args.model)

    def run(text):
        label, proba = classify(pipeline, text)
        proba_str = f" (confidence: {proba:.1%})" if proba is not None else ""
        print(f"\nResult: {label}{proba_str}")
        reasons = explain(text)
        if reasons and label == "Phishing":
            print("Signals detected: " + "; ".join(reasons))
        print()

    if args.text:
        run(args.text)
    elif args.file:
        with open(args.file, "r") as f:
            run(f.read())
    else:
        print("Interactive mode. Paste email text and press Enter (Ctrl+C to quit).\n")
        try:
            while True:
                text = input("Email text > ")
                if text.strip():
                    run(text)
        except KeyboardInterrupt:
            print("\nExiting.")


if __name__ == "__main__":
    main()

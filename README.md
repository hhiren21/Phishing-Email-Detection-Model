# Phishing Email Detection Model

A Scikit-learn pipeline that classifies emails as **Phishing** or **Safe** using
a combination of TF-IDF text features and engineered structural/URL features.

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Sample labeled dataset (25 phishing + 25 legitimate emails). Also supports loading your own CSV. |
| `features.py` | Engineered feature extractor: URL count, suspicious TLDs, URL shorteners, look-alike domains, phishing keywords, urgency language, punctuation/caps signals. |
| `train.py` | Builds the pipeline, trains the model, prints accuracy/classification report, saves a confusion matrix plot and the trained model. |
| `predict.py` | Loads the saved model and classifies new email text (CLI or interactive). |

## Quick start

```bash
pip install scikit-learn pandas numpy matplotlib joblib

# Train (uses built-in sample dataset)
python train.py --model random_forest

# Or train with your own dataset (CSV with "text" and "label" columns; label = 1 phishing, 0 safe)
python train.py --csv my_emails.csv --model logistic_regression

# Classify a new email
python predict.py --model phishing_model.joblib --text "Your account will be suspended, click here to verify..."

# Interactive mode
python predict.py --model phishing_model.joblib
```

## How it works

1. **Text features** — a `TfidfVectorizer` (unigrams + bigrams, 1500 max features,
   stopwords removed) captures wording patterns typical of phishing vs. legitimate mail.
2. **Engineered features** — a custom `EmailFeatureExtractor` pulls out signals that are
   strong phishing indicators on their own:
   - Number of URLs, presence of raw-IP URLs, suspicious TLDs (`.biz`, `.xyz`, `.info`...),
     URL shorteners, look-alike domains (e.g. `paypa1`, `amaz0n`)
   - Counts of suspicious keywords ("verify", "suspend", "confirm", "urgent"...) and
     urgency language ("act now", "24 hours", "final notice")
   - Structural signals: exclamation marks, all-caps words, `$` signs, text length
3. Both feature sets are combined with `FeatureUnion` and fed into a classifier
   (`RandomForestClassifier` by default, or `LogisticRegression` with `--model logistic_regression`).
4. `train.py` reports **accuracy, precision/recall/F1, ROC AUC, 5-fold cross-validation,
   and a confusion matrix** (saved as `confusion_matrix.png`).

## Using a real dataset

The included dataset is small and illustrative (good for demonstrating the pipeline,
not for production use). For real-world accuracy, swap in a larger labeled dataset —
e.g. Kaggle's phishing/spam email datasets — as a CSV with `text` and `label` columns,
then run `python train.py --csv your_file.csv`. The same pipeline and feature
extractor will work unchanged; larger, more diverse data is what will most improve
real-world performance.

## Extending it

- Add sender-domain / reply-to mismatch checks if you have email headers, not just body text.
- Add a `SUSPICIOUS_TLDS` / `SHORTENERS` list update as new phishing infrastructure emerges.
- Swap `RandomForestClassifier` for `GradientBoostingClassifier` or `SVC` and compare via
  `--model` (extend `build_pipeline` in `train.py`).
- Wrap `predict.py`'s `classify()` function in a small Flask/FastAPI endpoint for real-time scoring.

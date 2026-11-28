# Phishing Email Detection Model (Mini Project)

A Scikit-learn model that classifies email text as **Phishing** or **Safe**.

## Features
- Trains from a labelled CSV dataset.
- Uses TF-IDF text features plus URL and suspicious-language indicators.
- Prints accuracy, a classification report, and a confusion matrix.
- Saves a reusable model and predicts new email text.

## Important dataset note
The included CSV contains **small synthetic teaching examples**, not real inbox data or a validated benchmark. Its score only demonstrates the workflow; it is not a real-world accuracy claim. For meaningful evaluation, replace it with a larger, representative, trustworthy labelled dataset.

## Install
```bash
python -m pip install -r requirements.txt
```

## Train and evaluate
```bash
python phishing_detector.py train
```

## Predict
```bash
python phishing_detector.py predict --email "Urgent: verify your account immediately at http://example.com"
```

Custom CSV files must contain `email_text` and `label` columns. Labels must be `phishing` or `safe`.

## Safety
The script analyzes text only. It does not visit URLs, download attachments, or send email. Never open suspicious links or share passwords/OTPs. A model prediction is not proof; verify requests through a known official channel.

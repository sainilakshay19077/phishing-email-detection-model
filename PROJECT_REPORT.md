# Project Report: Phishing Email Detection Model

## 1. Objective
Build a machine-learning model using Scikit-learn to classify email text as Phishing or Safe.

## 2. Key Features
- Train on labelled phishing and legitimate email examples.
- Extract text features using TF-IDF.
- Analyze URL count, IP-based URLs, URL shorteners, urgent and suspicious words, exclamation marks, and message length.
- Classify messages and display accuracy and a confusion matrix.

## 3. Tools and Technologies
Python, Pandas, Scikit-learn, TF-IDF Vectorizer, Logistic Regression, and Joblib.

## 4. Working
1. Load and validate the CSV dataset.
2. Convert email text into TF-IDF features.
3. Extract URL and keyword indicators.
4. Split data into training and testing sets.
5. Train a Logistic Regression classifier.
6. Evaluate using accuracy, classification report, and confusion matrix.
7. Save the trained model for later predictions.

## 5. Expected Outcome
Demonstrate an end-to-end workflow that labels email text as Phishing or Safe and reports standard evaluation metrics.

## 6. Dataset Limitation
The bundled examples are synthetic and small, intended only to demonstrate the workflow. Their score is not a valid measure of real-world performance.

## 7. Conclusion
The project demonstrates text preprocessing, feature extraction, classification, model evaluation, and model saving in Python.

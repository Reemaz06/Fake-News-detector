"""
TruthCheck – Machine Learning Model Training Script (Step 3)

Trains a TF-IDF + Logistic Regression fake news classifier on the Kaggle
"Fake and Real News Dataset" (data/Fake.csv and data/True.csv) and saves the
trained model and vectorizer to model/model.pkl and model/vectorizer.pkl.
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from utils import clean_text

# File paths relative to the project root
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")

FAKE_CSV_PATH = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV_PATH = os.path.join(DATA_DIR, "True.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")


def load_and_prepare_data():
    """
    Step 1: Load Fake.csv and True.csv, assign labels, combine title + text,
    clean the text, and shuffle the dataset.
    Labels: 0 = Fake, 1 = Real.
    """
    if not os.path.exists(FAKE_CSV_PATH) or not os.path.exists(TRUE_CSV_PATH):
        print("Error: Dataset files not found!")
        print(f"Expected:\n  - {FAKE_CSV_PATH}\n  - {TRUE_CSV_PATH}")
        print(
            "\nPlease download the Kaggle 'Fake and Real News Dataset' "
            "and place Fake.csv and True.csv inside the data/ folder."
        )
        sys.exit(1)

    print("1. Loading dataset files...")
    fake_df = pd.read_csv(FAKE_CSV_PATH)
    true_df = pd.read_csv(TRUE_CSV_PATH)

    # Assign numeric target labels: 0 for Fake news, 1 for Real news
    fake_df["label"] = 0
    true_df["label"] = 1

    # Combine both datasets into a single DataFrame
    df = pd.concat([fake_df, true_df], ignore_index=True)

    # Merge headline ('title') and body ('text') into one input string
    df["combined_text"] = (
        df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
    )

    # Shuffle the rows so Fake and Real articles are mixed before splitting
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"   Loaded {len(fake_df)} Fake articles and {len(true_df)} Real articles.")
    print("2. Cleaning text (removing source clues, URLs, punctuation, numbers, stopwords)...")
    df["clean_text"] = df["combined_text"].apply(clean_text)

    # Drop any rows that became empty after cleaning
    df = df[df["clean_text"].str.strip().astype(bool)].reset_index(drop=True)
    print(f"   Remaining articles after cleaning: {len(df)}")

    return df["clean_text"], df["label"]


def train_and_evaluate(X, y):
    """
    Step 2-4: Split 80/20 (stratified), extract TF-IDF features, train
    Logistic Regression, print evaluation metrics, and return artifacts.
    """
    # Split into 80% training and 20% testing while keeping the Fake/Real ratio equal
    print("3. Splitting dataset (80% train / 20% test, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Convert text into TF-IDF vectors using unigrams and bigrams (up to 5,000 features).
    # Fit ONLY on training data to avoid leaking test vocabulary information.
    print("4. Fitting TF-IDF Vectorizer (max_features=5000, ngram_range=(1, 2))...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train a Logistic Regression classifier on the TF-IDF feature matrix
    print("5. Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    # Evaluate the trained model on the unseen 20% test set
    print("6. Evaluating on test set...")
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Model Evaluation Metrics ---")
    print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nConfusion Matrix (rows = Actual [Fake, Real], cols = Predicted [Fake, Real]):")
    print(cm)

    return model, vectorizer


def save_artifacts(model, vectorizer):
    """Step 5: Save the trained model and TF-IDF vectorizer to the model/ folder."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("\n--- Saved Artifacts ---")
    print(f"Model saved to     : {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")


def main():
    X, y = load_and_prepare_data()
    model, vectorizer = train_and_evaluate(X, y)
    save_artifacts(model, vectorizer)
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

# TruthCheck – Fake News Detector

A clean, minimal 3rd-year Computer Science mini project that classifies news headlines and articles as **Real** or **Fake** using Natural Language Processing (TF-IDF) and Logistic Regression.

## Features
- **User Authentication:** Register, login, and logout with PBKDF2 password hashing (`werkzeug.security`) and cookie-based Flask sessions.
- **Protected Routes:** `@login_required` protects `/detect`, `/predict`, and `/history`.
- **Live Fake News Detection:** Asynchronous `fetch` submission on `/detect` returns `Real` or `Fake` along with a confidence percentage without reloading the page.
- **Prediction History:** Stores each user's checks in SQLite (`predictions` table), displays them newest-first, and supports per-row deletion scoped to the logged-in user.
- **Leakage-Aware Preprocessing:** Strips news-agency datelines like `(Reuters)` and URLs/stopwords consistently across training and inference via `utils.py`.

## Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`fetch` API)
- **Backend:** Python, Flask, Werkzeug Security
- **Machine Learning:** scikit-learn (`TfidfVectorizer` + `LogisticRegression`), pandas, joblib
- **Database:** SQLite (`users` and `predictions` tables)

## Folder Structure

```text
VeriNews-AI/
├── app.py                  # Flask application, auth, /predict, history, error handlers
├── train_model.py          # ML training & evaluation pipeline
├── utils.py                # Shared clean_text() preprocessing function
├── requirements.txt        # Pinned Python dependencies
├── README.md
├── docs/
│   └── PROJECT_NOTES.md    # Architecture summary & 15 viva Q&A
├── data/                   # Place Kaggle Fake.csv and True.csv here
├── model/                  # Saved model.pkl and vectorizer.pkl
├── static/
│   ├── favicon.svg
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── main.js
└── templates/
    ├── base.html
    ├── index.html
    ├── register.html
    ├── login.html
    ├── detect.html
    ├── history.html
    ├── about.html
    ├── 404.html
    └── 500.html
```

## Setup & Run Instructions

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   Download the Kaggle **Fake and Real News Dataset** (`Fake.csv` and `True.csv`) and place both files inside the `data/` folder.

4. **Train the machine learning model:**
   ```powershell
   python train_model.py
   ```
   This prints Accuracy, Precision, Recall, F1 Score, and the Confusion Matrix, and saves `model/model.pkl` and `model/vectorizer.pkl`.

5. **Run the Flask application:**
   - **Standard mode (`debug=False`):**
     ```powershell
     python app.py
     ```
   - **Development mode (auto-reload on edits):**
     ```powershell
     $env:FLASK_DEBUG="1"
     $env:SECRET_KEY="your-local-secret-key"
     python app.py
     ```
   Open `http://127.0.0.1:5000` in Chrome.

## How to Use the Website
1. Open the **Home** page and click **Check News Now** (or **Register** in the header).
2. Create an account on **Register**, then sign in on **Login**.
3. On **Detect**, paste a news headline and article (at least 20 words) and click **Analyze**.
4. View the **Real** / **Fake** prediction and confidence percentage.
5. Open **History** to review your past checks or delete individual entries.

## Model Details
- **Vectorizer:** `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`
- **Classifier:** `LogisticRegression(max_iter=1000, random_state=42)`
- **Split:** 80% training / 20% testing (`stratify=y`, `random_state=42`)
- **Evaluation Metrics (Kaggle Fake & Real News Dataset — 44,889 articles, 80/20 split):**

  | Metric | Score |
  | :--- | :--- |
  | Accuracy | `98.11%` (`0.9811`) |
  | Precision | `0.9748` |
  | Recall | `0.9858` |
  | F1 Score | `0.9803` |

## Limitations & Future Improvements
### Limitations
- Trained on English news-style articles from a specific time window; performance drops on non-English text or unrelated writing styles.
- Very short snippets, opinion columns, or satire can be misclassified.
- Analyzes linguistic patterns rather than fact-checking claims against live news sources.

### Future Improvements
- Add cross-validation and compare additional classifiers (e.g., LinearSVC or fine-tuned transformer embeddings).
- Highlight influential words/n-grams behind each prediction for explainability.
- Support pagination and search/filtering on the History table.

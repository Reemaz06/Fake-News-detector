# TruthCheck – Fake News Detector

A clean, minimal 3rd-year Computer Science mini project that classifies previously unseen news headlines and articles as **Real** or **Fake** using TF-IDF and supervised machine learning, with multilingual support across 10 languages.

## Features
- **Unseen News Prediction:** Transforms any new article (newly written, copied from the web, Indian or international news) using the trained TF-IDF vectorizer and classifier—without checking whether the text exists in the training dataset.
- **Multilingual Pipeline (10 Languages):** Supports English, Tamil, Hindi, Telugu, Malayalam, Kannada, Bengali, Korean, French, and Spanish. English goes directly to the model; non-English text is detected and translated to English before classification.
- **Four Input Modes:** Text paste (`POST /predict`), Image Upload / OCR (`POST /analyze-image`), Public URL extraction (`POST /analyze-url`), and Document Upload (`.txt`, `.pdf`, `.docx`, `.md`, `.csv` via `POST /analyze-file`).
- **User Authentication & History:** Register, login, logout with PBKDF2 password hashing (`werkzeug.security`), Flask sessions, `@login_required` routes, and per-user SQLite history with delete support.
- **Leakage-Aware Shared Preprocessing:** `utils.clean_text()` strips wire datelines like `(Reuters)`, dataset prefixes (`Fact Check:`, `Getty Images`), URLs, numbers, punctuation, and stopwords consistently across training and prediction.

## Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`fetch` API)
- **Backend:** Python, Flask, Werkzeug Security
- **Machine Learning:** scikit-learn (`TfidfVectorizer`, calibrated `LinearSVC`, `LogisticRegression`), pandas, joblib
- **Multilingual & Extraction:** `langdetect`, `deep-translator`, `pytesseract`, `Pillow`, `requests`, `beautifulsoup4`, `pypdf`, `python-docx`, `charset-normalizer`
- **Database:** SQLite (`users` and `predictions` tables)

## Folder Structure

```text
VeriNews-AI/
├── app.py                     # Flask app, auth, /predict, /analyze-image, /analyze-url, /analyze-file, /history
├── train_model.py             # Baseline v1 trainer (ISOT only -> model.pkl)
├── prepare_datasets.py        # Downloads, standardizes & deduplicates 6 public datasets -> combined_news.csv
├── retrain_and_evaluate.py    # Trains & evaluates v2 model + cross-dataset tests -> model_v2.pkl
├── utils.py                   # Shared clean_text() preprocessing function
├── requirements.txt           # Pinned Python dependencies
├── services/
│   ├── multilingual.py        # Language detection + chunked translation + shared prediction pipeline
│   ├── ocr_service.py         # Tesseract OCR image validation & extraction
│   ├── url_service.py         # SSRF-safe URL fetcher & BeautifulSoup extractor
│   └── file_service.py        # Secure temp-file extractor (.txt, .pdf, .docx, .md, .csv)
├── data/                      # ISOT Fake.csv & True.csv, data/external/, combined_news.csv
├── model/                     # Saved v1 (model.pkl) and v2 (model_v2.pkl) artifacts
├── reports/
│   └── model_evaluation.md    # Genuine held-out, per-dataset, v1-vs-v2, and cross-dataset metrics
├── docs/
│   └── PROJECT_NOTES.md       # Architecture summary & 15 viva Q&A
├── tests/
│   ├── test_multilingual_app.py
│   ├── test_file_upload_and_v2.py
│   └── TEST_REPORT.md
├── static/
│   ├── favicon.svg
│   ├── css/style.css
│   └── js/main.js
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

1. **Create and activate a virtual environment (recommended):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the Flask application (`model_v2.pkl` is active by default):**
   ```powershell
   python app.py
   ```
   To switch back to the ISOT-only `v1` baseline model anytime:
   ```powershell
   $env:MODEL_VERSION="v1"
   python app.py
   ```
   Open `http://127.0.0.1:5000` in Chrome.

4. **Optional — Retrain models from scratch:**
   - **Baseline `v1` (ISOT only):** place `Fake.csv` and `True.csv` in `data/` and run `python train_model.py`.
   - **Multi-dataset `v2`:** run `python prepare_datasets.py` followed by `python retrain_and_evaluate.py`.

5. **Run the test suites:**
   ```powershell
   python -m pytest -v tests/test_file_upload_and_v2.py
   python -m pytest -v tests/test_multilingual_app.py
   ```

## Model Evaluation Summary (Genuine Held-Out Results)
- **Active `v2` model:** `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)` + `CalibratedClassifierCV(LinearSVC(class_weight="balanced"))` trained on **116,219** rows and evaluated on **29,055** held-out rows (`145,274` total deduplicated articles across ISOT, WELFake, IFND, LIAR, Constraint COVID-19, and FakeNewsNet).
- **Combined Held-Out Metrics (`v2` vs `v1`):**

  | Dataset Subset | `v1` (ISOT-only) Acc | `v2` (Multi-Dataset) Acc | `v2` F1 |
  | :--- | ---: | ---: | ---: |
  | `ifnd` (Indian News) | 50.39% | **90.94%** | 0.9344 |
  | `constraint_covid` | 49.62% | **81.72%** | 0.8408 |
  | `fakenewsnet_gossipcop` | 26.96% | **80.61%** | 0.8754 |
  | `fakenewsnet_politifact` | 61.49% | **72.97%** | 0.7403 |
  | `liar` | 48.78% | **61.80%** | 0.6922 |
  | `welfake` | 54.03% | **87.95%** | 0.8919 |
  | `isot` | **98.40%** | 95.16% | 0.9566 |
  | **Overall Combined (29,055 rows)** | **60.68%** | **88.09%** | **0.9060** |

  See [reports/model_evaluation.md](file:///c:/Users/reema/OneDrive/Desktop/VeriNews-AI/reports/model_evaluation.md) for cross-dataset generalization experiments and full metrics.

## Disclaimer & Limitations
> TruthCheck uses machine learning to predict whether a news article resembles real or fake news patterns learned from its training datasets. It can analyze previously unseen articles, but it cannot independently verify every news claim. Predictions may sometimes be incorrect, especially for breaking news, unfamiliar topics or insufficient information.

- Model confidence reflects statistical similarity to training patterns, not factual proof.
- Very short snippets, satire, or non-news forwards are filtered or may be misclassified.
- Non-English inputs depend on external machine translation before reaching the English classifier.

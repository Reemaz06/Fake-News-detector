# TruthCheck – Project Notes & Viva Preparation

## 1. Simple Architecture Overview

```text
[ User in Chrome ]
        │
        │  HTTP requests (GET/POST, JSON fetch on /predict)
        ▼
[ Flask Web Server (app.py) ]
   ├── Auth & Sessions (werkzeug.security + Flask session)
   ├── Text Cleaning   (utils.clean_text)
   ├── ML Prediction   (model/vectorizer.pkl + model/model.pkl)
   └── Persistence     (SQLite: truthcheck.db -> users, predictions)
```

1. **User -> Flask:** The user submits forms (`/register`, `/login`, `/history/delete/<id>`) or sends an asynchronous `fetch` JSON request to `/predict`.
2. **Flask -> Utils & ML Model:** Flask validates the input (at least 20 words), cleans the text using `clean_text()` in `utils.py`, converts it to a TF-IDF vector using the pre-loaded `vectorizer.pkl`, and predicts `Real` or `Fake` plus confidence using `model.pkl`.
3. **Flask -> SQLite Database:** Flask stores registered users (with hashed passwords) in `users` and every prediction in `predictions`, linked by `user_id`.

---

## 2. Main Files and Their Roles

| File | Purpose |
| :--- | :--- |
| `app.py` | Entry point of the Flask web server. Initializes SQLite tables, loads `model.pkl` and `vectorizer.pkl` once at startup, handles auth, `/predict`, `/history`, and 404/500 errors. |
| `utils.py` | Contains `clean_text(text)` so training (`train_model.py`) and live prediction (`app.py`) apply identical text cleaning. |
| `train_model.py` | Loads `data/Fake.csv` and `data/True.csv`, cleans text, splits 80/20, fits TF-IDF + Logistic Regression, prints metrics, and saves `.pkl` files into `model/`. |
| `templates/base.html` | Shared layout with header, navigation, flash messages, favicon, and footer. |
| `templates/*.html` | Page templates (`index`, `register`, `login`, `detect`, `history`, `about`, `404`, `500`) using Jinja2 inheritance and auto-escaping. |
| `static/css/style.css` | Clean, responsive stylesheet with navy (`#1f2a44`), light grey (`#f5f6f8`), white (`#ffffff`), and subtle blue (`#2b5fa5`). |
| `static/js/main.js` | Mobile menu toggle and `fetch("/predict")` logic for analyzing news without reloading the page. |
| `truthcheck.db` | Auto-created SQLite database storing `users` and `predictions`. |

---

## 3. 15 Likely Viva Questions & Clear Answers

1. **What is TF-IDF and why did you use it?**
   TF-IDF stands for *Term Frequency–Inverse Document Frequency*. It converts text into numbers by giving higher weight to words that appear frequently in a specific article (TF) while lowering the weight of words that appear in almost every document (IDF). Machine learning models need numerical vectors, and TF-IDF highlights informative keywords better than raw word counts.

2. **Why did you set `ngram_range=(1, 2)` in `TfidfVectorizer`?**
   `ngram_range=(1, 2)` includes both single words (unigrams, like `"breaking"`) and two-word phrases (bigrams, like `"white house"` or `"miracle cure"`). Bigrams capture short phrases and context that single words alone can miss.

3. **How does Logistic Regression classify news as Real or Fake?**
   Despite its name, Logistic Regression is a linear classification algorithm. It multiplies each TF-IDF feature by a learned weight, sums them up, and applies the sigmoid function to output a probability between 0 and 1. If the probability is $\ge 0.5$, it predicts `Real` (label 1); otherwise `Fake` (label 0).

4. **How do you calculate the confidence percentage?**
   We call `model.predict_proba(features)[0]`, which returns the predicted probability for both classes (`[P(Fake), P(Real)]`). We take the probability of the predicted class and multiply by 100.

5. **Why did you remove `(Reuters)` and datelines like `WASHINGTON (Reuters) -` during cleaning?**
   In the Kaggle dataset, almost all real news articles come from Reuters and start with a city + `(Reuters)` tag. Without removing it, the model could cheat by memorizing the word `"reuters"` instead of learning genuine writing patterns (dataset leakage).

6. **Why do you remove stopwords and punctuation?**
   Common words like `"the"`, `"is"`, and `"and"` (stopwords) and punctuation appear heavily in both real and fake articles, adding noise without helping classification. Removing them reduces vocabulary size and focuses the model on meaningful content words.

7. **Why did you use an 80/20 train/test split with `stratify=y`?**
   We train on 80% of the articles and reserve 20% as unseen test data to measure how well the model generalizes. `stratify=y` ensures both the training and test sets keep the exact same proportion of Real and Fake articles.

8. **Why do you call `fit_transform()` on training data and only `transform()` on test data?**
   Calling `fit()` learns the vocabulary and IDF weights. Fitting only on `X_train` prevents information from the test set from leaking into training, giving an honest evaluation score.

9. **What is the difference between Accuracy, Precision, Recall, and F1 Score?**
   - **Accuracy:** Overall percentage of correct predictions.
   - **Precision:** Out of all articles predicted as Real, how many were actually Real (measures false-positive control).
   - **Recall:** Out of all actually Real articles, how many did the model correctly find (measures false-negative control).
   - **F1 Score:** The harmonic mean of Precision and Recall, useful when balancing both errors.

10. **What is a Confusion Matrix?**
    It is a $2 \times 2$ table comparing actual labels against predicted labels: True Positives, True Negatives, False Positives, and False Negatives. It shows *which* kind of mistakes the model makes rather than just a single accuracy number.

11. **What is overfitting, and how does your pipeline reduce it?**
    Overfitting happens when a model memorizes noise or rare words in the training set and performs poorly on new articles. Limiting the vocabulary with `max_features=5000`, removing source leakage tags, and Logistic Regression's built-in L2 regularization help prevent overfitting.

12. **What are the limitations of TruthCheck?**
    It only checks writing style and word patterns learned from an English news dataset—it cannot verify facts against real-time news sources, and it can struggle with very short headlines, satire, or topics outside the dataset.

13. **Why do you hash passwords with `werkzeug.security` instead of storing plain text?**
    If the database is ever leaked, plain-text passwords would expose every user's account. `generate_password_hash` uses salted PBKDF2-HMAC-SHA256, making it computationally infeasible to reverse hashes back into passwords.

14. **How do Flask sessions and `@login_required` work?**
    After verifying the user's password, Flask stores `user_id` and `user_name` inside a cryptographically signed cookie (`session`) using `app.secret_key`. The `@login_required` decorator wraps `/detect`, `/predict`, and `/history` to check whether `user_id` is in `session` before running the route.

15. **Why load `model.pkl` and `vectorizer.pkl` once at startup instead of inside `/predict`?**
    Loading `.pkl` files from disk takes time and memory. Loading them once when `app.py` starts keeps `/predict` fast on every request. Also, using parameterized SQLite queries (`?` placeholders) prevents SQL injection, and Jinja2's auto-escaping prevents XSS when displaying saved text.

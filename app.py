"""
TruthCheck – Fake News Detector
Main Flask web application: authentication, ML inference, and prediction history.
"""

from datetime import datetime
from functools import wraps
import os
import re
import sqlite3
import joblib
from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.exceptions import BadRequest
from werkzeug.security import check_password_hash, generate_password_hash

from services.file_service import extract_text_from_file
from services.multilingual import MAX_TEXT_LENGTH, analyze_multilingual_text
from services.ocr_service import extract_text_from_image
from services.report_service import generate_prediction_report_pdf
from services.url_service import fetch_article_with_source
from utils import clean_text

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "truthcheck.db")

# Single-place model switch: "v2" (multi-dataset) or "v1" (ISOT-only).
# You can also override MODEL_PATH and VECTORIZER_PATH via environment variables.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v2").strip().lower()
MODEL_PRESETS = {
    "v1": ("model.pkl", "vectorizer.pkl"),
    "v2": ("model_v2.pkl", "vectorizer_v2.pkl"),
}
_preset_model_file, _preset_vec_file = MODEL_PRESETS.get(MODEL_VERSION, MODEL_PRESETS["v2"])
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", _preset_model_file))
VECTORIZER_PATH = os.environ.get("VECTORIZER_PATH", os.path.join(BASE_DIR, "model", _preset_vec_file))

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_WORD_COUNT = 20

app = Flask(__name__)

# Load secret key from environment variable; fall back to a local dev key if unset.
app.secret_key = os.environ.get("SECRET_KEY", "truthcheck-dev-secret-key")
app.config["DATABASE"] = DATABASE_PATH
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.json.ensure_ascii = False


def load_ml_artifacts():
    """
    Load the trained Logistic Regression model and TF-IDF vectorizer once at startup.
    Prints a clear message instead of crashing if the files do not exist yet.
    """
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        print(
            "[WARNING] ML model files not found in 'model/'. "
            "Run 'python train_model.py' first before using the Detect page."
        )
        return None, None

    try:
        loaded_model = joblib.load(MODEL_PATH)
        loaded_vectorizer = joblib.load(VECTORIZER_PATH)
        return loaded_model, loaded_vectorizer
    except Exception as exc:
        print(f"[WARNING] Failed to load ML model files: {exc}")
        return None, None


# Load ML artifacts once when app.py starts (not on every request).
model, vectorizer = load_ml_artifacts()


def get_db():
    """Return a per-request SQLite connection with dictionary-like row access."""
    if "db" not in g:
        conn = sqlite3.connect(app.config["DATABASE"])
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    """Close the SQLite connection automatically at the end of each request."""
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create the users and predictions tables automatically if they do not exist."""
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()
    conn.close()


API_JSON_ROUTES = ("/predict", "/analyze-image", "/analyze-url", "/analyze-file", "/download-report")


def login_required(view):
    """Decorator that restricts access to logged-in users."""
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if not session.get("user_id"):
            if request.path in API_JSON_ROUTES or request.is_json:
                return jsonify({"status": "error", "error": "Please log in to analyze news."}), 401
            flash("Please log in to access this page.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


# Ensure database tables exist on startup.
init_db()


@app.route("/")
def index():
    """Render the home page."""
    return render_template("index.html")


@app.route("/about")
def about():
    """Render the about page explaining the problem, approach, dataset, and limitations."""
    return render_template("about.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    """Handle user registration with server-side validation and PBKDF2 password hashing."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    error = None
    name = ""
    email = ""

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or len(name) > 100:
            error = "Please enter a valid full name (up to 100 characters)."
        elif not email or len(email) > 120 or not EMAIL_REGEX.match(email):
            error = "Please enter a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters long."
        elif password != confirm_password:
            error = "Passwords do not match."
        else:
            db = get_db()
            existing_user = db.execute(
                "SELECT id FROM users WHERE email = ?",
                (email,),
            ).fetchone()

            if existing_user is not None:
                error = "An account with this email already exists."
            else:
                password_hash = generate_password_hash(password)
                try:
                    db.execute(
                        "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                        (name, email, password_hash),
                    )
                    db.commit()
                except sqlite3.IntegrityError:
                    error = "An account with this email already exists."
                else:
                    flash("Registration successful. Please log in.", "success")
                    return redirect(url_for("login"))

    return render_template("register.html", error=error, name=name, email=email)


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user and store their session data."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    error = None
    email = ""

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            error = "Please enter both email and password."
        else:
            db = get_db()
            user = db.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()

            if user is None or not check_password_hash(user["password_hash"], password):
                error = "Invalid email or password."
            else:
                session.clear()
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                flash(f"Welcome back, {user['name']}.", "success")
                return redirect(url_for("detect"))

    return render_template("login.html", error=error, email=email)


@app.route("/logout")
def logout():
    """Log out the current user by clearing their Flask session."""
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/detect")
@login_required
def detect():
    """Render the protected Fake News Detector page."""
    model_ready = model is not None and vectorizer is not None
    stats = _get_user_stats(session["user_id"])
    return render_template("detect.html", model_ready=model_ready, stats=stats)


def _predict_english_text(english_text, min_clean_words=5, min_nnz=3):
    """
    Run the trained TF-IDF + classifier pipeline on previously unseen English text.
    Never checks training datasets for matches; transforms new text directly.
    Returns (label, confidence, error_message).
    """
    cleaned_text = clean_text(english_text)
    if not cleaned_text or len(cleaned_text.split()) < min_clean_words:
        return (
            None,
            None,
            "Please provide more descriptive news text for meaningful analysis.",
        )

    features = vectorizer.transform([cleaned_text])
    if features.nnz < min_nnz:
        return (
            None,
            None,
            "The text appears irrelevant or lacks enough recognizable news words for a reliable prediction. Please provide a fuller news article.",
        )

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    label = "Real" if prediction == 1 else "Fake"
    confidence = round(float(probabilities[prediction]) * 100, 2)
    return label, confidence, None


def _save_prediction_record(user_id, text, label, confidence):
    """Persist a completed prediction to the SQLite predictions table."""
    db = get_db()
    db.execute(
        "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
        (user_id, text, label, confidence),
    )
    db.commit()


def _get_user_stats(user_id):
    """Return persistent total, Real, and Fake prediction counts for `user_id`."""
    db = get_db()
    row = db.execute(
        """
        SELECT
            COUNT(*) AS total,
            COALESCE(SUM(CASE WHEN label = 'Real' THEN 1 ELSE 0 END), 0) AS real_count,
            COALESCE(SUM(CASE WHEN label = 'Fake' THEN 1 ELSE 0 END), 0) AS fake_count
        FROM predictions
        WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    if row is None:
        return {"total": 0, "real": 0, "fake": 0}
    return {
        "total": int(row["total"] or 0),
        "real": int(row["real_count"] or 0),
        "fake": int(row["fake_count"] or 0),
    }


def _build_unavailable_source_info():
    """Metadata payload when input is not submitted from a web URL."""
    return {"available": False, "name": None, "domain": None, "url": None}


def _finalize_prediction_result(result, source_info=None):
    """Save prediction once and attach source metadata, timestamp, and updated user stats."""
    _save_prediction_record(
        session["user_id"],
        result["original_text"],
        result["prediction"],
        result["confidence"],
    )
    result["source_info"] = source_info if source_info is not None else _build_unavailable_source_info()
    result["analyzed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    result["stats"] = _get_user_stats(session["user_id"])
    return result


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """Validate text, run multilingual pipeline + ML classifier, save to SQLite, and return JSON."""
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        "The ML model files were not found. "
                        "Run 'python train_model.py' first and restart the server."
                    ),
                }
            ),
            503,
        )

    try:
        if request.is_json:
            try:
                payload = request.get_json(force=False, silent=False)
            except BadRequest:
                return jsonify({"status": "error", "error": "Invalid JSON payload."}), 400
            if not isinstance(payload, dict):
                return jsonify({"status": "error", "error": "JSON body must be an object."}), 400
            raw_text = payload.get("text", "")
            selected_lang = payload.get("language", "auto")
        else:
            raw_text = request.form.get("text", "")
            selected_lang = request.form.get("language", "auto")

        result, status_code = analyze_multilingual_text(
            raw_text=raw_text,
            predict_fn=_predict_english_text,
            min_word_count=MIN_WORD_COUNT,
            max_text_length=MAX_TEXT_LENGTH,
            source_lang=selected_lang,
        )

        if status_code != 200:
            return jsonify(result), status_code

        _finalize_prediction_result(result)
        return jsonify(result), 200
    except Exception:
        app.logger.exception("Error while running /predict")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "An unexpected error occurred while analyzing the text. Please try again.",
                }
            ),
            500,
        )


@app.route("/analyze-image", methods=["POST"])
@login_required
def analyze_image():
    """Extract text from an uploaded news image via OCR and run the multilingual pipeline."""
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        "The ML model files were not found. "
                        "Run 'python train_model.py' first and restart the server."
                    ),
                }
            ),
            503,
        )

    try:
        image_file = request.files.get("image")
        selected_lang = request.form.get("language", "auto")
        extracted_text, ocr_warnings, ocr_meta, ocr_error, ocr_status = extract_text_from_image(
            image_file
        )
        if ocr_error:
            return (
                jsonify(
                    {
                        "status": "error" if ocr_status >= 500 else "empty_input",
                        "error": ocr_error,
                        "extracted_text": None,
                        **ocr_meta,
                    }
                ),
                ocr_status,
            )

        result, status_code = analyze_multilingual_text(
            raw_text=extracted_text,
            predict_fn=lambda txt: _predict_english_text(txt, min_clean_words=2, min_nnz=2),
            min_word_count=1,
            max_text_length=MAX_TEXT_LENGTH,
            source_lang=selected_lang,
        )
        result["extracted_text"] = extracted_text
        result["warnings"] = ocr_warnings + result.get("warnings", [])
        result.update(ocr_meta)

        if status_code != 200:
            return jsonify(result), status_code

        _finalize_prediction_result(result)
        return jsonify(result), 200
    except Exception:
        app.logger.exception("Error while running /analyze-image")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "An unexpected error occurred while analyzing the image.",
                }
            ),
            500,
        )


@app.route("/analyze-url", methods=["POST"])
@login_required
def analyze_url():
    """Fetch a public news URL, extract article text, and run the multilingual pipeline."""
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        "The ML model files were not found. "
                        "Run 'python train_model.py' first and restart the server."
                    ),
                }
            ),
            503,
        )

    try:
        if request.is_json:
            try:
                payload = request.get_json(force=False, silent=False)
            except BadRequest:
                return jsonify({"status": "error", "error": "Invalid JSON payload."}), 400
            if not isinstance(payload, dict):
                return jsonify({"status": "error", "error": "JSON body must be an object."}), 400
            raw_url = payload.get("url", "")
            selected_lang = payload.get("language", "auto")
        else:
            raw_url = request.form.get("url", "")
            selected_lang = request.form.get("language", "auto")

        extracted_text, final_url, source_info, fetch_error, fetch_status = fetch_article_with_source(raw_url)
        if fetch_error:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": fetch_error,
                        "extracted_text": None,
                        "source_url": final_url,
                    }
                ),
                fetch_status,
            )

        url_warnings = []
        if len(extracted_text) > MAX_TEXT_LENGTH:
            extracted_text = extracted_text[:MAX_TEXT_LENGTH].rsplit(" ", 1)[0]
            url_warnings.append(
                f"Extracted webpage text was truncated to {MAX_TEXT_LENGTH} characters for analysis."
            )

        result, status_code = analyze_multilingual_text(
            raw_text=extracted_text,
            predict_fn=lambda txt: _predict_english_text(txt, min_clean_words=2, min_nnz=2),
            min_word_count=1,
            max_text_length=MAX_TEXT_LENGTH,
            source_lang=selected_lang,
        )
        result["extracted_text"] = extracted_text
        result["source_url"] = final_url
        result["warnings"] = url_warnings + result.get("warnings", [])

        if status_code != 200:
            return jsonify(result), status_code

        _finalize_prediction_result(result, source_info=source_info)
        return jsonify(result), 200
    except Exception:
        app.logger.exception("Error while running /analyze-url")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "An unexpected error occurred while analyzing the URL.",
                }
            ),
            500,
        )


@app.route("/analyze-file", methods=["POST"])
@login_required
def analyze_file():
    """Extract text from an uploaded document (.txt/.pdf/.docx/.md/.csv) and run the multilingual pipeline."""
    if model is None or vectorizer is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        "The ML model files were not found. "
                        "Run 'python train_model.py' first and restart the server."
                    ),
                }
            ),
            503,
        )

    try:
        uploaded_file = request.files.get("file")
        selected_lang = request.form.get("language", "auto")
        extracted_text, safe_filename, file_warnings, file_error, file_status = extract_text_from_file(
            uploaded_file,
            max_text_length=MAX_TEXT_LENGTH,
        )
        if file_error:
            return (
                jsonify(
                    {
                        "status": "error" if file_status >= 500 else "empty_input",
                        "error": file_error,
                        "extracted_text": None,
                        "filename": safe_filename,
                    }
                ),
                file_status,
            )

        result, status_code = analyze_multilingual_text(
            raw_text=extracted_text,
            predict_fn=lambda txt: _predict_english_text(txt, min_clean_words=2, min_nnz=2),
            min_word_count=1,
            max_text_length=MAX_TEXT_LENGTH,
            source_lang=selected_lang,
        )
        result["extracted_text"] = extracted_text
        result["filename"] = safe_filename
        result["warnings"] = file_warnings + result.get("warnings", [])

        if status_code != 200:
            return jsonify(result), status_code

        _finalize_prediction_result(result)
        return jsonify(result), 200
    except Exception:
        app.logger.exception("Error while running /analyze-file")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "An unexpected error occurred while analyzing the uploaded file.",
                }
            ),
            500,
        )


@app.route("/history")
@login_required
def history():
    """Display the logged-in user's prediction history, newest first."""
    db = get_db()
    predictions = db.execute(
        """
        SELECT id, text, label, confidence, created_at
        FROM predictions
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (session["user_id"],),
    ).fetchall()

    stats = _get_user_stats(session["user_id"])
    return render_template("history.html", predictions=predictions, stats=stats)


@app.route("/download-report", methods=["POST"])
@login_required
def download_report():
    """Generate and stream a PDF prediction report for the submitted analysis result."""
    try:
        try:
            payload = request.get_json(force=False, silent=False)
        except BadRequest:
            return jsonify({"status": "error", "error": "Invalid JSON payload."}), 400

        if not isinstance(payload, dict):
            return jsonify({"status": "error", "error": "Report payload must be a JSON object."}), 400

        label = str(payload.get("prediction") or payload.get("label") or "").strip()
        raw_text = (
            payload.get("original_text")
            or payload.get("extracted_text")
            or payload.get("text")
            or ""
        )
        if label not in ("Real", "Fake") or not str(raw_text).strip():
            return jsonify({"status": "error", "error": "Valid prediction data is required to generate a PDF report."}), 400

        pdf_bytes = generate_prediction_report_pdf(payload)
        filename_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="truthcheck-report-{filename_stamp}.pdf"',
                "Cache-Control": "no-store",
            },
        )
    except Exception:
        app.logger.exception("Error while generating PDF report")
        return jsonify({"status": "error", "error": "Could not generate the PDF report right now."}), 500


@app.route("/history/delete/<int:prediction_id>", methods=["POST"])
@login_required
def delete_prediction(prediction_id):
    """Delete a prediction record only if it belongs to the logged-in user."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM predictions WHERE id = ? AND user_id = ?",
        (prediction_id, session["user_id"]),
    )
    db.commit()

    if cursor.rowcount == 0:
        flash("Record not found or you do not have permission to delete it.", "error")
    else:
        flash("Prediction deleted from your history.", "info")

    return redirect(url_for("history"))


@app.errorhandler(404)
def page_not_found(error):
    """Render a custom 404 page (or JSON error for API calls)."""
    if request.path in API_JSON_ROUTES or request.is_json:
        return jsonify({"status": "error", "error": "Endpoint not found."}), 404
    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_server_error(error):
    """Render a custom 500 page (or JSON error for API calls)."""
    if request.path in API_JSON_ROUTES or request.is_json:
        return jsonify({"status": "error", "error": "Internal server error."}), 500
    return render_template("500.html"), 500


if __name__ == "__main__":
    init_db()
    # Debug mode is OFF by default for safety. Set FLASK_DEBUG=1 for local development.
    debug_mode = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
    app.run(debug=debug_mode)

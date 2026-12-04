"""
TruthCheck – Fake News Detector
Main Flask web application: authentication, ML inference, and prediction history.
"""

from datetime import datetime, timedelta, timezone
from functools import wraps
import os
import re
import secrets
import sqlite3
from authlib.integrations.base_client.errors import OAuthError
from authlib.integrations.flask_client import OAuth
from dotenv import load_dotenv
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

from services.email_service import (
    EmailDeliveryError,
    generate_otp,
    send_verification_otp_email,
    validate_email_address,
)

from services.file_service import extract_text_from_file
from services.multilingual import MAX_TEXT_LENGTH, analyze_multilingual_text
from services.ocr_service import extract_text_from_image
from services.report_service import generate_prediction_report_pdf
from services.url_service import fetch_article_with_source
from utils import clean_text

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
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

EMAIL_REGEX = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$"
)
NAME_REGEX = re.compile(r"^[^\W\d_]+(?:[ .'-]+[^\W\d_]+)*\.?$", re.UNICODE)
PASSWORD_SPECIAL_REGEX = re.compile(r"[^A-Za-z0-9\s]")
MIN_WORD_COUNT = 20

OTP_EXPIRY_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN_SECONDS = 60
OTP_RATE_WINDOW_SECONDS = 1800
OTP_MAX_RESENDS_PER_WINDOW = 5

app = Flask(__name__)

# Load secret key from environment variable; fall back to a local dev key if unset.
app.secret_key = os.environ.get("SECRET_KEY", "truthcheck-dev-secret-key")
app.config["DATABASE"] = DATABASE_PATH
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["GOOGLE_CLIENT_ID"] = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
app.config["GOOGLE_CLIENT_SECRET"] = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
app.config["MAIL_SERVER"] = (os.environ.get("MAIL_SERVER") or os.environ.get("SMTP_HOST") or "").strip()
app.config["MAIL_PORT"] = os.environ.get("MAIL_PORT", "587").strip()
app.config["MAIL_USE_TLS"] = os.environ.get("MAIL_USE_TLS", "true").strip()
app.config["MAIL_USE_SSL"] = os.environ.get("MAIL_USE_SSL", "false").strip()
app.config["MAIL_USERNAME"] = (os.environ.get("MAIL_USERNAME") or os.environ.get("SMTP_USERNAME") or "").strip()
app.config["MAIL_PASSWORD"] = os.environ.get("MAIL_PASSWORD") or os.environ.get("SMTP_PASSWORD") or ""
app.config["MAIL_FROM"] = (os.environ.get("MAIL_FROM") or app.config["MAIL_USERNAME"]).strip()
app.json.ensure_ascii = False

GOOGLE_DISCOVERY_URL = "https://accounts.google.com/.well-known/openid-configuration"
oauth = OAuth(app)
google_oauth = oauth.register(
    name="google",
    server_metadata_url=GOOGLE_DISCOVERY_URL,
    client_kwargs={"scope": "openid email profile"},
)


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
    """Create and safely migrate SQLite tables without deleting existing users or history."""
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            is_verified INTEGER NOT NULL DEFAULT 0,
            verified_at TIMESTAMP DEFAULT NULL,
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

        CREATE TABLE IF NOT EXISTS email_verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL UNIQUE,
            otp_hash TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            resend_count INTEGER NOT NULL DEFAULT 0,
            last_sent_at TEXT NOT NULL,
            window_started_at TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );
        """
    )

    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()
    }
    if "is_verified" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN is_verified INTEGER NOT NULL DEFAULT 0")
    if "verified_at" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN verified_at TIMESTAMP DEFAULT NULL")

    conn.commit()
    conn.close()


API_JSON_ROUTES = ("/predict", "/analyze-image", "/analyze-url", "/analyze-file", "/download-report")


def login_required(view):
    """Decorator that restricts access to logged-in, verified users."""
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        user_id = session.get("user_id")
        if not user_id:
            if request.path in API_JSON_ROUTES or request.is_json:
                return jsonify({"status": "error", "error": "Please log in to analyze news."}), 401
            flash("Please log in to access this page.", "error")
            return redirect(url_for("login"))

        db = get_db()
        user = db.execute("SELECT is_verified FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None or not user["is_verified"]:
            session.clear()
            if request.path in API_JSON_ROUTES or request.is_json:
                return jsonify({"status": "error", "error": "Please verify your email address before analyzing news."}), 401
            flash("Please verify your email address before accessing this page.", "error")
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


def _is_valid_email(email):
    """Return True when `email` passes structural, TLD, and typo-domain validation."""
    _, is_valid, _ = validate_email_address(email)
    return is_valid


def _utcnow():
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def _parse_utc_iso(value):
    """Parse an ISO-8601 UTC timestamp string safely."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _upsert_verification_otp(db, user_id, otp, now_utc, resend_count=0, window_started_at=None):
    """Store a salted hash of the verification OTP without storing plaintext OTPs."""
    otp_hash = generate_password_hash(otp)
    expires_at = (now_utc + timedelta(minutes=OTP_EXPIRY_MINUTES)).isoformat()
    sent_iso = now_utc.isoformat()
    window_iso = (window_started_at or now_utc).isoformat()
    db.execute(
        """
        INSERT INTO email_verifications (
            user_id, otp_hash, expires_at, attempts, resend_count, last_sent_at, window_started_at
        )
        VALUES (?, ?, ?, 0, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            otp_hash = excluded.otp_hash,
            expires_at = excluded.expires_at,
            attempts = 0,
            resend_count = excluded.resend_count,
            last_sent_at = excluded.last_sent_at,
            window_started_at = excluded.window_started_at
        """,
        (user_id, otp_hash, expires_at, resend_count, sent_iso, window_iso),
    )


def _is_valid_full_name(name):
    """Return True when `name` is non-empty, 2-100 chars, and contains valid name characters."""
    return bool(name and 2 <= len(name) <= 100 and NAME_REGEX.match(name))


def _validate_password_strength(password):
    """Validate password complexity and return (is_valid, error_message)."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(ch.isupper() for ch in password):
        return False, "Password must include at least one uppercase letter (A-Z)."
    if not any(ch.islower() for ch in password):
        return False, "Password must include at least one lowercase letter (a-z)."
    if not any(ch.isdigit() for ch in password):
        return False, "Password must include at least one number (0-9)."
    if not PASSWORD_SPECIAL_REGEX.search(password):
        return False, "Password must include at least one special character (such as @, #, $, !)."
    return True, None


@app.route("/register", methods=["GET", "POST"])
def register():
    """Handle user registration, email OTP creation, and verification dispatch."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    error = None
    field_errors = {}
    name = ""
    email = ""

    if request.method == "POST":
        name = " ".join(request.form.get("name", "").split())
        email, email_valid, email_error = validate_email_address(request.form.get("email", ""))
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name:
            field_errors["name"] = "Full name is required."
        elif not _is_valid_full_name(name):
            field_errors["name"] = "Please enter a valid full name using letters only (2-100 characters)."

        if not email_valid:
            field_errors["email"] = email_error

        pw_valid, pw_error = _validate_password_strength(password)
        if not pw_valid:
            field_errors["password"] = pw_error

        if not confirm_password:
            field_errors["confirm_password"] = "Please confirm your password."
        elif password != confirm_password:
            field_errors["confirm_password"] = "Passwords do not match."

        if field_errors:
            error = next(iter(field_errors.values()))
        else:
            db = get_db()
            try:
                existing_user = db.execute(
                    "SELECT id FROM users WHERE email = ?",
                    (email,),
                ).fetchone()

                if existing_user is not None:
                    error = "An account with this email already exists."
                    field_errors["email"] = error
                else:
                    password_hash = generate_password_hash(password)
                    cursor = db.execute(
                        "INSERT INTO users (name, email, password_hash, is_verified) VALUES (?, ?, ?, 0)",
                        (name, email, password_hash),
                    )
                    user_id = cursor.lastrowid
                    otp = generate_otp()
                    _upsert_verification_otp(db, user_id, otp, _utcnow())
                    send_verification_otp_email(
                        recipient_email=email,
                        recipient_name=name,
                        otp=otp,
                        expires_minutes=OTP_EXPIRY_MINUTES,
                        config=app.config,
                    )
                    db.commit()
                    session["pending_verification_email"] = email
                    flash(
                        "Registration successful. Please verify your email address with the 6-digit code sent to your inbox.",
                        "info",
                    )
                    return redirect(url_for("verify_email"))
            except EmailDeliveryError:
                db.rollback()
                app.logger.warning("Verification email delivery failed during registration")
                error = "Could not send verification email right now. Please verify your email address or try again later."
            except sqlite3.IntegrityError:
                db.rollback()
                error = "An account with this email already exists."
                field_errors["email"] = error
            except sqlite3.Error:
                db.rollback()
                app.logger.exception("Database error during user registration")
                error = "Unable to complete registration right now. Please try again."
            except Exception:
                db.rollback()
                app.logger.exception("Unexpected error during user registration")
                error = "Unable to complete registration right now. Please try again."

    return render_template(
        "register.html",
        error=error,
        field_errors=field_errors,
        name=name,
        email=email,
    )


@app.route("/verify-email", methods=["GET", "POST"])
def verify_email():
    """Verify a user's email address using a time-limited, attempt-limited OTP."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    error = None
    field_errors = {}
    email = session.get("pending_verification_email", "")

    if request.method == "POST":
        email, email_valid, email_error = validate_email_address(request.form.get("email", ""))
        otp = "".join(request.form.get("otp", "").split())

        if not email_valid:
            field_errors["email"] = email_error

        if not otp or len(otp) != 6 or not otp.isdigit():
            field_errors["otp"] = "Please enter the 6-digit verification code."

        if field_errors:
            error = next(iter(field_errors.values()))
        else:
            db = get_db()
            try:
                user = db.execute(
                    "SELECT id, name, email, is_verified FROM users WHERE email = ?",
                    (email,),
                ).fetchone()

                if user is None or user["is_verified"]:
                    error = "Invalid email or verification code."
                else:
                    record = db.execute(
                        "SELECT id, otp_hash, expires_at, attempts FROM email_verifications WHERE user_id = ?",
                        (user["id"],),
                    ).fetchone()
                    if record is None:
                        error = "Invalid email or verification code."
                    elif int(record["attempts"] or 0) >= OTP_MAX_ATTEMPTS:
                        error = "Too many incorrect verification attempts. Please request a new verification code."
                    else:
                        now_utc = _utcnow()
                        expires_at = _parse_utc_iso(record["expires_at"])
                        if now_utc > expires_at:
                            error = "Your verification code has expired. Please request a new verification code."
                        elif not check_password_hash(record["otp_hash"], otp):
                            new_attempts = int(record["attempts"] or 0) + 1
                            db.execute(
                                "UPDATE email_verifications SET attempts = ? WHERE id = ?",
                                (new_attempts, record["id"]),
                            )
                            db.commit()
                            if new_attempts >= OTP_MAX_ATTEMPTS:
                                error = "Too many incorrect verification attempts. Please request a new verification code."
                            else:
                                error = "Invalid email or verification code."
                        else:
                            db.execute(
                                "UPDATE users SET is_verified = 1, verified_at = ? WHERE id = ?",
                                (now_utc.isoformat(), user["id"]),
                            )
                            db.execute(
                                "DELETE FROM email_verifications WHERE user_id = ?",
                                (user["id"],),
                            )
                            db.commit()
                            session.pop("pending_verification_email", None)
                            flash("Email verified successfully. You can now log in.", "success")
                            return redirect(url_for("login"))
            except sqlite3.Error:
                db.rollback()
                app.logger.exception("Database error during email verification")
                error = "Unable to verify your email right now. Please try again."

    return render_template(
        "verify_email.html",
        error=error,
        field_errors=field_errors,
        email=email,
    )


@app.route("/resend-verification", methods=["POST"])
def resend_verification():
    """Resend an email verification OTP with cooldown and window rate limiting."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    email, email_valid, email_error = validate_email_address(request.form.get("email", ""))
    if not email_valid:
        flash(email_error, "error")
        return redirect(url_for("verify_email"))

    neutral_msg = (
        "If an unverified account exists for this email address, "
        "a new verification code has been sent."
    )
    is_pending_session = session.get("pending_verification_email") == email

    db = get_db()
    try:
        user = db.execute(
            "SELECT id, name, email, is_verified FROM users WHERE email = ?",
            (email,),
        ).fetchone()

        if user is None or user["is_verified"]:
            flash(neutral_msg, "info")
            return redirect(url_for("verify_email"))

        now_utc = _utcnow()
        record = db.execute(
            """
            SELECT resend_count, last_sent_at, window_started_at
            FROM email_verifications
            WHERE user_id = ?
            """,
            (user["id"],),
        ).fetchone()

        resend_count = 0
        window_started_at = now_utc

        if record is not None:
            last_sent_at = _parse_utc_iso(record["last_sent_at"])
            if (now_utc - last_sent_at).total_seconds() < OTP_RESEND_COOLDOWN_SECONDS:
                if is_pending_session:
                    flash("Please wait before requesting another verification code.", "error")
                else:
                    flash(neutral_msg, "info")
                return redirect(url_for("verify_email"))

            prev_window_start = _parse_utc_iso(record["window_started_at"])
            prev_resends = int(record["resend_count"] or 0)
            if (now_utc - prev_window_start).total_seconds() < OTP_RATE_WINDOW_SECONDS:
                if prev_resends >= OTP_MAX_RESENDS_PER_WINDOW:
                    if is_pending_session:
                        flash("Too many verification code requests. Please try again later.", "error")
                    else:
                        flash(neutral_msg, "info")
                    return redirect(url_for("verify_email"))
                resend_count = prev_resends + 1
                window_started_at = prev_window_start
            else:
                resend_count = 1
                window_started_at = now_utc
        else:
            resend_count = 1

        otp = generate_otp()
        _upsert_verification_otp(
            db,
            user["id"],
            otp,
            now_utc,
            resend_count=resend_count,
            window_started_at=window_started_at,
        )
        send_verification_otp_email(
            recipient_email=user["email"],
            recipient_name=user["name"],
            otp=otp,
            expires_minutes=OTP_EXPIRY_MINUTES,
            config=app.config,
        )
        db.commit()
        flash(neutral_msg, "info")
    except EmailDeliveryError:
        db.rollback()
        app.logger.warning("Verification email delivery failed during resend")
        flash("Unable to send verification email right now. Please try again later.", "error")
    except sqlite3.Error:
        db.rollback()
        app.logger.exception("Database error during verification resend")
        flash("Unable to process your request right now. Please try again.", "error")

    return redirect(url_for("verify_email"))


def _is_google_oauth_configured():
    """Return True when both Google OAuth client credentials are configured."""
    return bool(
        (app.config.get("GOOGLE_CLIENT_ID") or "").strip()
        and (app.config.get("GOOGLE_CLIENT_SECRET") or "").strip()
    )


def _start_user_session(user):
    """Store authenticated user details in the Flask session."""
    session.clear()
    session["user_id"] = user["id"]
    session["user_name"] = user["name"]


def _get_or_create_google_user(email, name):
    """Return (user_row, is_new_user) for a verified Google account without breaking existing rows."""
    db = get_db()
    now_iso = _utcnow().isoformat()
    existing_user = db.execute(
        "SELECT id, name, email, is_verified FROM users WHERE email = ?",
        (email,),
    ).fetchone()
    if existing_user is not None:
        if not existing_user["is_verified"]:
            db.execute(
                "UPDATE users SET is_verified = 1, verified_at = ? WHERE id = ?",
                (now_iso, existing_user["id"]),
            )
            db.execute(
                "DELETE FROM email_verifications WHERE user_id = ?",
                (existing_user["id"],),
            )
            db.commit()
        return existing_user, False

    random_password_hash = generate_password_hash(secrets.token_urlsafe(32))
    try:
        cursor = db.execute(
            "INSERT INTO users (name, email, password_hash, is_verified, verified_at) VALUES (?, ?, ?, 1, ?)",
            (name, email, random_password_hash, now_iso),
        )
        db.commit()
        created_user = db.execute(
            "SELECT id, name, email FROM users WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return created_user, True
    except sqlite3.IntegrityError:
        existing_user = db.execute(
            "SELECT id, name, email, is_verified FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if existing_user is not None:
            return existing_user, False
        raise


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing verified user and store their session data."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    error = None
    field_errors = {}
    email = ""

    if request.method == "POST":
        email, email_valid, email_error = validate_email_address(request.form.get("email", ""))
        password = request.form.get("password", "")

        if not email:
            field_errors["email"] = "Please enter your email address."
        elif not email_valid:
            field_errors["email"] = email_error

        if not password:
            field_errors["password"] = "Please enter your password."

        if field_errors:
            error = (
                "Please enter both email and password."
                if not email and not password
                else next(iter(field_errors.values()))
            )
        else:
            try:
                db = get_db()
                user = db.execute(
                    "SELECT id, name, email, password_hash, is_verified FROM users WHERE email = ?",
                    (email,),
                ).fetchone()
            except sqlite3.Error:
                app.logger.exception("Database error during user login")
                error = "Unable to sign in right now. Please try again."
            else:
                if user is None or not check_password_hash(user["password_hash"], password):
                    error = "Invalid email or password."
                elif not user["is_verified"]:
                    session["pending_verification_email"] = user["email"]
                    flash(
                        "Your email address is not verified yet. Please enter your verification code or request a new one.",
                        "error",
                    )
                    return redirect(url_for("verify_email"))
                else:
                    _start_user_session(user)
                    flash(f"Welcome back, {user['name']}.", "success")
                    return redirect(url_for("detect"))

    return render_template("login.html", error=error, field_errors=field_errors, email=email)


@app.route("/google/login")
def google_login():
    """Initiate Google OpenID Connect login flow."""
    if session.get("user_id"):
        return redirect(url_for("detect"))

    if not _is_google_oauth_configured():
        flash("Google sign-in is not configured on this server.", "error")
        return redirect(url_for("login"))

    try:
        redirect_uri = url_for("google_callback", _external=True)
        return google_oauth.authorize_redirect(redirect_uri)
    except Exception:
        app.logger.exception("Failed to initiate Google OAuth redirect")
        flash("Unable to connect to Google sign-in right now. Please try again.", "error")
        return redirect(url_for("login"))


@app.route("/google/callback")
def google_callback():
    """Handle Google OIDC callback, verify user identity, and log in or register the user."""
    if not _is_google_oauth_configured():
        flash("Google sign-in is not configured on this server.", "error")
        return redirect(url_for("login"))

    if request.args.get("error"):
        app.logger.warning("Google OAuth returned error parameter: %s", request.args.get("error"))
        flash("Google authentication was canceled or failed. Please try again.", "error")
        return redirect(url_for("login"))

    try:
        token = google_oauth.authorize_access_token()
        userinfo = token.get("userinfo") if isinstance(token, dict) else None
        if not userinfo:
            userinfo = google_oauth.userinfo(token=token)
    except OAuthError as exc:
        app.logger.warning("Google OAuth token/ID verification failed: %s", exc.error)
        flash("Google authentication failed. Please try again.", "error")
        return redirect(url_for("login"))
    except Exception:
        app.logger.exception("Unexpected error during Google OAuth callback")
        flash("Unable to complete Google sign-in right now. Please try again.", "error")
        return redirect(url_for("login"))

    if not isinstance(userinfo, dict):
        flash("Could not retrieve your Google profile information.", "error")
        return redirect(url_for("login"))

    email = str(userinfo.get("email") or "").strip().lower()
    email_verified = userinfo.get("email_verified")
    is_verified = email_verified is True or (
        isinstance(email_verified, str) and email_verified.strip().lower() == "true"
    )

    if not email or len(email) > 120 or not EMAIL_REGEX.match(email) or not is_verified:
        flash("Google sign-in requires a verified email address.", "error")
        return redirect(url_for("login"))

    raw_name = str(
        userinfo.get("name") or userinfo.get("given_name") or email.split("@")[0]
    ).strip()
    name = raw_name[:100] or "Google User"

    try:
        user, is_new_user = _get_or_create_google_user(email=email, name=name)
    except Exception:
        app.logger.exception("Database error while signing in Google user")
        flash("Could not complete Google sign-in right now. Please try again.", "error")
        return redirect(url_for("login"))

    _start_user_session(user)
    greeting = f"Welcome, {user['name']}." if is_new_user else f"Welcome back, {user['name']}."
    flash(greeting, "success")
    return redirect(url_for("detect"))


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

"""
Comprehensive tests for improved email validation, SMTP OTP verification,
rate limiting, legacy DB migration compatibility, Google OAuth compatibility,
and prediction history preservation in TruthCheck AI.
"""

from datetime import datetime, timedelta, timezone
import logging
import os
import sqlite3
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from werkzeug.security import generate_password_hash

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402


@pytest.fixture()
def email_client(monkeypatch):
    """Create a Flask test client backed by an isolated temporary SQLite database."""
    fd, db_path = tempfile.mkstemp(prefix="truthcheck_email_ver_", suffix=".db")
    os.close(fd)

    monkeypatch.setitem(app_module.app.config, "DATABASE", db_path)
    monkeypatch.setitem(app_module.app.config, "TESTING", True)
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_ID", "test-client-id")
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setitem(app_module.app.config, "MAIL_SERVER", "smtp.example.com")
    monkeypatch.setitem(app_module.app.config, "MAIL_PORT", 587)
    monkeypatch.setitem(app_module.app.config, "MAIL_USE_TLS", True)
    monkeypatch.setitem(app_module.app.config, "MAIL_USERNAME", "noreply@example.com")
    monkeypatch.setitem(app_module.app.config, "MAIL_PASSWORD", "test-smtp-password")
    monkeypatch.setitem(app_module.app.config, "MAIL_FROM", "noreply@example.com")

    app_module.init_db()

    with app_module.app.test_client() as client:
        yield client, db_path

    if os.path.exists(db_path):
        os.remove(db_path)


def _register_and_capture_otp(client, email="student@gmail.com", name="Verified Student", password="Password123!"):
    captured = {}

    def _mock_send(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured["otp"] = otp
        captured["email"] = recipient_email

    with patch.object(app_module, "send_verification_otp_email", side_effect=_mock_send):
        resp = client.post(
            "/register",
            data={
                "name": name,
                "email": email,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=False,
        )
    return resp, captured.get("otp")


@pytest.mark.parametrize(
    "bad_email",
    [
        "student@gmail",
        "student@com",
        "studentgmail.com",
        "student@.com",
        "student@gmail..com",
        ".student@gmail.com",
        "hghjghgh@gmail.cm",
        "fakeuser@gmai.cm",
        "fakeuser@gmial.co",
        "fakeuser@gamil.cm",
        "fakeuser@gma1l.com",
        "fakeuser@gmail.in",
        "fakeuser@yaho.cm",
        "fakeuser@hotmai.cm",
        "fakeuser@outlok.cm",
        "fakeuser@iclod.cm",
        "user@gmail.con",
        "user@gmail.cmo",
        "user@gamil.com",
        "user@yahoo.cm",
        "user@outlook.con",
        "user@domain.cmo",
        "user@domain.xyzinvalid",
        "user@gmail.com.cm",
        "user@domain.123",
    ],
)
def test_invalid_email_and_domain_endings_rejected(email_client, bad_email):
    client, db_path = email_client

    with patch.object(app_module, "send_verification_otp_email") as mock_send:
        resp = client.post(
            "/register",
            data={
                "name": "Student User",
                "email": bad_email,
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
        )

    html = resp.data.decode("utf-8")
    assert resp.status_code == 200
    assert "Please enter a valid email address" in html
    mock_send.assert_not_called()

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    assert count == 0


def test_registration_sends_smtp_email_stores_hashed_otp_and_hides_otp(email_client, caplog):
    client, db_path = email_client
    sent_messages = []

    smtp_instance = MagicMock()
    smtp_instance.__enter__.return_value = smtp_instance
    smtp_instance.send_message.side_effect = lambda msg: sent_messages.append(msg)

    with caplog.at_level(logging.DEBUG):
        with patch("services.email_service.smtplib.SMTP", return_value=smtp_instance):
            resp = client.post(
                "/register",
                data={
                    "name": "Alice Tester",
                    "email": "alice.tester@gmail.com",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
                follow_redirects=True,
            )

    assert resp.status_code == 200
    assert b"Verify your email address" in resp.data
    assert len(sent_messages) == 1
    body = sent_messages[0].get_content()
    assert "verification code is:" in body

    # Extract 6-digit OTP from the outgoing email body only to confirm DB/logs never expose it.
    import re

    otp_match = re.search(r"\b(\d{6})\b", body)
    assert otp_match is not None
    otp = otp_match.group(1)

    assert otp.encode("utf-8") not in resp.data
    assert otp not in caplog.text
    assert "test-smtp-password" not in caplog.text

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    user = conn.execute("SELECT id, is_verified FROM users WHERE email = ?", ("alice.tester@gmail.com",)).fetchone()
    ver = conn.execute("SELECT otp_hash FROM email_verifications WHERE user_id = ?", (user["id"],)).fetchone()
    conn.close()

    assert user["is_verified"] == 0
    assert ver is not None
    assert ver["otp_hash"] != otp
    assert ":" in ver["otp_hash"]


def test_smtp_delivery_failure_rolls_back_registration(email_client):
    client, db_path = email_client
    with patch.object(
        app_module,
        "send_verification_otp_email",
        side_effect=app_module.EmailDeliveryError("SMTP unavailable"),
    ):
        resp = client.post(
            "/register",
            data={
                "name": "Rollback User",
                "email": "rollback@gmail.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=True,
        )

    assert resp.status_code == 200
    assert b"Could not send verification email right now" in resp.data
    assert b"Registration successful" not in resp.data
    assert b"test-smtp-password" not in resp.data

    conn = sqlite3.connect(db_path)
    user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    ver_count = conn.execute("SELECT COUNT(*) FROM email_verifications").fetchone()[0]
    conn.close()
    assert user_count == 0
    assert ver_count == 0


def test_real_smtp_authentication_error_blocks_registration_and_protects_routes(email_client):
    import smtplib

    client, db_path = email_client

    with patch(
        "services.email_service.smtplib.SMTP",
        side_effect=smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted"),
    ):
        resp = client.post(
            "/register",
            data={
                "name": "Friend User",
                "email": "friend.real@gmail.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=True,
        )

    assert resp.status_code == 200
    assert b"Could not send verification email right now" in resp.data
    assert b"Registration successful" not in resp.data

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    conn.close()


def test_unverified_user_cannot_access_protected_routes_even_with_session(email_client):
    client, db_path = email_client
    _register_and_capture_otp(client, email="blocked.user@gmail.com")

    conn = sqlite3.connect(db_path)
    uid = conn.execute("SELECT id FROM users WHERE email = ?", ("blocked.user@gmail.com",)).fetchone()[0]
    conn.close()

    with client.session_transaction() as sess:
        sess["user_id"] = uid
        sess["user_name"] = "Blocked User"

    detect_resp = client.get("/detect", follow_redirects=False)
    assert detect_resp.status_code == 302
    assert detect_resp.headers["Location"].endswith("/login")

    history_resp = client.get("/history", follow_redirects=False)
    assert history_resp.status_code == 302
    assert history_resp.headers["Location"].endswith("/login")

    with client.session_transaction() as sess:
        sess["user_id"] = uid
        sess["user_name"] = "Blocked User"

    predict_resp = client.post("/predict", json={"text": "Some sample news article text."})
    assert predict_resp.status_code == 401
    assert b"verify your email" in predict_resp.data


def test_login_before_and_after_successful_email_verification(email_client):
    client, db_path = email_client
    reg_resp, otp = _register_and_capture_otp(client, email="student@gmail.com")
    assert reg_resp.status_code == 302
    assert reg_resp.headers["Location"].endswith("/verify-email")

    # Wrong password on unverified user must not leak verification status
    bad_pw_resp = client.post(
        "/login",
        data={"email": "student@gmail.com", "password": "WrongPassword1!"},
        follow_redirects=True,
    )
    assert b"Invalid email or password." in bad_pw_resp.data
    assert b"not verified yet" not in bad_pw_resp.data

    # Correct password before verification redirects to verification page
    unverified_login = client.post(
        "/login",
        data={"email": "student@gmail.com", "password": "Password123!"},
        follow_redirects=False,
    )
    assert unverified_login.status_code == 302
    assert unverified_login.headers["Location"].endswith("/verify-email")
    with client.session_transaction() as sess:
        assert sess.get("user_id") is None

    # Successful verification
    verify_resp = client.post(
        "/verify-email",
        data={"email": "student@gmail.com", "otp": otp},
        follow_redirects=False,
    )
    assert verify_resp.status_code == 302
    assert verify_resp.headers["Location"].endswith("/login")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    user = conn.execute("SELECT id, is_verified, verified_at FROM users WHERE email = ?", ("student@gmail.com",)).fetchone()
    pending = conn.execute("SELECT COUNT(*) FROM email_verifications WHERE user_id = ?", (user["id"],)).fetchone()[0]
    conn.close()
    assert user["is_verified"] == 1
    assert user["verified_at"] is not None
    assert pending == 0

    # Login after verification succeeds
    verified_login = client.post(
        "/login",
        data={"email": "student@gmail.com", "password": "Password123!"},
        follow_redirects=False,
    )
    assert verified_login.status_code == 302
    assert verified_login.headers["Location"].endswith("/detect")


def test_incorrect_otp_and_attempt_limit(email_client):
    client, db_path = email_client
    _, real_otp = _register_and_capture_otp(client, email="attempts@gmail.com")
    wrong_otp = "000000" if real_otp != "000000" else "999999"

    for attempt in range(app_module.OTP_MAX_ATTEMPTS):
        resp = client.post(
            "/verify-email",
            data={"email": "attempts@gmail.com", "otp": wrong_otp},
        )
        assert resp.status_code == 200
        if attempt < app_module.OTP_MAX_ATTEMPTS - 1:
            assert b"Invalid email or verification code." in resp.data
        else:
            assert b"Too many incorrect verification attempts." in resp.data

    # Even the real OTP is now blocked until user requests a fresh OTP
    locked_resp = client.post(
        "/verify-email",
        data={"email": "attempts@gmail.com", "otp": real_otp},
    )
    assert b"Too many incorrect verification attempts." in locked_resp.data

    conn = sqlite3.connect(db_path)
    is_verified = conn.execute("SELECT is_verified FROM users WHERE email = ?", ("attempts@gmail.com",)).fetchone()[0]
    conn.close()
    assert is_verified == 0


def test_expired_otp_rejected(email_client):
    client, db_path = email_client
    _, otp = _register_and_capture_otp(client, email="expired@gmail.com")

    expired_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE email_verifications SET expires_at = ?", (expired_ts,))
    conn.commit()
    conn.close()

    resp = client.post(
        "/verify-email",
        data={"email": "expired@gmail.com", "otp": otp},
    )
    assert resp.status_code == 200
    assert b"Your verification code has expired." in resp.data


def test_repeated_otp_resend_rate_limited_and_neutral_for_unknown_email(email_client):
    client, db_path = email_client
    _register_and_capture_otp(client, email="ratelimit@gmail.com")

    # Immediate resend within 60s cooldown must be blocked
    with patch.object(app_module, "send_verification_otp_email") as mock_send:
        cooldown_resp = client.post(
            "/resend-verification",
            data={"email": "ratelimit@gmail.com"},
            follow_redirects=True,
        )
    mock_send.assert_not_called()
    assert b"Please wait before requesting another verification code." in cooldown_resp.data

    # Simulate cooldown elapsed multiple times up to window cap
    conn = sqlite3.connect(db_path)
    old_sent = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    conn.execute(
        "UPDATE email_verifications SET last_sent_at = ?, resend_count = ?",
        (old_sent, app_module.OTP_MAX_RESENDS_PER_WINDOW),
    )
    conn.commit()
    conn.close()

    with patch.object(app_module, "send_verification_otp_email") as mock_send:
        window_resp = client.post(
            "/resend-verification",
            data={"email": "ratelimit@gmail.com"},
            follow_redirects=True,
        )
    mock_send.assert_not_called()
    assert b"Too many verification code requests." in window_resp.data

    # Unknown email must get the same neutral response without disclosing non-existence
    with patch.object(app_module, "send_verification_otp_email") as mock_send:
        unknown_resp = client.post(
            "/resend-verification",
            data={"email": "unknown.person@gmail.com"},
            follow_redirects=True,
        )
    mock_send.assert_not_called()
    assert b"If an unverified account exists for this email address" in unknown_resp.data


def test_legacy_database_migration_preserves_users_history_and_blocks_typo_accounts(monkeypatch):
    fd, legacy_db = tempfile.mkstemp(prefix="truthcheck_legacy_mig_", suffix=".db")
    os.close(fd)

    try:
        # Build a pre-verification schema database with existing users and prediction history
        conn = sqlite3.connect(legacy_db)
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE predictions (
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
        cur1 = conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            ("Legacy Valid", "legacy.valid@gmail.com", generate_password_hash("legacyPass1")),
        )
        valid_uid = cur1.lastrowid
        cur2 = conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            ("Typo Account", "hghjghgh@gmail.cm", generate_password_hash("legacyPass1")),
        )
        typo_uid = cur2.lastrowid
        conn.execute(
            "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
            (valid_uid, "Legacy user saved news check.", "Real", 91.5),
        )
        conn.execute(
            "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
            (typo_uid, "Typo account saved news check.", "Fake", 84.0),
        )
        conn.commit()
        conn.close()

        monkeypatch.setitem(app_module.app.config, "DATABASE", legacy_db)
        monkeypatch.setitem(app_module.app.config, "TESTING", True)

        # Safe migration adds columns without deleting users or auto-verifying them
        app_module.init_db()

        conn = sqlite3.connect(legacy_db)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT id, email, is_verified FROM users ORDER BY id").fetchall()
        pred_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()

        assert len(rows) == 2
        assert all(r["is_verified"] == 0 for r in rows)
        assert pred_count == 2

        with app_module.app.test_client() as client:
            # Typo legacy account cannot log in
            typo_login = client.post(
                "/login",
                data={"email": "hghjghgh@gmail.cm", "password": "legacyPass1"},
            )
            assert b"Please enter a valid email address" in typo_login.data

            # Legitimate legacy account is prompted to verify first
            unverified_login = client.post(
                "/login",
                data={"email": "legacy.valid@gmail.com", "password": "legacyPass1"},
                follow_redirects=False,
            )
            assert unverified_login.status_code == 302
            assert unverified_login.headers["Location"].endswith("/verify-email")

            # Legacy account requests OTP via resend, verifies, and logs in with existing password & history intact
            captured = {}

            def _capture_resend(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
                captured["otp"] = otp

            with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_resend):
                client.post(
                    "/resend-verification",
                    data={"email": "legacy.valid@gmail.com"},
                    follow_redirects=True,
                )

            verify_resp = client.post(
                "/verify-email",
                data={"email": "legacy.valid@gmail.com", "otp": captured["otp"]},
                follow_redirects=False,
            )
            assert verify_resp.status_code == 302
            assert verify_resp.headers["Location"].endswith("/login")

            login_resp = client.post(
                "/login",
                data={"email": "legacy.valid@gmail.com", "password": "legacyPass1"},
                follow_redirects=False,
            )
            assert login_resp.status_code == 302
            assert login_resp.headers["Location"].endswith("/detect")

            history_resp = client.get("/history")
            assert history_resp.status_code == 200
            assert b"Legacy user saved news check." in history_resp.data
    finally:
        if os.path.exists(legacy_db):
            os.remove(legacy_db)


def test_google_oauth_verifies_existing_unverified_account_and_preserves_history(email_client):
    client, db_path = email_client
    _register_and_capture_otp(client, email="oauth.user@gmail.com", name="Local Name")

    conn = sqlite3.connect(db_path)
    uid = conn.execute("SELECT id FROM users WHERE email = ?", ("oauth.user@gmail.com",)).fetchone()[0]
    conn.execute(
        "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
        (uid, "Prior prediction before Google sign-in.", "Real", 88.0),
    )
    conn.commit()
    conn.close()

    mock_token = {
        "userinfo": {
            "email": "oauth.user@gmail.com",
            "email_verified": True,
            "name": "Google Name",
        }
    }
    with patch.object(app_module.google_oauth, "authorize_access_token", return_value=mock_token):
        resp = client.get("/google/callback", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/detect")

    conn = sqlite3.connect(db_path)
    is_verified = conn.execute("SELECT is_verified FROM users WHERE id = ?", (uid,)).fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM email_verifications WHERE user_id = ?", (uid,)).fetchone()[0]
    conn.close()
    assert is_verified == 1
    assert pending == 0

    history_resp = client.get("/history")
    assert history_resp.status_code == 200
    assert b"Prior prediction before Google sign-in." in history_resp.data

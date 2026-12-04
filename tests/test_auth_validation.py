"""
Tests for improved Login and Register UI/UX and server-side validation in TruthCheck AI.
Covers empty login, valid login, email format checks, password complexity rules,
confirm-password matching, full name validation/trimming, duplicate email rejection,
and preservation of existing users + prediction history.
"""

import os
import re
import sqlite3
import sys
import tempfile
from unittest.mock import patch

import pytest
from werkzeug.security import generate_password_hash

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402


@pytest.fixture()
def auth_client(monkeypatch):
    """Create a Flask test client backed by an isolated temporary SQLite database."""
    fd, db_path = tempfile.mkstemp(prefix="truthcheck_auth_test_", suffix=".db")
    os.close(fd)

    monkeypatch.setitem(app_module.app.config, "DATABASE", db_path)
    monkeypatch.setitem(app_module.app.config, "TESTING", True)

    app_module.init_db()

    with app_module.app.test_client() as client:
        yield client, db_path

    if os.path.exists(db_path):
        os.remove(db_path)


def _user_count(db_path):
    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    return count


def test_login_page_empty_defaults_placeholders_and_google_button(auth_client):
    client, _ = auth_client
    resp = client.get("/login")
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert 'placeholder="Enter your email address"' in html
    assert 'placeholder="Enter your password"' in html
    assert 'id="loginForm"' in html and 'autocomplete="off"' in html
    assert re.search(r'id="email"[^>]*value=""', html)
    assert re.search(r'id="email"[^>]*autocomplete="off"', html)
    assert re.search(r'id="password"[^>]*value=""', html)
    assert re.search(r'id="password"[^>]*autocomplete="new-password"', html)
    assert 'data-target="password"' in html
    assert "/google/login" in html
    assert "Continue with Google" in html


def test_register_page_renders_icons_requirements_and_toggles(auth_client):
    client, _ = auth_client
    resp = client.get("/register")
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert "Full Name" in html
    assert "Email Address" in html
    assert "Confirm Password" in html
    assert "Password must contain:" in html
    assert "At least 8 characters" in html
    assert "One uppercase letter (A-Z)" in html
    assert "One lowercase letter (a-z)" in html
    assert "One number (0-9)" in html
    assert "One special character (@, #, $, !)" in html
    assert 'data-target="password"' in html
    assert 'data-target="confirm_password"' in html
    assert "/google/login" in html


def test_empty_login_form_rejected(auth_client):
    client, _ = auth_client
    resp = client.post("/login", data={"email": "", "password": ""})
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert "Please enter both email and password." in html
    with client.session_transaction() as sess:
        assert sess.get("user_id") is None


@pytest.mark.parametrize(
    "bad_email",
    [
        "student@gmail",
        "student@com",
        "studentgmail.com",
        "student@.com",
        "student@gmail..com",
        ".student@gmail.com",
    ],
)
def test_invalid_email_rejected_on_registration(auth_client, bad_email):
    client, db_path = auth_client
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
    assert "Please enter a valid email address." in html
    assert 'value="Student User"' in html
    assert _user_count(db_path) == 0


@pytest.mark.parametrize(
    "valid_email",
    ["student@gmail.com", "user123@yahoo.com"],
)
def test_valid_emails_register_and_login(auth_client, valid_email):
    client, db_path = auth_client
    captured_otp = {}

    def _capture_otp(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured_otp["code"] = otp

    with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_otp):
        reg_resp = client.post(
            "/register",
            data={
                "name": "  Valid   Student  ",
                "email": f"  {valid_email}  ",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=False,
        )
    assert reg_resp.status_code == 302
    assert reg_resp.headers["Location"].endswith("/verify-email")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    user = conn.execute("SELECT name, email, is_verified FROM users WHERE email = ?", (valid_email,)).fetchone()
    conn.close()
    assert user is not None
    assert user["name"] == "Valid Student"
    assert user["is_verified"] == 0

    verify_resp = client.post(
        "/verify-email",
        data={"email": valid_email, "otp": captured_otp["code"]},
        follow_redirects=False,
    )
    assert verify_resp.status_code == 302
    assert verify_resp.headers["Location"].endswith("/login")

    login_resp = client.post(
        "/login",
        data={"email": valid_email, "password": "Password123!"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302
    assert login_resp.headers["Location"].endswith("/detect")


@pytest.mark.parametrize(
    ("weak_password", "expected_fragment"),
    [
        ("Pass1!", "at least 8 characters"),
        ("Password123", "special character"),
        ("Password!!", "number"),
        ("password123!", "uppercase letter"),
        ("PASSWORD123!", "lowercase letter"),
    ],
)
def test_weak_passwords_rejected_on_registration(auth_client, weak_password, expected_fragment):
    client, db_path = auth_client
    resp = client.post(
        "/register",
        data={
            "name": "Student User",
            "email": "student@gmail.com",
            "password": weak_password,
            "confirm_password": weak_password,
        },
    )
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert expected_fragment in html
    assert 'value="Student User"' in html
    assert 'value="student@gmail.com"' in html
    assert _user_count(db_path) == 0


def test_mismatched_confirm_password_rejected(auth_client):
    client, db_path = auth_client
    resp = client.post(
        "/register",
        data={
            "name": "Student User",
            "email": "student@gmail.com",
            "password": "Password123!",
            "confirm_password": "Password123@",
        },
    )
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert "Passwords do not match." in html
    assert _user_count(db_path) == 0


@pytest.mark.parametrize(
    "invalid_name",
    ["", "   ", "12345", "!@#$%", "123 @#", "User123"],
)
def test_empty_or_invalid_full_name_rejected(auth_client, invalid_name):
    client, db_path = auth_client
    resp = client.post(
        "/register",
        data={
            "name": invalid_name,
            "email": "student@gmail.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
        },
    )
    html = resp.data.decode("utf-8")

    assert resp.status_code == 200
    assert ("Full name is required." in html) or ("valid full name" in html)
    assert _user_count(db_path) == 0


def test_duplicate_email_registration_rejected(auth_client):
    client, db_path = auth_client
    payload = {
        "name": "First Student",
        "email": "student@gmail.com",
        "password": "Password123!",
        "confirm_password": "Password123!",
    }
    with patch.object(app_module, "send_verification_otp_email"):
        first = client.post("/register", data=payload, follow_redirects=False)
    assert first.status_code == 302

    second = client.post(
        "/register",
        data={
            "name": "Second Student",
            "email": "STUDENT@gmail.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
        },
    )
    html = second.data.decode("utf-8")

    assert second.status_code == 200
    assert "An account with this email already exists." in html
    assert _user_count(db_path) == 1


def test_existing_user_login_and_prediction_history_preserved(auth_client):
    client, db_path = auth_client

    conn = sqlite3.connect(db_path)
    cursor = conn.execute(
        "INSERT INTO users (name, email, password_hash, is_verified) VALUES (?, ?, ?, 1)",
        ("Legacy User", "legacy@example.com", generate_password_hash("legacy1")),
    )
    user_id = cursor.lastrowid
    conn.execute(
        "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
        (user_id, "Historic verified article text.", "Real", 94.25),
    )
    conn.commit()
    conn.close()

    login_resp = client.post(
        "/login",
        data={"email": "legacy@example.com", "password": "legacy1"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302
    assert login_resp.headers["Location"].endswith("/detect")

    history_resp = client.get("/history")
    assert history_resp.status_code == 200
    assert b"Historic verified article text." in history_resp.data

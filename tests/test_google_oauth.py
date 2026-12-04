"""
Tests for Google OpenID Connect OAuth integration in app.py.
Uses an isolated temporary SQLite database and mocked Authlib OIDC responses.
"""

import os
import sqlite3
import sys
import tempfile
from unittest.mock import patch

from authlib.integrations.base_client.errors import OAuthError
from flask import redirect
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    """Create a Flask test client backed by an isolated temporary SQLite database."""
    fd, db_path = tempfile.mkstemp(prefix="truthcheck_oauth_test_", suffix=".db")
    os.close(fd)

    monkeypatch.setitem(app_module.app.config, "DATABASE", db_path)
    monkeypatch.setitem(app_module.app.config, "TESTING", True)
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_ID", "test-client-id")
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_SECRET", "test-client-secret")

    app_module.init_db()

    with app_module.app.test_client() as test_client:
        yield test_client, db_path

    if os.path.exists(db_path):
        os.remove(db_path)


def test_auth_pages_render_google_login_button(client):
    test_client, _ = client
    for route in ("/login", "/register"):
        resp = test_client.get(route)
        assert resp.status_code == 200
        assert b"/google/login" in resp.data
        assert b"Continue with Google" in resp.data


def test_google_login_when_unconfigured_redirects_with_error(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_ID", "")
    monkeypatch.setitem(app_module.app.config, "GOOGLE_CLIENT_SECRET", "")

    resp = test_client.get("/google/login", follow_redirects=True)
    assert resp.status_code == 200
    assert b"Google sign-in is not configured on this server." in resp.data


def test_google_login_initiates_authorize_redirect(client):
    test_client, _ = client
    with patch.object(
        app_module.google_oauth,
        "authorize_redirect",
        return_value=redirect("https://accounts.google.com/o/oauth2/v2/auth?mock=1"),
    ) as mock_redirect:
        resp = test_client.get("/google/login")

    assert resp.status_code == 302
    assert "accounts.google.com" in resp.headers["Location"]
    mock_redirect.assert_called_once()
    callback_arg = mock_redirect.call_args[0][0]
    assert callback_arg.endswith("/google/callback")


def test_google_callback_creates_new_user_and_logs_in(client):
    test_client, db_path = client
    mock_token = {
        "access_token": "mock-access-token",
        "userinfo": {
            "sub": "1234567890",
            "email": "New.Google.User@Example.com",
            "email_verified": True,
            "name": "Google Tester",
        },
    }

    with patch.object(app_module.google_oauth, "authorize_access_token", return_value=mock_token):
        resp = test_client.get("/google/callback", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/detect")

    with test_client.session_transaction() as sess:
        assert sess.get("user_id") is not None
        assert sess.get("user_name") == "Google Tester"

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT id, name, email, password_hash FROM users WHERE email = ?",
        ("new.google.user@example.com",),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row["name"] == "Google Tester"
    assert row["password_hash"]
    assert ":" in row["password_hash"]


def test_google_callback_logs_into_existing_user_preserving_history(client):
    test_client, db_path = client

    with patch.object(app_module, "send_verification_otp_email"):
        reg_resp = test_client.post(
            "/register",
            data={
                "name": "Existing User",
                "email": "existing@example.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=False,
        )
    assert reg_resp.status_code == 302

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    existing = conn.execute(
        "SELECT id, name FROM users WHERE email = ?",
        ("existing@example.com",),
    ).fetchone()
    conn.execute(
        "INSERT INTO predictions (user_id, text, label, confidence) VALUES (?, ?, ?, ?)",
        (existing["id"], "Sample prior article", "Real", 92.5),
    )
    conn.commit()
    conn.close()

    mock_token = {
        "userinfo": {
            "email": "EXISTING@example.com",
            "email_verified": True,
            "name": "Different Google Name",
        }
    }

    with patch.object(app_module.google_oauth, "authorize_access_token", return_value=mock_token):
        resp = test_client.get("/google/callback", follow_redirects=False)

    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/detect")

    with test_client.session_transaction() as sess:
        assert sess.get("user_id") == existing["id"]
        assert sess.get("user_name") == "Existing User"

    history_resp = test_client.get("/history")
    assert history_resp.status_code == 200
    assert b"Sample prior article" in history_resp.data


def test_google_callback_rejects_unverified_email(client):
    test_client, db_path = client
    mock_token = {
        "userinfo": {
            "email": "unverified@example.com",
            "email_verified": False,
            "name": "Unverified",
        }
    }

    with patch.object(app_module.google_oauth, "authorize_access_token", return_value=mock_token):
        resp = test_client.get("/google/callback", follow_redirects=True)

    assert resp.status_code == 200
    assert b"verified email address" in resp.data

    with test_client.session_transaction() as sess:
        assert sess.get("user_id") is None

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    assert count == 0


def test_google_callback_handles_oauth_error_and_cancel(client):
    test_client, _ = client

    cancel_resp = test_client.get("/google/callback?error=access_denied", follow_redirects=True)
    assert cancel_resp.status_code == 200
    assert b"canceled or failed" in cancel_resp.data
    assert b"test-client-secret" not in cancel_resp.data

    with patch.object(
        app_module.google_oauth,
        "authorize_access_token",
        side_effect=OAuthError(error="invalid_grant", description="secret detail"),
    ):
        err_resp = test_client.get("/google/callback?code=bad", follow_redirects=True)

    assert err_resp.status_code == 200
    assert b"Google authentication failed" in err_resp.data
    assert b"test-client-secret" not in err_resp.data
    with test_client.session_transaction() as sess:
        assert sess.get("user_id") is None


def test_standard_email_password_login_preserved(client):
    test_client, _ = client
    captured_otp = {}

    def _capture_otp(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured_otp["code"] = otp

    with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_otp):
        test_client.post(
            "/register",
            data={
                "name": "Classic User",
                "email": "classic@example.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
        )
    test_client.post(
        "/verify-email",
        data={"email": "classic@example.com", "otp": captured_otp["code"]},
    )
    login_resp = test_client.post(
        "/login",
        data={"email": "classic@example.com", "password": "Password123!"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302
    assert login_resp.headers["Location"].endswith("/detect")

    with test_client.session_transaction() as sess:
        assert sess.get("user_id") is not None
        assert sess.get("user_name") == "Classic User"

"""
Verification suite for the 4 newly added TruthCheck features:
1. Automatic Language Detection (English, Kannada, Hindi, uncertain fallback)
2. URL Source Information (valid URL source/domain extraction, invalid URLs, text-only unavailable)
3. News Statistics Dashboard (increment once per REAL/FAKE prediction, ignore failures, persist across reloads)
4. PDF Prediction Report Download (valid PDF bytes containing actual prediction details & disclaimer)
"""

import io
import os
import sys
import tempfile
from unittest.mock import patch

from pypdf import PdfReader
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402
from services import multilingual, url_service  # noqa: E402


@pytest.fixture()
def isolated_client():
    """Fresh SQLite database and logged-in client per test module run."""
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db = app_module.app.config["DATABASE"]
    app_module.app.config["DATABASE"] = tmp_db
    app_module.init_db()

    client = app_module.app.test_client()
    captured_otp = {}

    def _capture_otp(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured_otp["code"] = otp

    with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_otp):
        r_reg = client.post(
            "/register",
            data={
                "name": "Feature Tester",
                "email": "features@example.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=True,
        )
    assert r_reg.status_code == 200
    r_ver = client.post(
        "/verify-email",
        data={"email": "features@example.com", "otp": captured_otp["code"]},
        follow_redirects=True,
    )
    assert r_ver.status_code == 200
    r_log = client.post(
        "/login",
        data={"email": "features@example.com", "password": "Password123!"},
        follow_redirects=True,
    )
    assert r_log.status_code == 200

    try:
        yield client
    finally:
        app_module.app.config["DATABASE"] = orig_db
        if os.path.exists(tmp_db):
            os.remove(tmp_db)


def test_language_detection_english_kannada_hindi_and_unknown():
    en_code, en_name, _, _ = multilingual.detect_language_with_fallback(
        "Parliament approved the national education budget after detailed committee hearings on Tuesday."
    )
    assert en_code == "en" and en_name == "English"

    kn_code, kn_name, _, _ = multilingual.detect_language_with_fallback(
        "ಸರ್ಕಾರವು ಇಂದು ಹೊಸ ರಾಷ್ಟ್ರೀಯ ಶಿಕ್ಷಣ ನೀತಿಯನ್ನು ಪ್ರಕಟಿಸಿದೆ ಮತ್ತು ಅನುದಾನ ಹಂಚಿಕೆಗೆ ಅನುಮೋದನೆ ನೀಡಿದೆ."
    )
    assert kn_code == "kn" and kn_name == "Kannada"

    hi_code, hi_name, _, _ = multilingual.detect_language_with_fallback(
        "सरकार ने आज नई राष्ट्रीय शिक्षा नीति की घोषणा की है और बजट को मंजूरी दी है।"
    )
    assert hi_code == "hi" and hi_name == "Hindi"

    unk_code, unk_name, _, _ = multilingual.detect_language_with_fallback("12345 !!! $$$")
    assert unk_code == "unknown" and unk_name == "Language not detected"


def test_source_metadata_extraction_no_guessing():
    html_with_og = """
    <html>
      <head>
        <meta property="og:site_name" content="BBC News">
        <title>Committee report released - BBC News</title>
      </head>
      <body><article><p>Test body content here.</p></article></body>
    </html>
    """
    meta = url_service.extract_source_metadata("https://www.bbc.com/news/world-12345", html_with_og)
    assert meta["available"] is True
    assert meta["name"] == "BBC News"
    assert meta["domain"] == "bbc.com"

    html_without_site_name = "<html><head><title>Some Article</title></head><body><p>Body</p></body></html>"
    meta_no_name = url_service.extract_source_metadata("https://example.org/story", html_without_site_name)
    assert meta_no_name["available"] is True
    assert meta_no_name["name"] is None
    assert meta_no_name["domain"] == "example.org"


def test_end_to_end_four_features(isolated_client, monkeypatch):
    client = isolated_client

    # Initial stats must be zero before any prediction
    detect_html = client.get("/detect").get_data(as_text=True)
    assert 'id="statTotal">0<' in detect_html
    assert 'id="statReal">0<' in detect_html
    assert 'id="statFake">0<' in detect_html
    assert "downloadReportBtn" in detect_html

    # Failed submissions must NOT increment statistics
    r_empty = client.post("/predict", json={"text": ""})
    assert r_empty.status_code == 400
    r_short = client.post("/predict", json={"text": "Too short headline."})
    assert r_short.status_code == 400
    r_bad_url = client.post("/analyze-url", json={"url": "not-a-valid-url"})
    assert r_bad_url.status_code == 400
    r_local_url = client.post("/analyze-url", json={"url": "http://127.0.0.1:5000"})
    assert r_local_url.status_code == 400

    # Plain text English REAL news -> checks language, unavailable source, and stats=1
    real_text = (
        "The Ministry of Finance published its quarterly economic review on Tuesday in New Delhi, "
        "noting steady tax revenue growth, expanded public infrastructure spending, and stable inflation projections."
    )
    r_real = client.post("/predict", json={"text": real_text})
    d_real = r_real.get_json()
    assert r_real.status_code == 200
    assert d_real["detected_language"]["name"] == "English"
    assert d_real["source_info"]["available"] is False
    assert d_real["stats"]["total"] == 1
    assert d_real["stats"]["real"] + d_real["stats"]["fake"] == 1
    assert d_real["analyzed_at"]

    # Plain text sensational FAKE-style news -> checks stats=2
    fake_text = (
        "SHOCKING secret miracle cure doctors hate exposed! Forward this urgent hidden truth immediately "
        "before mainstream media deletes the entire internet conspiracy report forever!"
    )
    r_fake = client.post("/predict", json={"text": fake_text})
    d_fake = r_fake.get_json()
    assert r_fake.status_code == 200
    assert d_fake["detected_language"]["name"] == "English"
    assert d_fake["source_info"]["available"] is False
    assert d_fake["stats"]["total"] == 2
    assert d_fake["stats"]["real"] + d_fake["stats"]["fake"] == 2

    # Valid URL submission (mocked network response to avoid flakiness & validate metadata cleanly)
    sample_url = "https://www.bbc.com/news/world-test-123"
    sample_article = (
        "Parliamentary lawmakers approved the updated clean energy transition bill on Wednesday "
        "after an extended committee review covering regional grid investments and industrial standards."
    )
    monkeypatch.setattr(
        app_module,
        "fetch_article_with_source",
        lambda _url: (
            sample_article,
            sample_url,
            {"available": True, "name": "BBC News", "domain": "bbc.com", "url": sample_url},
            None,
            200,
        ),
    )
    r_url = client.post("/analyze-url", json={"url": sample_url})
    d_url = r_url.get_json()
    assert r_url.status_code == 200
    assert d_url["source_info"] == {
        "available": True,
        "name": "BBC News",
        "domain": "bbc.com",
        "url": sample_url,
    }
    assert d_url["stats"]["total"] == 3

    # Multilingual Kannada & Hindi predictions through /predict (mock translator only if needed? Use real check via detect + test)
    kn_text = (
        "ಸರ್ಕಾರವು ಇಂದು ಹೊಸ ರಾಷ್ಟ್ರೀಯ ಶಿಕ್ಷಣ ನೀತಿಯನ್ನು ಪ್ರಕಟಿಸಿದೆ. ಸರ್ಕಾರಿ ಶಾಲೆಗಳಿಗೆ ಅನುದಾನ ಹಂಚಿಕೆ ಮತ್ತು "
        "ಶಿಕ್ಷಕರ ತರಬೇತಿ ಕಾರ್ಯಕ್ರಮಗಳಿಗೆ ಸಂಸತ್ತು ಅನುಮೋದನೆ ನೀಡಿದೆ ಎಂದು ಅಧಿಕಾರಿಗಳು ತಿಳಿಸಿದ್ದಾರೆ."
    )
    r_kn = client.post("/predict", json={"text": kn_text})
    if r_kn.status_code == 200:
        d_kn = r_kn.get_json()
        assert d_kn["detected_language"]["name"] == "Kannada"
        expected_total = 4
    else:
        # Offline/rate-limited translation must fail gracefully and NOT increment stats
        assert r_kn.status_code == 503
        expected_total = 3

    # Refresh /detect and /history -> stats persist identically with no duplicate counts
    detect_after = client.get("/detect").get_data(as_text=True)
    history_after = client.get("/history").get_data(as_text=True)
    assert f'id="statTotal">{expected_total}<' in detect_after
    assert f">{expected_total}<" in history_after

    # PDF Report Download (with URL source metadata & without source metadata)
    r_pdf_url = client.post("/download-report", json=d_url)
    assert r_pdf_url.status_code == 200
    assert r_pdf_url.mimetype == "application/pdf"
    assert r_pdf_url.data.startswith(b"%PDF-")

    reader_url = PdfReader(io.BytesIO(r_pdf_url.data))
    pdf_text_url = "\n".join(page.extract_text() or "" for page in reader_url.pages)
    assert "TruthCheck" in pdf_text_url
    assert d_url["prediction"].upper() in pdf_text_url
    assert "English" in pdf_text_url
    assert "BBC News" in pdf_text_url and "bbc.com" in pdf_text_url
    assert "Parliamentary lawmakers approved" in pdf_text_url
    assert "automated" in pdf_text_url.lower() and "proof" in pdf_text_url.lower()

    r_pdf_plain = client.post("/download-report", json=d_real)
    assert r_pdf_plain.status_code == 200
    reader_plain = PdfReader(io.BytesIO(r_pdf_plain.data))
    pdf_text_plain = "\n".join(page.extract_text() or "" for page in reader_plain.pages)
    assert "Source information unavailable" in pdf_text_plain
    assert d_real["prediction"].upper() in pdf_text_plain

    # Reject empty/invalid report download requests cleanly
    assert client.post("/download-report", json={}).status_code == 400

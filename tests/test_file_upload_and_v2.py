"""
End-to-end tests for File Upload (/analyze-file) and Model v2 + Regression checks.

Creates real .txt, .pdf, and .docx test files (in English and Tamil/French),
plus edge cases: empty file, wrong file type, oversized file (>5 MB), corrupted
PDF/DOCX, and scanned/image-only PDF. Also verifies regression flows against
model_v2.pkl (login, dashboard/history, text, image/OCR, URL, and file upload).
"""

import io
import os
import sqlite3
import sys
import tempfile
from unittest.mock import patch

import docx
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402
from services import multilingual  # noqa: E402


EN_ARTICLE = (
    "Government officials announced a new national education policy on Tuesday after "
    "parliament approved updated public school funding, teacher training programs, and "
    "digital classroom grants across multiple states."
)
FAKE_EN_ARTICLE = (
    "SHOCKING secret hoax exposed! Unbelievable miracle cure doctors hate revealed in "
    "viral post. Click and share immediately before authorities delete everything!"
)
TA_ARTICLE = (
    "அரசாங்கம் இன்று புதிய தேசிய கல்வி கொள்கையை அறிவித்தது. "
    "பாராளுமன்றம் அரசு பள்ளிகளுக்கான நிதி ஒதுக்கீடு, ஆசிரியர் பயிற்சி திட்டங்கள் மற்றும் "
    "மாணவர் நலத் திட்டங்களுக்கு ஒப்புதல் அளித்தது என்று அதிகாரிகள் தெரிவித்தனர்."
)
FR_ARTICLE = (
    "Le gouvernement a annoncé aujourd'hui une nouvelle politique nationale d'éducation "
    "après que le parlement a approuvé le financement des écoles publiques et les programmes "
    "de formation des enseignants."
)


def _build_text_pdf_bytes(text):
    """Build a valid minimal text-bearing PDF using standard Helvetica Type1 font."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    words = safe.split()
    lines = [" ".join(words[i : i + 10]) for i in range(0, len(words), 10)]
    ops = ["BT", "/F1 12 Tf", "50 750 Td"]
    for idx, line in enumerate(lines):
        if idx > 0:
            ops.append("0 -16 Td")
        ops.append(f"({line}) Tj")
    ops.append("ET")
    stream_bytes = "\n".join(ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("ascii") + stream_bytes + b"\nendstream\nendobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def _build_scanned_blank_pdf_bytes():
    """Build a valid PDF with a blank page (no extractable text)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_docx_bytes(text):
    """Create a valid .docx file in memory."""
    doc = docx.Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_text_image(lines):
    """Render clean black text onto a white PNG image in memory for OCR testing."""
    img = Image.new("RGB", (1150, 300), "white")
    draw = ImageDraw.Draw(img)
    font_path = r"C:\Windows\Fonts\arial.ttf"
    font = ImageFont.truetype(font_path, 28) if os.path.exists(font_path) else ImageFont.load_default()
    y = 25
    for line in lines:
        draw.text((25, y), line, fill="black", font=font)
        y += 45
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture(scope="module")
def file_client():
    """Create isolated DB + authenticated client using the active v2 model."""
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db = app_module.app.config["DATABASE"]
    app_module.app.config["DATABASE"] = tmp_db
    app_module.init_db()

    app_module.model, app_module.vectorizer = app_module.load_ml_artifacts()
    assert app_module.model is not None and app_module.vectorizer is not None
    assert "model_v2.pkl" in app_module.MODEL_PATH

    client = app_module.app.test_client()
    captured_otp = {}

    def _capture_otp(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured_otp["code"] = otp

    with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_otp):
        client.post(
            "/register",
            data={
                "name": "File Tester",
                "email": "files@example.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=True,
        )
    client.post(
        "/verify-email",
        data={"email": "files@example.com", "otp": captured_otp["code"]},
        follow_redirects=True,
    )
    client.post(
        "/login",
        data={"email": "files@example.com", "password": "Password123!"},
        follow_redirects=True,
    )
    try:
        yield {"client": client, "db_path": tmp_db}
    finally:
        app_module.app.config["DATABASE"] = orig_db
        if os.path.exists(tmp_db):
            os.remove(tmp_db)


def test_detect_page_has_file_upload_and_reliability_note(file_client):
    html = file_client["client"].get("/detect").data.decode("utf-8")
    assert "fileForm" in html and "newsFile" in html
    assert "TruthCheck uses machine learning to predict whether a news article resembles real or fake news patterns learned from its training datasets." in html
    assert "Best suited for political and general news articles." in html

    about_html = file_client["client"].get("/about").data.decode("utf-8")
    assert "Limitations and Responsible Use" in about_html
    assert (
        "TruthCheck AI provides machine-learning-based predictions and does not independently verify every news claim."
        in about_html
    )


def test_unseen_articles_and_irrelevant_input_guard(file_client):
    client = file_client["client"]

    # Newly written unseen Indian news article (not in training data)
    unseen_indian = (
        "The Reserve Bank of India kept its benchmark repo rate unchanged at its bi-monthly "
        "monetary policy meeting in Mumbai on Friday, citing steady domestic economic growth "
        "and moderating food inflation across major states."
    )
    r_ind = client.post("/predict", json={"text": unseen_indian})
    d_ind = r_ind.get_json()
    assert r_ind.status_code == 200 and d_ind["prediction"] in ("Real", "Fake")
    assert 0 < d_ind["confidence"] < 100

    # 20+ stopwords only -> rejected as insufficient instead of guessing on zero vector
    stopwords_only = " ".join(["the", "and", "is", "of", "to", "in", "a", "for", "on", "that", "with", "as", "at", "by", "from", "or", "an", "be", "this", "which", "are"])
    r_sw = client.post("/predict", json={"text": stopwords_only})
    assert r_sw.status_code == 400 and r_sw.get_json()["status"] == "too_short"

    # 20+ out-of-vocabulary / irrelevant words -> rejected cleanly by nnz < 3 guard
    gibberish = " ".join(["qqzzxxyy" + str(i) for i in range(25)])
    r_gib = client.post("/predict", json={"text": gibberish, "language": "en"})
    assert r_gib.status_code == 400 and r_gib.get_json()["status"] == "too_short"
    print(f"\n[UNSEEN INDIAN] -> {d_ind['prediction']} ({d_ind['confidence']}%)")


def test_txt_pdf_docx_english_with_model_v2(file_client):
    client = file_client["client"]

    # English .txt
    r_txt = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(EN_ARTICLE.encode("utf-8")), "english_news.txt")},
        content_type="multipart/form-data",
    )
    d_txt = r_txt.get_json()
    assert r_txt.status_code == 200 and d_txt["status"] == "ok"
    assert d_txt["detected_language"]["code"] == "en" and d_txt["translation_used"] is False
    assert d_txt["filename"] == "english_news.txt" and d_txt["extracted_text"]

    # English .pdf
    r_pdf = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(_build_text_pdf_bytes(EN_ARTICLE)), "english_news.pdf")},
        content_type="multipart/form-data",
    )
    d_pdf = r_pdf.get_json()
    assert r_pdf.status_code == 200 and d_pdf["status"] == "ok"
    assert d_pdf["detected_language"]["code"] == "en" and d_pdf["translation_used"] is False

    # English .docx
    r_docx = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(_build_docx_bytes(EN_ARTICLE)), "english_news.docx")},
        content_type="multipart/form-data",
    )
    d_docx = r_docx.get_json()
    assert r_docx.status_code == 200 and d_docx["status"] == "ok"
    assert d_docx["detected_language"]["code"] == "en" and d_docx["translation_used"] is False

    print(
        f"\n[EN FILES v2] txt={d_txt['prediction']}({d_txt['confidence']}%) "
        f"pdf={d_pdf['prediction']}({d_pdf['confidence']}%) "
        f"docx={d_docx['prediction']}({d_docx['confidence']}%)"
    )


def test_non_english_txt_pdf_docx_extraction_and_translation(file_client):
    """
    Test non-English .txt (Tamil), .pdf (French), and .docx (Tamil).
    Records honestly if live external translators return 429 rate-limit (503),
    and also verifies the full translated-file -> v2 prediction pipeline with a stubbed translation fallback.
    """
    client = file_client["client"]

    # 1. Live extraction + language detection check on Tamil .txt, French .pdf, Tamil .docx
    checks = [
        ("tamil_news.txt", TA_ARTICLE.encode("utf-8"), "ta"),
        ("french_news.pdf", _build_text_pdf_bytes(FR_ARTICLE), "fr"),
        ("tamil_news.docx", _build_docx_bytes(TA_ARTICLE), "ta"),
    ]
    for fname, raw_bytes, expected_code in checks:
        resp = client.post(
            "/analyze-file",
            data={"file": (io.BytesIO(raw_bytes), fname)},
            content_type="multipart/form-data",
        )
        data = resp.get_json()
        assert data["detected_language"]["code"] == expected_code, data
        assert data["extracted_text"], f"No extracted text for {fname}"
        assert data["filename"] == fname
        assert resp.status_code in (200, 503), f"Unexpected status {resp.status_code}: {data}"
        print(
            f"[LIVE FILE {fname}] http={resp.status_code} status={data['status']} "
            f"lang={data['detected_language']['code']} pred={data['prediction']} provider={data['translation_provider']}"
        )

    # 2. Deterministic translation-pipeline check through /analyze-file -> model_v2.pkl
    orig_translate = multilingual._translate_to_english
    try:
        multilingual._translate_to_english = lambda _t, _c: (EN_ARTICLE, "stub_for_429_check", None, None)
        r_ta = client.post(
            "/analyze-file",
            data={"file": (io.BytesIO(TA_ARTICLE.encode("utf-8")), "tamil_news.txt")},
            content_type="multipart/form-data",
        )
        d_ta = r_ta.get_json()
        assert r_ta.status_code == 200 and d_ta["status"] == "ok"
        assert d_ta["detected_language"]["code"] == "ta" and d_ta["translation_used"] is True
        assert d_ta["prediction"] in ("Real", "Fake")
        print(f"[STUBBED TRANSLATION FILE] tamil_news.txt -> {d_ta['prediction']} ({d_ta['confidence']}%)")
    finally:
        multilingual._translate_to_english = orig_translate


def test_file_edge_cases(file_client):
    client = file_client["client"]

    # Empty file
    r_empty = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(b""), "empty.txt")},
        content_type="multipart/form-data",
    )
    assert r_empty.status_code == 400 and "empty" in r_empty.get_json()["error"].lower()

    # Wrong file type
    r_wrong = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(b"hello"), "script.exe")},
        content_type="multipart/form-data",
    )
    assert r_wrong.status_code == 400 and "unsupported" in r_wrong.get_json()["error"].lower()

    # Oversized file (>5 MB)
    r_big = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(b"a" * (5 * 1024 * 1024 + 10)), "huge.txt")},
        content_type="multipart/form-data",
    )
    assert r_big.status_code == 400 and "too large" in r_big.get_json()["error"].lower()

    # Corrupted PDF & Corrupted DOCX
    assert client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(b"%PDF-1.4 corrupted garbage bytes"), "broken.pdf")},
        content_type="multipart/form-data",
    ).status_code == 400

    assert client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(b"not a zip docx"), "broken.docx")},
        content_type="multipart/form-data",
    ).status_code == 400

    # Scanned / image-only PDF with no extractable text
    r_scan_pdf = client.post(
        "/analyze-file",
        data={"file": (io.BytesIO(_build_scanned_blank_pdf_bytes()), "scanned.pdf")},
        content_type="multipart/form-data",
    )
    assert r_scan_pdf.status_code == 400
    assert "no extractable text" in r_scan_pdf.get_json()["error"].lower()


def test_regression_v2_text_ocr_url_dashboard_and_auth(file_client):
    client = file_client["client"]
    db_path = file_client["db_path"]

    # Text /predict (Real & Fake with model_v2)
    r_real = client.post("/predict", json={"text": EN_ARTICLE})
    r_fake = client.post("/predict", json={"text": FAKE_EN_ARTICLE})
    assert r_real.status_code == 200 and r_real.get_json()["prediction"] == "Real"
    assert r_fake.status_code == 200 and r_fake.get_json()["prediction"] == "Fake"
    print(
        f"[V2 TEXT] Real->{r_real.get_json()['prediction']} ({r_real.get_json()['confidence']}%) | "
        f"Fake->{r_fake.get_json()['prediction']} ({r_fake.get_json()['confidence']}%)"
    )

    # English OCR (/analyze-image)
    en_img = _make_text_image([
        "Government officials announced a new national",
        "education policy on Tuesday after parliament",
        "approved updated public school funding and",
        "teacher training budgets across the country.",
    ])
    r_ocr = client.post("/analyze-image", data={"image": (en_img, "en.png")}, content_type="multipart/form-data")
    assert r_ocr.status_code == 200 and r_ocr.get_json()["detected_language"]["code"] == "en"

    # URL SSRF & public English URL (/analyze-url)
    assert client.post("/analyze-url", json={"url": "http://127.0.0.1:5000"}).status_code == 400
    r_url = client.post("/analyze-url", json={"url": "https://en.wikipedia.org/wiki/Artificial_intelligence"})
    assert r_url.status_code == 200 and r_url.get_json()["detected_language"]["code"] == "en"

    # Dashboard /history, delete, logout, and post-logout auth check
    assert client.get("/history").status_code == 200
    conn = sqlite3.connect(db_path)
    pid = conn.execute("SELECT id FROM predictions ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.close()
    assert client.post(f"/history/delete/{pid}", follow_redirects=True).status_code == 200
    assert b"You have been logged out." in client.get("/logout", follow_redirects=True).data
    assert client.post("/analyze-file", data={"file": (io.BytesIO(b"hi"), "a.txt")}).status_code == 401


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))

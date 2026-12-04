"""
End-to-end test suite for TruthCheck / VeriNews AI multilingual upgrade.

Runs against the real Flask routes (/register, /login, /predict, /analyze-image,
/analyze-url, /history, /logout) using an isolated temporary SQLite database.
Uses model/model.pkl + model/vectorizer.pkl if present; otherwise trains an
in-memory TF-IDF + LogisticRegression fixture and marks that clearly.

Run with:
    python -m pytest -v -s tests/test_multilingual_app.py
or:
    python tests/test_multilingual_app.py
"""

import io
import os
import sqlite3
import sys
import tempfile
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Ensure project root is importable when executed as `python tests/test_multilingual_app.py`.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as app_module  # noqa: E402
from services import multilingual  # noqa: E402
from utils import clean_text  # noqa: E402


# Real-style news paragraphs in all 10 target languages (25+ words / full news statements).
MULTILINGUAL_SAMPLES = [
    (
        "en",
        "English",
        "Government officials announced a new national education policy on Tuesday after parliament approved updated public school funding, teacher training programs, and digital classroom grants across multiple regions.",
    ),
    (
        "ta",
        "Tamil",
        "அரசாங்கம் இன்று புதிய தேசிய கல்வி கொள்கையை அறிவித்தது. பாராளுமன்றம் அரசு பள்ளிகளுக்கான நிதி ஒதுக்கீடு, ஆசிரியர் பயிற்சி திட்டங்கள் மற்றும் மாணவர் நலத் திட்டங்களுக்கு ஒப்புதல் அளித்தது என்று அதிகாரிகள் தெரிவித்தனர்.",
    ),
    (
        "hi",
        "Hindi",
        "सरकार ने आज नई राष्ट्रीय शिक्षा नीति की घोषणा की है। अधिकारियों ने बताया कि संसद ने सरकारी स्कूलों के लिए बजट आवंटन और शिक्षक प्रशिक्षण कार्यक्रमों को मंजूरी दे दी है।",
    ),
    (
        "te",
        "Telugu",
        "ప్రభుత్వం ఈరోజు కొత్త జాతీయ విద్యా విధానాన్ని ప్రకటించింది. ప్రభుత్వ పాఠశాలలకు నిధుల కేటాయింపు మరియు ఉపాధ్యాయ శిక్షణా కార్యక్రమాలకు పార్లమెంటు ఆమోదం తెలిపిందని అధికారులు వెల్లడించారు.",
    ),
    (
        "ml",
        "Malayalam",
        "സർക്കാർ ഇന്ന് പുതിയ ദേശീയ വിദ്യാഭ്യാസ നയം പ്രഖ്യാപിച്ചു. സർക്കാർ സ്കൂളുകൾക്കുള്ള ബജറ്റ് വിഹിതത്തിനും അധ്യാപക പരിശീലന പദ്ധതികൾക്കും പാർലമെന്റ് അംഗീകാരം നൽകിയതായി ഉദ്യോഗസ്ഥർ അറിയിച്ചു.",
    ),
    (
        "kn",
        "Kannada",
        "ಸರ್ಕಾರವು ಇಂದು ಹೊಸ ರಾಷ್ಟ್ರೀಯ ಶಿಕ್ಷಣ ನೀತಿಯನ್ನು ಪ್ರಕಟಿಸಿದೆ. ಸರ್ಕಾರಿ ಶಾಲೆಗಳಿಗೆ ಅನುದಾನ ಹಂಚಿಕೆ ಮತ್ತು ಶಿಕ್ಷಕರ ತರಬೇತಿ ಕಾರ್ಯಕ್ರಮಗಳಿಗೆ ಸಂಸತ್ತು ಅನುಮೋದನೆ ನೀಡಿದೆ ಎಂದು ಅಧಿಕಾರಿಗಳು ತಿಳಿಸಿದ್ದಾರೆ.",
    ),
    (
        "bn",
        "Bengali",
        "সরকার আজ নতুন জাতীয় শিক্ষা নীতি ঘোষণা করেছে। কর্মকর্তারা জানিয়েছেন যে সংসদ সরকারি বিদ্যালয়ের জন্য বাজেট বরাদ্দ এবং শিক্ষক প্রশিক্ষণ কর্মসূচি অনুমোদন করেছে।",
    ),
    (
        "ko",
        "Korean",
        "정부는 오늘 새로운 국가 교육 정책을 공식 발표했습니다. 관계자들은 국회가 공립학교 예산 배정과 교사 연수 프로그램을 승인했다고 밝혔습니다.",
    ),
    (
        "fr",
        "French",
        "Le gouvernement a annoncé aujourd'hui une nouvelle politique nationale d'éducation après que le parlement a approuvé le financement des écoles publiques et les programmes de formation des enseignants.",
    ),
    (
        "es",
        "Spanish",
        "El gobierno anunció hoy una nueva política nacional de educación después de que el parlamento aprobara el presupuesto para las escuelas públicas y los programas de formación docente.",
    ),
]


def _make_text_image(lines):
    """Render clean black text onto a white PNG image in memory for OCR testing."""
    img = Image.new("RGB", (1150, 320), "white")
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
def client_env():
    """Set up an isolated SQLite DB and ensure a model/vectorizer are loaded for testing."""
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db = app_module.app.config["DATABASE"]
    orig_model, orig_vec = app_module.model, app_module.vectorizer

    app_module.app.config["DATABASE"] = tmp_db
    app_module.init_db()

    using_isot_model = orig_model is not None and orig_vec is not None
    if not using_isot_model:
        train_texts = [
            clean_text(
                "Government officials announced a new national education policy on Tuesday after "
                "parliament approved public school funding, teacher training programs, and annual budget."
            ),
            clean_text(
                "Federal Reserve policymakers held interest rates steady Wednesday while reviewing "
                "quarterly inflation statistics and steady consumer spending reports."
            ),
            clean_text(
                "SHOCKING secret aliens hoax exposed! Share this unbelievable conspiracy miracle cure "
                "immediately before authorities delete everything from the internet forever!"
            ),
            clean_text(
                "BREAKING viral scandal doctors hate! Click and forward this urgent hidden truth "
                "to everyone you know before mainstream media bans it!"
            ),
        ]
        vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        X = vec.fit_transform(train_texts)
        clf = LogisticRegression(max_iter=500, random_state=42).fit(X, [1, 1, 0, 0])
        app_module.model = clf
        app_module.vectorizer = vec

    client = app_module.app.test_client()
    captured_otp = {}

    def _capture_otp(*, recipient_email, recipient_name, otp, expires_minutes=10, config=None):
        captured_otp["code"] = otp

    with patch.object(app_module, "send_verification_otp_email", side_effect=_capture_otp):
        r_reg = client.post(
            "/register",
            data={
                "name": "Test User",
                "email": "tester@example.com",
                "password": "Password123!",
                "confirm_password": "Password123!",
            },
            follow_redirects=True,
        )
    assert r_reg.status_code == 200
    r_ver = client.post(
        "/verify-email",
        data={"email": "tester@example.com", "otp": captured_otp["code"]},
        follow_redirects=True,
    )
    assert r_ver.status_code == 200
    r_log = client.post(
        "/login",
        data={"email": "tester@example.com", "password": "Password123!"},
        follow_redirects=True,
    )
    assert r_log.status_code == 200

    print(f"\n[SETUP] Using ISOT model on disk: {using_isot_model}")
    try:
        yield {"client": client, "db_path": tmp_db, "using_isot_model": using_isot_model}
    finally:
        app_module.model, app_module.vectorizer = orig_model, orig_vec
        app_module.app.config["DATABASE"] = orig_db
        if os.path.exists(tmp_db):
            os.remove(tmp_db)


def test_english_real_and_fake_no_translation(client_env):
    """English text must never be translated and must preserve existing output behavior."""
    client = client_env["client"]

    real_en = (
        "Government officials announced a new national education policy on Tuesday after "
        "parliament approved updated public school funding and teacher training budgets."
    )
    fake_en = (
        "SHOCKING secret hoax exposed! Unbelievable miracle cure doctors hate revealed in "
        "viral post. Click and share immediately before authorities delete everything!"
    )

    r_real = client.post("/predict", json={"text": real_en})
    d_real = r_real.get_json()
    assert r_real.status_code == 200
    assert d_real["status"] == "ok"
    assert d_real["detected_language"]["code"] == "en"
    assert d_real["translation_used"] is False
    assert d_real["translated_text"] is None
    assert d_real["translation_provider"] is None
    assert d_real["label"] == d_real["prediction"] and d_real["prediction"] in ("Real", "Fake")

    r_fake = client.post("/predict", json={"text": fake_en})
    d_fake = r_fake.get_json()
    assert r_fake.status_code == 200
    assert d_fake["status"] == "ok"
    assert d_fake["detected_language"]["code"] == "en"
    assert d_fake["translation_used"] is False
    assert d_fake["translated_text"] is None
    assert d_fake["prediction"] in ("Real", "Fake")
    print(f"[EN] real_sample->{d_real['prediction']} ({d_real['confidence']}%), fake_sample->{d_fake['prediction']} ({d_fake['confidence']}%)")


@pytest.mark.parametrize("expected_code,expected_name,sample_text", MULTILINGUAL_SAMPLES)
def test_full_pipeline_all_10_languages(client_env, expected_code, expected_name, sample_text):
    """Test real language detection, translation (when non-English), and prediction via POST /predict."""
    client = client_env["client"]
    resp = client.post("/predict", json={"text": sample_text})
    data = resp.get_json()

    assert resp.status_code == 200, f"{expected_name} failed: {data}"
    assert data["status"] == "ok"
    assert data["detected_language"]["code"] == expected_code, f"Expected {expected_code}, got {data['detected_language']}"
    assert data["original_text"] == sample_text
    assert data["prediction"] in ("Real", "Fake")
    assert isinstance(data["confidence"], (int, float))

    if expected_code == "en":
        assert data["translation_used"] is False
        assert data["translated_text"] is None
    else:
        assert data["translation_used"] is True
        assert data["translated_text"] and len(data["translated_text"].split()) >= 15
        assert data["translation_provider"] in ("google", "mymemory", "google_gtx")

    print(
        f"[LANG {expected_code}] name={data['detected_language']['name']} "
        f"conf={data['detected_language']['confidence']} "
        f"provider={data['translation_provider']} "
        f"pred={data['prediction']} ({data['confidence']}%)"
    )


def test_edge_cases(client_env):
    """Verify empty, whitespace, short, very long, invalid JSON, emoji, mixed, unsupported, and offline failure."""
    client = client_env["client"]

    # 1. Empty and whitespace
    for bad in ("", "   \n\t  ", "\u200b\u200c"):
        r = client.post("/predict", json={"text": bad})
        assert r.status_code == 400 and r.get_json()["status"] == "empty_input"

    # 2. Very short text
    r_short = client.post("/predict", json={"text": "Breaking news update today."})
    assert r_short.status_code == 400 and r_short.get_json()["status"] == "too_short"

    # 3. Very long text (>50,000 chars rejected) and sentence-boundary chunking verification
    r_too_long = client.post("/predict", json={"text": "word " * 11000})
    assert r_too_long.status_code == 400 and r_too_long.get_json()["status"] == "error"

    long_french = " ".join(
        [
            "Le gouvernement a annoncé aujourd'hui une nouvelle politique nationale d'éducation pour toutes les écoles."
            for _ in range(95)
        ]
    )
    assert len(long_french) > 9000
    chunks_4k = multilingual._split_into_chunks(long_french, 4000)
    assert len(chunks_4k) >= 3 and all(len(c) <= 4000 for c in chunks_4k)

    # Multi-chunk live translation through /predict (~1,000 chars -> 3 MyMemory chunks)
    multi_chunk_fr = " ".join(
        [
            "Le parlement a approuvé le nouveau budget scolaire national après un long débat constructif."
            for _ in range(11)
        ]
    )
    assert len(multi_chunk_fr) > 900
    r_chunked = client.post("/predict", json={"text": multi_chunk_fr})
    assert r_chunked.status_code == 200 and r_chunked.get_json()["translation_used"] is True

    # 4. Invalid JSON & non-string input
    assert client.post("/predict", data="{invalid json", content_type="application/json").status_code == 400
    assert client.post("/predict", json={"text": 12345}).status_code == 400
    assert client.post("/predict", json=["not", "an", "object"]).status_code == 400

    # 5. Emoji / numbers / zero-width only vs valid text containing emojis
    r_emoji_only = client.post("/predict", json={"text": "🔥🔥📰 12345 !!! \u200b"})
    assert r_emoji_only.status_code == 400 and r_emoji_only.get_json()["status"] == "empty_input"

    r_with_emoji = client.post(
        "/predict",
        json={
            "text": "📰 Government officials announced a new national education policy on Tuesday after parliament approved public school funding across all regions. ✅"
        },
    )
    assert r_with_emoji.status_code == 200 and r_with_emoji.get_json()["detected_language"]["code"] == "en"

    # 6. Mixed-language text
    r_mixed = client.post(
        "/predict",
        json={
            "text": (
                "Government officials announced funding today. "
                "அரசாங்கம் இன்று புதிய தேசிய கல்வி கொள்கையை அறிவித்தது மற்றும் பாராளுமன்றம் பள்ளிகளுக்கான நிதி ஒதுக்கீடு திட்டங்களுக்கு ஒப்புதல் அளித்தது."
            )
        },
    )
    d_mixed = r_mixed.get_json()
    assert r_mixed.status_code == 200
    assert any("Mixed-language" in w for w in d_mixed["warnings"])

    # 7. Unsupported / unrecognised language
    orig_detect = multilingual.detect_language_with_fallback
    try:
        multilingual.detect_language_with_fallback = lambda _t: ("xx", "XX", 0.1, [])
        r_unsup = client.post("/predict", json={"text": "lorem ipsum unknown script placeholder text " * 4})
        assert r_unsup.status_code == 400 and r_unsup.get_json()["status"] == "unsupported_language"
    finally:
        multilingual.detect_language_with_fallback = orig_detect

    # 8. Simulated translation failure (offline / all providers failing)
    orig_g, orig_m, orig_gtx = (
        multilingual._translate_via_google,
        multilingual._translate_via_mymemory,
        multilingual._translate_via_google_gtx,
    )
    multilingual._TRANSLATION_CACHE.clear()
    try:
        def fail(*args, **kwargs):
            raise RuntimeError("Simulated offline failure")

        multilingual._translate_via_google = fail
        multilingual._translate_via_mymemory = fail
        multilingual._translate_via_google_gtx = fail
        r_offline = client.post(
            "/predict",
            json={"text": "Ceci est un article de presse simulé pour tester la panne de traduction hors ligne."},
        )
        d_offline = r_offline.get_json()
        assert r_offline.status_code == 503
        assert d_offline["status"] == "translation_failed"
        assert d_offline["prediction"] is None
    finally:
        multilingual._translate_via_google = orig_g
        multilingual._translate_via_mymemory = orig_m
        multilingual._translate_via_google_gtx = orig_gtx


def test_regression_ocr_url_dashboard_and_auth(client_env):
    """Verify /detect, OCR (/analyze-image), URL (/analyze-url), /history, delete, and logout."""
    client = client_env["client"]
    db_path = client_env["db_path"]

    # Detect page & History dashboard
    assert client.get("/detect").status_code == 200
    assert client.get("/history").status_code == 200

    # English Image OCR
    en_img = _make_text_image([
        "Government officials announced a new national",
        "education policy on Tuesday after parliament",
        "approved updated public school funding and",
        "teacher training budgets across the country.",
    ])
    r_ocr_en = client.post("/analyze-image", data={"image": (en_img, "en.png")}, content_type="multipart/form-data")
    d_ocr_en = r_ocr_en.get_json()
    assert r_ocr_en.status_code == 200 and d_ocr_en["detected_language"]["code"] == "en"
    assert d_ocr_en["translation_used"] is False and d_ocr_en["extracted_text"]

    # Non-English Image OCR (French)
    fr_img = _make_text_image([
        "Le gouvernement a annonce aujourd'hui une nouvelle",
        "politique educative nationale apres que le parlement",
        "a approuve le financement des ecoles publiques et",
        "les programmes de formation des enseignants.",
    ])
    r_ocr_fr = client.post("/analyze-image", data={"image": (fr_img, "fr.png")}, content_type="multipart/form-data")
    d_ocr_fr = r_ocr_fr.get_json()
    assert r_ocr_fr.status_code == 200 and d_ocr_fr["detected_language"]["code"] == "fr"
    assert d_ocr_fr["translation_used"] is True

    # URL SSRF protection + English URL + Tamil URL
    assert client.post("/analyze-url", json={"url": "http://127.0.0.1:5000"}).status_code == 400
    assert client.post("/analyze-url", json={"url": "http://localhost:5000"}).status_code == 400

    r_url_en = client.post("/analyze-url", json={"url": "https://en.wikipedia.org/wiki/Artificial_intelligence"})
    assert r_url_en.status_code == 200 and r_url_en.get_json()["detected_language"]["code"] == "en"

    r_url_ta = client.post("/analyze-url", json={"url": "https://ta.wikipedia.org/wiki/%E0%AE%A8%E0%AE%BF%E0%AE%B2%E0%AE%BE"})
    d_url_ta = r_url_ta.get_json()
    assert r_url_ta.status_code == 200 and d_url_ta["detected_language"]["code"] == "ta" and d_url_ta["translation_used"] is True

    # History delete & logout
    conn = sqlite3.connect(db_path)
    pid = conn.execute("SELECT id FROM predictions ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.close()
    assert client.post(f"/history/delete/{pid}", follow_redirects=True).status_code == 200
    assert b"You have been logged out." in client.get("/logout", follow_redirects=True).data
    assert client.post("/predict", json={"text": "word " * 25}).status_code == 401
    assert client.get("/history").status_code == 302


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))

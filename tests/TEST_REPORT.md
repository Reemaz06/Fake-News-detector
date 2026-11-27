# TruthCheck / VeriNews AI – Multilingual Test Report

## Test Environment & Scope Disclosure
- **Date:** 2026-11-27
- **Python / Libraries:** Python `3.10.6`, `Flask==3.1.3`, `scikit-learn==1.6.1`, `langdetect==1.0.9`, `deep-translator==1.11.4`, `pytesseract==0.3.13`, `Pillow==12.3.0`, `requests==2.34.2`, `beautifulsoup4==4.15.0`, `pytest==9.2.0`.
- **Important Model Disclosure:** `data/Fake.csv`, `data/True.csv`, `model/model.pkl`, and `model/vectorizer.pkl` are **not** currently present in this workspace (`data/` and `model/` contain only `.gitkeep`). Therefore, `tests/test_multilingual_app.py` initialized an in-memory TF-IDF + Logistic Regression test fixture (`Using ISOT model on disk: False`) to verify the full Flask routing, language detection, live translation, OCR, URL extraction, and SQLite persistence end-to-end.
- **Accuracy Caveat:** The results below verify **pipeline execution** (detection, translation, and classifier invocation) on news-style paragraphs in each language—they are **not** a benchmark of real-world fake-news classification accuracy across languages, because labelled native-language fake/real datasets and the trained ISOT `.pkl` artifacts were not present in this environment.

---

## 1. Per-Language Pipeline Results (`POST /predict`)

All 10 target languages were executed through the real Flask `POST /predict` endpoint (`13 passed in 23.93s`).

| Language | Code | Detected Correctly | Translation Worked | Prediction Returned | Provider / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| English (Real sample) | `en` | Yes (`en`, `1.0`) | N/A (not translated) | `Real` (`59.19%`) | Direct English path (`translation_used=False`, `translated_text=null`). Earlier standalone check on fake-style English sample also returned `Fake` (`58.53%`). |
| Tamil | `ta` | Yes (`ta`, `1.0`) | Yes (live) | `Real` (`57.19%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Hindi | `hi` | Yes (`hi`, `1.0`) | Yes (live) | `Real` (`57.38%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); Devanagari script warning applies to short inputs. |
| Telugu | `te` | Yes (`te`, `1.0`) | Yes (live) | `Real` (`56.79%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Malayalam | `ml` | Yes (`ml`, `1.0`) | Yes (live) | `Real` (`56.99%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Kannada | `kn` | Yes (`kn`, `1.0`) | Yes (live) | `Real` (`56.79%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Bengali | `bn` | Yes (`bn`, `1.0`) | Yes (live) | `Real` (`56.99%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Korean | `ko` | Yes (`ko`, `1.0`) | Yes (live) | `Real` (`57.19%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| French | `fr` | Yes (`fr`, `1.0`) | Yes (live) | `Real` (`57.53%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |
| Spanish | `es` | Yes (`es`, `1.0`) | Yes (live) | `Real` (`57.15%`) | Translated via `google_gtx` fallback (earlier run also verified via `mymemory`); pipeline check only. |

---

## 2. Edge-Case Results (`test_edge_cases` — PASSED)

| Edge Case | Expected Behavior | Observed Result |
| :--- | :--- | :--- |
| Empty string `""` | HTTP `400`, `status="empty_input"` | Passed (`400`, `empty_input`) |
| Whitespace only `"   \n\t  "` | HTTP `400`, `status="empty_input"` | Passed (`400`, `empty_input`) |
| Zero-width chars only `"\u200b\u200c"` | HTTP `400`, `status="empty_input"` | Passed (`400`, `empty_input`) |
| Very short text (`< 20` words) | HTTP `400`, `status="too_short"` | Passed (`400`, `too_short`) |
| Extremely long text (`> 50,000` chars) | HTTP `400`, `status="error"` | Passed (`400`, `error`) |
| Long multi-sentence chunking (`> 9,000` chars & live `> 900` chars French) | Splits at sentence boundaries `<= 4000` chars and translates cleanly | Passed (`200`, `translation_used=True`) |
| Invalid JSON & non-string / non-object payloads | HTTP `400`, friendly JSON error | Passed (`400`) |
| Emoji / numbers / punctuation only (`"🔥🔥📰 12345 !!! \u200b"`) | HTTP `400`, `status="empty_input"` | Passed (`400`, `empty_input`) |
| English text containing emojis (`📰 ... ✅`) | Strips emojis/noise for detection, classifies cleanly | Passed (`200`, `code="en"`) |
| Mixed-language text (English + Tamil) | Uses dominant language and adds mixed-language warning | Passed (`200`, warning present) |
| Unsupported / unrecognized language (`"xx"`) | HTTP `400`, `status="unsupported_language"` | Passed (`400`, `unsupported_language`) |
| Simulated complete translation failure (all providers fail) | HTTP `503`, `status="translation_failed"`, `prediction=None` (does not feed foreign text to English model) | Passed (`503`, `translation_failed`) |

---

## 3. Regression & Security Results (`test_regression_ocr_url_dashboard_and_auth` — PASSED)

- **Auth & Session Flow:** `/register`, `/login`, `/history`, `/history/delete/<id>`, and `/logout` all worked; post-logout `/predict` returned `401` and `/history` redirected (`302`).
- **Detect UI & JS:** `/detect` returned `200`; `node --check static/js/main.js` exited `0` (`JS SYNTAX OK`).
- **Image Upload & OCR (`POST /analyze-image`):**
  - English PNG screenshot: `200`, OCR ran with installed packs (`eng`, `hin`, `kan`), `translation_used=False`.
  - French PNG screenshot: `200`, `detected_language="fr"`, `translation_used=True`.
  - Earlier validation checks confirmed blank images, `.txt` files, corrupt bytes, and `> 5 MB` uploads return `400`.
  - **Installed Tesseract packs:** `eng`, `hin`, `kan`, `osd`. Missing packs (`tam`, `tel`, `mal`, `ben`, `kor`, `fra`, `spa`) must be added to `C:\Users\reema\AppData\Local\Programs\Tesseract-OCR\tessdata\` for native-script OCR in those languages.
- **URL Analysis (`POST /analyze-url`):**
  - SSRF blocks (`http://127.0.0.1:5000`, `http://localhost:5000`) returned `400`.
  - Public English URL (`https://en.wikipedia.org/wiki/Artificial_intelligence`): `200`, `code="en"`, `translation_used=False`.
  - Public Tamil URL (`https://ta.wikipedia.org/wiki/%E0%AE%A8%E0%AE%BF%E0%AE%B2%E0%AE%BE`): `200`, `code="ta"`, `translation_used=True` (decoded UTF-8 cleanly; resolved initial `400` bug by switching `google_gtx` fallback from `GET` to `POST` so long URL-encoded Tamil chunks do not exceed URI limits).
- **Logs & Browser Console Check:**
  - **Flask logs:** Checked running server logs—clean startup with no unhandled exceptions (only the expected startup warning while `model/*.pkl` are not yet generated).
  - **Live Chrome DevTools console:** Could not attach via `chrome_devtools` because Chrome remote debugging (`DevToolsActivePort` via `chrome://inspect/#remote-debugging`) is not enabled on this machine; JS syntax was verified via `node --check static/js/main.js`.

---

## 4. Known Limitations
1. **Machine Translation Errors:** Idioms, sarcasm, political nuance, and regional phrasing can lose meaning or shift tone during translation before reaching the English classifier.
2. **ISOT Dataset Bias:** When trained on ISOT (`Fake.csv` / `True.csv`), the classifier reflects US political and Reuters-style news distributions from that dataset's collection period and is not calibrated on regional Tamil/Hindi/Korean/etc. news outlets.
3. **Short Text Ambiguity:** Very short headlines or snippets (`< 20` words) have insufficient context for reliable language detection and TF-IDF classification.
4. **OCR Language Packs:** Currently only `eng`, `hin`, and `kan` Tesseract packs are installed locally; non-Latin screenshots in Tamil, Telugu, Malayalam, Bengali, or Korean require installing their `.traineddata` packs.
5. **Internet Dependency & Rate Limits:** Translation requires internet access; free public translation endpoints (`GoogleTranslator`, `MyMemoryTranslator`) impose strict rate limits (`TooManyRequests`), which is why multi-provider fallback and caching are used.

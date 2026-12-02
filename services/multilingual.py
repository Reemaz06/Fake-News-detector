"""
TruthCheck / VeriNews AI – Multilingual Detection & Translation Service

Provides a single shared entry point (`analyze_multilingual_text`) used by text,
OCR, and URL analysis flows:
1. Validates raw input (empty, whitespace, numbers/emojis-only, max length).
2. Detects language deterministically with langdetect + Unicode script heuristics.
3. Sends English text directly to the existing ML model (never translates English).
4. Translates non-English text in sentence-boundary chunks (GoogleTranslator primary,
   MyMemoryTranslator fallback) with timeouts, retries, and an in-memory LRU cache.
5. Returns prediction + structured multilingual metadata in a backward-compatible format.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import hashlib
import re
import threading
import time
import unicodedata

from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.exceptions import LanguageNotSupportedException, TooManyRequests
from langdetect import DetectorFactory, LangDetectException, detect_langs
import requests

# Make langdetect deterministic across runs.
DetectorFactory.seed = 0

MAX_TEXT_LENGTH = 50000
DEFAULT_MIN_WORDS = 20
GOOGLE_CHUNK_SIZE = 4000
MYMEMORY_CHUNK_SIZE = 450
TRANSLATION_TIMEOUT_SECONDS = 8.0
MAX_CACHE_ENTRIES = 500

# Zero-width / directional formatting characters to strip during analysis only.
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f\u202a-\u202e]")
URL_STRIP_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥\n])\s+")

# Primary languages required by the application.
PRIMARY_LANGUAGES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "ko": "Korean",
    "fr": "French",
    "es": "Spanish",
}

# Additional common languages for graceful handling when encountered.
EXTRA_LANGUAGE_NAMES = {
    "mr": "Marathi",
    "ne": "Nepali",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ja": "Japanese",
    "ar": "Arabic",
    "ur": "Urdu",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "nl": "Dutch",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "th": "Thai",
}

ALL_LANGUAGE_NAMES = {**EXTRA_LANGUAGE_NAMES, **PRIMARY_LANGUAGES}

# MyMemory requires region-qualified language pairs and does not accept "auto".
MYMEMORY_LOCALE_MAP = {
    "ta": "ta-IN",
    "hi": "hi-IN",
    "te": "te-IN",
    "ml": "ml-IN",
    "kn": "kn-IN",
    "bn": "bn-IN",
    "ko": "ko-KR",
    "fr": "fr-FR",
    "es": "es-ES",
    "mr": "mr-IN",
    "ne": "ne-NP",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-PT",
    "ru": "ru-RU",
    "ja": "ja-JP",
    "ar": "ar-SA",
    "ur": "ur-PK",
    "pa": "pa-IN",
    "gu": "gu-IN",
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "nl": "nl-NL",
    "tr": "tr-TR",
    "vi": "vi-VN",
    "id": "id-ID",
    "th": "th-TH",
}

# Unicode script codepoint ranges for short-text fallback and cross-checking.
SCRIPT_RANGES = [
    ("ta", (0x0B80, 0x0BFF)),
    ("te", (0x0C00, 0x0C7F)),
    ("ml", (0x0D00, 0x0D7F)),
    ("kn", (0x0C80, 0x0CFF)),
    ("bn", (0x0980, 0x09FF)),
    ("devanagari", (0x0900, 0x097F)),
    ("ko", (0xAC00, 0xD7AF)),
    ("ko", (0x1100, 0x11FF)),
    ("ko", (0x3130, 0x318F)),
    ("ar", (0x0600, 0x06FF)),
    ("cyrillic", (0x0400, 0x04FF)),
    ("latin", (0x0041, 0x024F)),
]

# Thread-safe bounded in-memory translation cache: sha256 -> (translated_text, provider)
_TRANSLATION_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()
_PROVIDER_COOLDOWN_UNTIL = {"google": 0.0, "mymemory": 0.0}
_RATE_LIMIT_COOLDOWN_SECONDS = 60.0

try:
    _GOOGLE_SUPPORTED_CODES = frozenset(
        GoogleTranslator(source="auto", target="en").get_supported_languages(as_dict=True).values()
    )
except Exception:
    _GOOGLE_SUPPORTED_CODES = frozenset(ALL_LANGUAGE_NAMES.keys())


def _build_response(
    *,
    status,
    original_text,
    prediction=None,
    confidence=None,
    detected_language=None,
    translation_used=False,
    translated_text=None,
    translation_provider=None,
    warnings=None,
    error=None,
):
    """Build a consistent, backward-compatible response dictionary."""
    payload = {
        "label": prediction,
        "prediction": prediction,
        "confidence": confidence,
        "original_text": original_text,
        "detected_language": detected_language,
        "translation_used": translation_used,
        "translated_text": translated_text,
        "translation_provider": translation_provider,
        "status": status,
        "warnings": warnings or [],
    }
    if error:
        payload["error"] = error
    return payload


def _normalize_for_detection(text):
    """Remove zero-width chars and URLs for cleaner language detection without mutating original."""
    cleaned = ZERO_WIDTH_RE.sub("", text)
    cleaned = URL_STRIP_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _count_letters_and_scripts(text):
    """Count total letter characters and group them by Unicode script."""
    script_counts = {}
    total_letters = 0

    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        total_letters += 1
        cp = ord(ch)
        matched = "other"
        for script_name, (start, end) in SCRIPT_RANGES:
            if start <= cp <= end:
                matched = script_name
                break
        script_counts[matched] = script_counts.get(matched, 0) + 1

    return total_letters, script_counts


def detect_language_with_fallback(text):
    """
    Detect language using langdetect + Unicode script heuristics.
    Returns (code, name, confidence, warnings_list).
    """
    warnings = []
    probe = _normalize_for_detection(text)
    total_letters, script_counts = _count_letters_and_scripts(probe)

    if total_letters == 0:
        return "unknown", "Language not detected", 0.0, warnings

    # Check whether multiple scripts appear meaningfully in the input.
    sorted_scripts = sorted(script_counts.items(), key=lambda item: item[1], reverse=True)
    dominant_script, dominant_count = sorted_scripts[0]
    dominant_share = dominant_count / total_letters

    is_mixed = False
    if len(sorted_scripts) > 1:
        second_script, second_count = sorted_scripts[1]
        if dominant_share < 0.85 and (second_count / total_letters) >= 0.15 and second_count >= 3:
            is_mixed = True

    # Run langdetect deterministically.
    langdetect_top = None
    langdetect_probs = []
    try:
        langdetect_probs = detect_langs(probe)
        if langdetect_probs:
            langdetect_top = langdetect_probs[0]
            if (
                not is_mixed
                and len(langdetect_probs) > 1
                and langdetect_probs[0].prob < 0.80
                and langdetect_probs[1].prob >= 0.20
            ):
                is_mixed = True
    except LangDetectException:
        langdetect_top = None

    if is_mixed:
        warnings.append("Mixed-language text detected; using the dominant language.")

    # Resolve language code using script cross-check + langdetect.
    code = "unknown"
    conf = 0.0

    if dominant_script in ("ta", "te", "ml", "kn", "bn", "ko"):
        code = dominant_script
        if langdetect_top and langdetect_top.lang == dominant_script:
            conf = round(float(langdetect_top.prob), 4)
        else:
            conf = round(dominant_share, 4)
    elif dominant_script == "devanagari":
        # Devanagari is shared by Hindi, Marathi, and Nepali; avoid over-claiming.
        if langdetect_top and langdetect_top.lang in ("hi", "mr", "ne"):
            code = langdetect_top.lang
            conf = round(float(langdetect_top.prob), 4)
            if code == "hi" and len(probe.split()) < 10:
                warnings.append(
                    "Devanagari script is shared by Hindi, Marathi, and Nepali; "
                    "detected as Hindi with limited context."
                )
        else:
            code = "hi"
            conf = round(dominant_share * 0.8, 4)
            warnings.append(
                "Devanagari script is shared by Hindi, Marathi, and Nepali; "
                "assuming Hindi for translation."
            )
    else:
        if langdetect_top and float(langdetect_top.prob) >= 0.35:
            code = langdetect_top.lang
            conf = round(float(langdetect_top.prob), 4)
        else:
            code = "unknown"
            conf = 0.0

    # Flag short / low-confidence detections.
    word_count = len(probe.split())
    if word_count < 6 or (conf > 0 and conf < 0.70):
        warnings.append(
            "Input is very short or ambiguous; language detection confidence may be low."
        )

    name = ALL_LANGUAGE_NAMES.get(
        code,
        code.upper() if code != "unknown" else "Language not detected",
    )
    return code, name, conf, warnings


def _split_into_chunks(text, max_chars):
    """Split text into chunks up to max_chars, preferring sentence boundaries."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return [stripped] if stripped else []

    sentences = SENTENCE_SPLIT_RE.split(stripped)
    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Break an overly long sentence on whitespace (or hard-slice if no spaces).
            words = sentence.split(" ")
            sub = ""
            for word in words:
                if len(word) > max_chars:
                    if sub:
                        chunks.append(sub)
                        sub = ""
                    for idx in range(0, len(word), max_chars):
                        chunks.append(word[idx : idx + max_chars])
                elif not sub:
                    sub = word
                elif len(sub) + 1 + len(word) <= max_chars:
                    sub = f"{sub} {word}"
                else:
                    chunks.append(sub)
                    sub = word
            if sub:
                chunks.append(sub)
            continue

        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def _run_with_timeout(fn, timeout_seconds=TRANSLATION_TIMEOUT_SECONDS):
    """Execute a callable with a hard timeout so hung network calls do not block."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        raise TimeoutError("Translation request timed out.") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _translate_via_google(text, source_code):
    """Translate text in ~4000-char sentence chunks using GoogleTranslator."""
    chunks = _split_into_chunks(text, GOOGLE_CHUNK_SIZE)
    translated_parts = []

    for chunk in chunks:
        last_error = None
        for attempt in range(2):
            try:
                translator = GoogleTranslator(source=source_code, target="en")
                translated = _run_with_timeout(lambda c=chunk, t=translator: t.translate(c))
                if not translated:
                    raise ValueError("Empty translation returned by GoogleTranslator.")
                translated_parts.append(translated.strip())
                last_error = None
                break
            except (LanguageNotSupportedException, TooManyRequests):
                raise
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
        if last_error is not None:
            raise last_error

    return " ".join(translated_parts)


def _translate_via_mymemory(text, source_code):
    """Fallback translation using MyMemoryTranslator in <=450-char chunks."""
    locale_code = MYMEMORY_LOCALE_MAP.get(source_code)
    if not locale_code:
        raise LanguageNotSupportedException(
            f"MyMemoryTranslator does not have a locale mapping for '{source_code}'."
        )

    chunks = _split_into_chunks(text, MYMEMORY_CHUNK_SIZE)
    translated_parts = []

    for chunk in chunks:
        last_error = None
        for attempt in range(2):
            try:
                translator = MyMemoryTranslator(source=locale_code, target="en-GB")
                translated = _run_with_timeout(lambda c=chunk, t=translator: t.translate(c))
                if not translated:
                    raise ValueError("Empty translation returned by MyMemoryTranslator.")
                translated_parts.append(translated.strip())
                last_error = None
                break
            except LanguageNotSupportedException:
                raise
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
        if last_error is not None:
            raise last_error

    return " ".join(translated_parts)


def _translate_via_google_gtx(text, source_code):
    """Secondary Google Translate JSON fallback in ~4000-char chunks using POST to avoid URI length limits."""
    chunks = _split_into_chunks(text, GOOGLE_CHUNK_SIZE)
    translated_parts = []

    for chunk in chunks:
        last_error = None
        for attempt in range(2):
            try:
                response = requests.post(
                    "https://translate.googleapis.com/translate_a/single",
                    params={
                        "client": "gtx",
                        "sl": source_code,
                        "tl": "en",
                        "dt": "t",
                    },
                    data={"q": chunk},
                    timeout=TRANSLATION_TIMEOUT_SECONDS,
                )
                if response.status_code == 429:
                    raise TooManyRequests()
                response.raise_for_status()
                payload = response.json()
                segments = payload[0] if isinstance(payload, list) and payload else []
                joined = "".join(seg[0] for seg in segments if isinstance(seg, list) and seg and seg[0])
                if not joined.strip():
                    raise ValueError("Empty translation returned by Google GTX.")
                translated_parts.append(joined.strip())
                last_error = None
                break
            except TooManyRequests:
                raise
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
        if last_error is not None:
            raise last_error

    return " ".join(translated_parts)


def _translate_to_english(text, source_code):
    """
    Translate non-English text to English using cache -> GoogleTranslator ->
    MyMemoryTranslator -> Google GTX JSON fallback.
    Returns (translated_text, provider, error_status, error_message).
    """
    if source_code not in _GOOGLE_SUPPORTED_CODES and source_code not in MYMEMORY_LOCALE_MAP:
        return (
            None,
            None,
            "unsupported_language",
            f"Language '{source_code}' is not supported for translation.",
        )

    cache_key = hashlib.sha256(f"{source_code}::{text}".encode("utf-8")).hexdigest()
    with _CACHE_LOCK:
        cached = _TRANSLATION_CACHE.get(cache_key)
        if cached is not None:
            _TRANSLATION_CACHE.move_to_end(cache_key)
            return cached[0], cached[1], None, None

    now = time.monotonic()
    google_unsupported = False
    translated = None
    provider = None

    if now >= _PROVIDER_COOLDOWN_UNTIL["google"]:
        try:
            translated = _translate_via_google(text, source_code)
            provider = "google"
        except LanguageNotSupportedException:
            google_unsupported = True
        except TooManyRequests:
            _PROVIDER_COOLDOWN_UNTIL["google"] = time.monotonic() + _RATE_LIMIT_COOLDOWN_SECONDS
        except Exception:
            pass

    if translated is None and now >= _PROVIDER_COOLDOWN_UNTIL["mymemory"]:
        try:
            translated = _translate_via_mymemory(text, source_code)
            provider = "mymemory"
        except LanguageNotSupportedException:
            if google_unsupported:
                return (
                    None,
                    None,
                    "unsupported_language",
                    f"Language '{source_code}' is not supported for translation.",
                )
        except TooManyRequests:
            _PROVIDER_COOLDOWN_UNTIL["mymemory"] = time.monotonic() + _RATE_LIMIT_COOLDOWN_SECONDS
        except Exception:
            pass

    if translated is None:
        try:
            translated = _translate_via_google_gtx(text, source_code)
            provider = "google_gtx"
        except LanguageNotSupportedException:
            return (
                None,
                None,
                "unsupported_language",
                f"Language '{source_code}' is not supported for translation.",
            )
        except Exception:
            return (
                None,
                None,
                "translation_failed",
                "Translation failed. An internet connection is required and translation "
                "providers may be temporarily rate-limited. Please try again later.",
            )

    with _CACHE_LOCK:
        _TRANSLATION_CACHE[cache_key] = (translated, provider)
        _TRANSLATION_CACHE.move_to_end(cache_key)
        while len(_TRANSLATION_CACHE) > MAX_CACHE_ENTRIES:
            _TRANSLATION_CACHE.popitem(last=False)

    return translated, provider, None, None


def analyze_multilingual_text(
    raw_text,
    predict_fn,
    min_word_count=DEFAULT_MIN_WORDS,
    max_text_length=MAX_TEXT_LENGTH,
    source_lang="auto",
):
    """
    Shared multilingual pipeline for text, OCR, and URL analysis flows.

    Returns (response_dict, http_status_code).
    """
    if not isinstance(raw_text, str):
        return (
            _build_response(
                status="error",
                original_text="",
                error="Invalid text input. Expected a UTF-8 string.",
            ),
            400,
        )

    trimmed = ZERO_WIDTH_RE.sub("", raw_text).strip()
    if not trimmed:
        return (
            _build_response(
                status="empty_input",
                original_text=raw_text,
                error=f"Please enter at least {min_word_count} words for a reliable result.",
            ),
            400,
        )

    if len(raw_text) > max_text_length:
        return (
            _build_response(
                status="error",
                original_text=raw_text,
                error=f"Text is too long. Please limit input to {max_text_length} characters.",
            ),
            400,
        )

    total_letters, _ = _count_letters_and_scripts(_normalize_for_detection(trimmed))
    if total_letters == 0:
        return (
            _build_response(
                status="empty_input",
                original_text=raw_text,
                error="Please enter readable news text (numbers, punctuation, or emojis alone cannot be analyzed).",
            ),
            400,
        )

    requested_lang = (source_lang or "auto").strip().lower() if isinstance(source_lang, str) else "auto"
    if requested_lang != "auto" and requested_lang in ALL_LANGUAGE_NAMES:
        lang_code = requested_lang
        lang_name = ALL_LANGUAGE_NAMES[requested_lang]
        lang_conf = 1.0
        warnings = []
    else:
        lang_code, lang_name, lang_conf, warnings = detect_language_with_fallback(trimmed)

    detected_language = {
        "code": lang_code,
        "name": lang_name,
        "confidence": lang_conf,
    }

    if lang_code == "unknown":
        return (
            _build_response(
                status="unsupported_language",
                original_text=raw_text,
                detected_language=detected_language,
                warnings=warnings,
                error="Could not detect the language of the input text.",
            ),
            400,
        )

    # English goes directly to the existing model without translation.
    if lang_code == "en":
        if len(trimmed.split()) < min_word_count:
            return (
                _build_response(
                    status="too_short",
                    original_text=raw_text,
                    detected_language=detected_language,
                    translation_used=False,
                    translated_text=None,
                    translation_provider=None,
                    warnings=warnings,
                    error=f"Please enter at least {min_word_count} words for a reliable result.",
                ),
                400,
            )

        label, confidence, model_error = predict_fn(trimmed)
        if model_error:
            return (
                _build_response(
                    status="too_short",
                    original_text=raw_text,
                    detected_language=detected_language,
                    translation_used=False,
                    translated_text=None,
                    translation_provider=None,
                    warnings=warnings,
                    error=model_error,
                ),
                400,
            )

        return (
            _build_response(
                status="ok",
                original_text=raw_text,
                prediction=label,
                confidence=confidence,
                detected_language=detected_language,
                translation_used=False,
                translated_text=None,
                translation_provider=None,
                warnings=warnings,
            ),
            200,
        )

    # Non-English: translate to English first; never feed untranslated foreign text to the ISOT model.
    translated_text, provider, err_status, err_msg = _translate_to_english(trimmed, lang_code)
    if err_status is not None:
        http_code = 503 if err_status == "translation_failed" else 400
        return (
            _build_response(
                status=err_status,
                original_text=raw_text,
                detected_language=detected_language,
                translation_used=False,
                translated_text=None,
                translation_provider=None,
                warnings=warnings,
                error=err_msg,
            ),
            http_code,
        )

    warnings.append(
        "Translation-assisted prediction; accuracy may be lower than for English text."
    )

    if len(translated_text.split()) < min_word_count:
        return (
            _build_response(
                status="too_short",
                original_text=raw_text,
                detected_language=detected_language,
                translation_used=True,
                translated_text=translated_text,
                translation_provider=provider,
                warnings=warnings,
                error=f"Please enter at least {min_word_count} words for a reliable result.",
            ),
            400,
        )

    label, confidence, model_error = predict_fn(translated_text)
    if model_error:
        return (
            _build_response(
                status="too_short",
                original_text=raw_text,
                detected_language=detected_language,
                translation_used=True,
                translated_text=translated_text,
                translation_provider=provider,
                warnings=warnings,
                error=model_error,
            ),
            400,
        )

    return (
        _build_response(
            status="ok",
            original_text=raw_text,
            prediction=label,
            confidence=confidence,
            detected_language=detected_language,
            translation_used=True,
            translated_text=translated_text,
            translation_provider=provider,
            warnings=warnings,
        ),
        200,
    )

"""
TruthCheck / VeriNews AI – Image OCR Extraction Service

Uses Pillow + pytesseract to validate uploaded news screenshots/images and
extract readable text while gracefully handling missing Tesseract binaries,
missing language packs, oversized/invalid uploads, and empty/garbage OCR output.
"""

import io
import os
import shutil
import unicodedata

from PIL import Image, UnidentifiedImageError
import pytesseract

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_OCR_LANGUAGES = ["eng", "tam", "hin", "tel", "mal", "kan", "ben", "kor", "fra", "spa"]

COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Tesseract-OCR", "tesseract.exe"),
]

TESSERACT_INSTALL_HINT = (
    "Tesseract OCR is not installed or not found. On Windows, install Tesseract OCR "
    "(e.g. from UB-Mannheim/tesseract releases) and add it to PATH or set TESSERACT_CMD."
)


def _find_tesseract_binary():
    """Locate tesseract executable from env var, PATH, or common Windows paths."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and os.path.exists(env_cmd):
        return env_cmd

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    for candidate in COMMON_TESSERACT_PATHS:
        if candidate and os.path.exists(candidate):
            return candidate

    return None


def _get_configured_languages():
    """Read desired OCR language codes from OCR_LANGUAGES env var or default list."""
    raw = os.environ.get("OCR_LANGUAGES", "").strip()
    if not raw:
        return list(DEFAULT_OCR_LANGUAGES)

    parts = [part.strip().lower() for part in raw.replace("+", ",").split(",") if part.strip()]
    return parts or list(DEFAULT_OCR_LANGUAGES)


def _resolve_ocr_languages():
    """
    Configure pytesseract binary and intersect desired languages with installed packs.
    Returns (lang_string, selected_langs, missing_langs, error_message).
    """
    tesseract_cmd = _find_tesseract_binary()
    if not tesseract_cmd:
        return None, [], [], TESSERACT_INSTALL_HINT

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        return None, [], [], f"Unable to query Tesseract language packs: {exc}"

    desired = _get_configured_languages()
    selected = [lang for lang in desired if lang in installed]
    missing = [lang for lang in desired if lang not in installed]

    if not selected:
        if "eng" in installed:
            selected = ["eng"]
        else:
            fallback = sorted(lang for lang in installed if lang != "osd")
            if not fallback:
                return None, [], missing, "No usable Tesseract language packs are installed."
            selected = [fallback[0]]

    return "+".join(selected), selected, missing, None


def _is_readable_ocr_text(text):
    """
    Check that OCR output contains enough real letter characters and is not mostly noise.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False

    letters = sum(1 for ch in stripped if unicodedata.category(ch).startswith("L"))
    non_space = sum(1 for ch in stripped if not ch.isspace())

    if letters < 15 or non_space == 0:
        return False

    if (letters / non_space) < 0.35:
        return False

    return True


def extract_text_from_image(file_storage):
    """
    Validate an uploaded image FileStorage and extract text via Tesseract OCR.
    Returns (extracted_text, ocr_warnings, meta_dict, error_message, http_status).
    """
    if file_storage is None or not getattr(file_storage, "filename", ""):
        return None, [], {}, "Please select an image file to analyze.", 400

    filename = file_storage.filename.strip()
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return (
            None,
            [],
            {},
            "Unsupported image format. Please upload a PNG, JPG, JPEG, or WEBP file.",
            400,
        )

    raw_bytes = file_storage.read(MAX_IMAGE_BYTES + 1)
    if not raw_bytes:
        return None, [], {}, "The uploaded image file is empty.", 400

    if len(raw_bytes) > MAX_IMAGE_BYTES:
        return None, [], {}, "Image file is too large. Maximum allowed size is 5 MB.", 400

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            None,
            [],
            {},
            "Invalid or corrupted image file. Please upload a valid PNG, JPG, or WEBP image.",
            400,
        )

    lang_string, selected_langs, missing_langs, setup_error = _resolve_ocr_languages()
    if setup_error:
        return None, [], {}, setup_error, 503

    try:
        extracted = pytesseract.image_to_string(rgb_img, lang=lang_string, timeout=15)
    except RuntimeError:
        return None, [], {}, "OCR processing timed out on this image. Please try a smaller or clearer image.", 504
    except pytesseract.TesseractError as exc:
        return None, [], {}, f"OCR failed while reading the image: {exc}", 500
    except Exception:
        return None, [], {}, "Unexpected error while running OCR on the image.", 500

    extracted = " ".join((extracted or "").split())
    if not _is_readable_ocr_text(extracted):
        return (
            None,
            [],
            {"ocr_languages_used": selected_langs, "ocr_missing_languages": missing_langs},
            "Could not extract readable text from this image. Please upload a clearer image or crop around the article text.",
            400,
        )

    warnings = []
    if missing_langs:
        warnings.append(
            f"OCR ran with installed packs ({', '.join(selected_langs)}); "
            f"missing packs: {', '.join(missing_langs)}."
        )

    meta = {
        "ocr_languages_used": selected_langs,
        "ocr_missing_languages": missing_langs,
    }
    return extracted, warnings, meta, None, 200

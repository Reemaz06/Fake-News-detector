"""
TruthCheck / VeriNews AI – Document File Upload & Text Extraction Service

Supports .txt, .md, .csv, .pdf, and .docx uploads up to 5 MB:
- Validates extension and content type
- Saves safely using werkzeug.utils.secure_filename() in a temporary directory
  and deletes the temporary file immediately after processing
- Auto-detects text encodings (UTF-8 first, then charset-normalizer / chardet)
- Extracts text from PDFs via pypdf (with optional OCR fallback for scanned pages
  when Tesseract is installed, and friendly errors for password-protected/scanned PDFs)
- Extracts text from DOCX paragraphs and tables via python-docx
"""

import csv
import io
import os
import shutil
import tempfile
import unicodedata
import zipfile

from charset_normalizer import from_bytes as cn_from_bytes
import docx
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError
import pytesseract
from werkzeug.utils import secure_filename

from services.ocr_service import _resolve_ocr_languages

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_FILE_EXTENSIONS = {".txt", ".md", ".csv", ".pdf", ".docx"}

ALLOWED_MIME_BY_EXT = {
    ".txt": {"text/plain", "application/octet-stream", ""},
    ".md": {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream", ""},
    ".csv": {"text/csv", "application/csv", "application/vnd.ms-excel", "text/plain", "application/octet-stream", ""},
    ".pdf": {"application/pdf", "application/x-pdf", "application/octet-stream", ""},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
        "",
    },
}


def _decode_text_bytes(raw_bytes):
    """Decode plain text bytes using UTF-8 first, then charset-normalizer fallback."""
    for encoding in ("utf-8-sig", "utf-8", "utf-16"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    best = cn_from_bytes(raw_bytes).best()
    if best is not None:
        return str(best)

    return raw_bytes.decode("utf-8", errors="replace")


def _extract_from_txt_or_md(file_path):
    """Read .txt or .md file with UTF-8 / charset detection."""
    with open(file_path, "rb") as fh:
        raw_bytes = fh.read()
    return _decode_text_bytes(raw_bytes), []


def _extract_from_csv(file_path):
    """Read .csv file and join non-empty cells into readable sentences."""
    with open(file_path, "rb") as fh:
        raw_bytes = fh.read()
    decoded = _decode_text_bytes(raw_bytes)
    reader = csv.reader(io.StringIO(decoded))
    rows_text = []
    for row in reader:
        cells = [" ".join(cell.split()) for cell in row if cell and cell.strip()]
        if cells:
            rows_text.append(" ".join(cells))
    return "\n".join(rows_text), []


def _has_readable_letters(text):
    """Return True if extracted text contains meaningful letter characters."""
    letters = sum(1 for ch in (text or "") if unicodedata.category(ch).startswith("L"))
    return letters >= 10


def _try_ocr_pdf_images(reader):
    """
    Attempt OCR on embedded images inside a scanned PDF only when Tesseract is installed.
    Returns (ocr_text, ocr_warnings) or ("", []).
    """
    lang_string, selected_langs, _, setup_err = _resolve_ocr_languages()
    if setup_err:
        return "", []

    ocr_chunks = []
    for page in reader.pages[:5]:
        try:
            images = list(getattr(page, "images", []))
        except Exception:
            images = []

        for img_file in images[:3]:
            try:
                with Image.open(io.BytesIO(img_file.data)) as img:
                    rgb = img.convert("RGB")
                text = pytesseract.image_to_string(rgb, lang=lang_string, timeout=10)
                if text and text.strip():
                    ocr_chunks.append(" ".join(text.split()))
            except Exception:
                continue

    joined = " ".join(ocr_chunks).strip()
    if _has_readable_letters(joined):
        return joined, [f"Scanned PDF detected; extracted text via OCR ({', '.join(selected_langs)})."]
    return "", []


def _extract_from_pdf(file_path):
    """
    Extract text from PDF via pypdf; handle encrypted, corrupted, and scanned PDFs.
    Returns (text, warnings, error_message, http_status).
    """
    with open(file_path, "rb") as fh:
        magic = fh.read(5)
    if magic != b"%PDF-":
        return None, [], "Invalid or corrupted PDF file.", 400

    try:
        reader = PdfReader(file_path)
    except (PdfReadError, Exception):
        return None, [], "Could not read this PDF file. It may be corrupted or invalid.", 400

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                return (
                    None,
                    [],
                    "This PDF is password-protected and cannot be read. Please upload an unlocked PDF.",
                    400,
                )
        except Exception:
            return (
                None,
                [],
                "This PDF is password-protected and cannot be read. Please upload an unlocked PDF.",
                400,
            )

    page_texts = []
    try:
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                page_texts.append(txt.strip())
    except FileNotDecryptedError:
        return (
            None,
            [],
            "This PDF is password-protected and cannot be read. Please upload an unlocked PDF.",
            400,
        )
    except Exception:
        return None, [], "Could not extract text from this PDF file. It may be corrupted.", 400

    combined = "\n".join(page_texts).strip()
    if _has_readable_letters(combined):
        return combined, [], None, 200

    # No extractable text -> check if embedded scanned page images can be OCR'd.
    ocr_text, ocr_warnings = _try_ocr_pdf_images(reader)
    if ocr_text:
        return ocr_text, ocr_warnings, None, 200

    return (
        None,
        [],
        "This PDF has no extractable text (it appears to be scanned or image-only). "
        "Please upload a text-based PDF or a screenshot image.",
        400,
    )


def _extract_from_docx(file_path):
    """
    Extract text from DOCX paragraphs and tables via python-docx.
    Returns (text, warnings, error_message, http_status).
    """
    if not zipfile.is_zipfile(file_path):
        return None, [], "Invalid or corrupted DOCX file.", 400

    try:
        document = docx.Document(file_path)
        parts = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if row_cells:
                    parts.append(" ".join(row_cells))
        combined = "\n".join(parts).strip()
    except Exception:
        return None, [], "Could not read this DOCX file. It may be corrupted or invalid.", 400

    if not _has_readable_letters(combined):
        return None, [], "The uploaded DOCX file contains no readable text.", 400

    return combined, [], None, 200


def extract_text_from_file(file_storage, max_text_length=50000):
    """
    Validate uploaded document file, save to a secure temp directory, extract text,
    truncate cleanly if > max_text_length, and always delete the temp file.

    Returns (extracted_text, safe_filename, warnings, error_message, http_status).
    """
    if file_storage is None or not getattr(file_storage, "filename", ""):
        return None, None, [], "Please choose a file to upload (.txt, .pdf, .docx, .md, or .csv).", 400

    safe_name = secure_filename(file_storage.filename)
    if not safe_name:
        return None, None, [], "Invalid filename. Please rename the file and try again.", 400

    _, ext = os.path.splitext(safe_name.lower())
    if ext not in ALLOWED_FILE_EXTENSIONS:
        return (
            None,
            safe_name,
            [],
            "Unsupported file type. Allowed formats: .txt, .pdf, .docx, .md, and .csv.",
            400,
        )

    mimetype = (getattr(file_storage, "mimetype", "") or "").split(";")[0].strip().lower()
    if mimetype not in ALLOWED_MIME_BY_EXT[ext]:
        return (
            None,
            safe_name,
            [],
            f"File content type '{mimetype}' does not match the '{ext}' extension.",
            400,
        )

    raw_bytes = file_storage.read(MAX_FILE_BYTES + 1)
    if not raw_bytes:
        return None, safe_name, [], "The uploaded file is empty.", 400

    if len(raw_bytes) > MAX_FILE_BYTES:
        return None, safe_name, [], "File is too large. Maximum allowed size is 5 MB.", 400

    temp_dir = tempfile.mkdtemp(prefix="verinews_upload_")
    temp_path = os.path.join(temp_dir, safe_name)
    try:
        with open(temp_path, "wb") as fh:
            fh.write(raw_bytes)

        warnings = []
        if ext in (".txt", ".md"):
            extracted, warnings = _extract_from_txt_or_md(temp_path)
            err_msg, status = None, 200
        elif ext == ".csv":
            extracted, warnings = _extract_from_csv(temp_path)
            err_msg, status = None, 200
        elif ext == ".pdf":
            extracted, warnings, err_msg, status = _extract_from_pdf(temp_path)
        else:
            extracted, warnings, err_msg, status = _extract_from_docx(temp_path)

        if err_msg:
            return None, safe_name, warnings, err_msg, status

        extracted = " ".join((extracted or "").split())
        if not _has_readable_letters(extracted):
            return None, safe_name, warnings, "The uploaded file contains no readable text.", 400

        if len(extracted) > max_text_length:
            extracted = extracted[:max_text_length].rsplit(" ", 1)[0]
            warnings.append(
                f"Extracted file text was truncated to {max_text_length} characters for analysis."
            )

        return extracted, safe_name, warnings, None, 200
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

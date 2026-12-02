"""
TruthCheck / VeriNews AI – Offline PDF Report Generation Service

Generates clean, structured PDF analysis reports locally using ReportLab.
Supports English and multilingual scripts (Indic scripts via Windows Nirmala UI,
Korean via Malgun Gothic, and Latin scripts via Segoe UI / Helvetica fallback).
Never sends user data to any external service.
"""

from datetime import datetime
from html import escape
import io
import os
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_NAME = "TruthCheck – Fake News Detector (VeriNews AI)"
MAX_EXCERPT_CHARS = 2500

_FONTS_REGISTERED = False
_AVAILABLE_FONTS = {
    "latin": "Helvetica",
    "latin_bold": "Helvetica-Bold",
    "indic": None,
    "korean": None,
}

_FONT_CANDIDATES = [
    ("latin", r"C:\Windows\Fonts\segoeui.ttf", {}, "TruthCheckSegoeUI"),
    ("latin_bold", r"C:\Windows\Fonts\segoeuib.ttf", {}, "TruthCheckSegoeUIBold"),
    ("indic", r"C:\Windows\Fonts\Nirmala.ttc", {"subfontIndex": 0}, "TruthCheckNirmala"),
    ("korean", r"C:\Windows\Fonts\malgun.ttf", {}, "TruthCheckMalgun"),
]


def _ensure_fonts_registered():
    """Register Unicode TrueType fonts once when available on disk."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return

    for slot, path, kwargs, font_name in _FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            pdfmetrics.registerFont(TTFont(font_name, path, **kwargs))
            _AVAILABLE_FONTS[slot] = font_name
        except Exception:
            continue

    _FONTS_REGISTERED = True


def _pick_font_for_text(text, bold=False):
    """Select a font capable of rendering the script present in `text`."""
    _ensure_fonts_registered()
    if text:
        has_hangul = any(
            0xAC00 <= ord(ch) <= 0xD7AF or 0x1100 <= ord(ch) <= 0x11FF or 0x3130 <= ord(ch) <= 0x318F
            for ch in text
        )
        if has_hangul and _AVAILABLE_FONTS["korean"]:
            return _AVAILABLE_FONTS["korean"]

        has_indic = any(0x0900 <= ord(ch) <= 0x0D7F for ch in text)
        if has_indic and _AVAILABLE_FONTS["indic"]:
            return _AVAILABLE_FONTS["indic"]

    if bold:
        return _AVAILABLE_FONTS["latin_bold"]
    return _AVAILABLE_FONTS["latin"]


def _format_source_text(source_info):
    """Build clean source string without ever inventing missing names or domains."""
    if not isinstance(source_info, dict) or not source_info.get("available"):
        return "Source information unavailable"

    name = (source_info.get("name") or "").strip()
    domain = (source_info.get("domain") or "").strip()
    if name and domain:
        return f"Source: {name} | Domain: {domain}"
    if domain:
        return f"Domain: {domain}"
    if name:
        return f"Source: {name}"
    return "Source information unavailable"


def _format_excerpt(text, max_chars=MAX_EXCERPT_CHARS):
    """Normalize whitespace and create a readable excerpt if text is very long."""
    cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned:
        return "No text content provided."
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{clipped}...\n\n[Excerpt truncated at {max_chars} characters]"


def generate_prediction_report_pdf(report_data):
    """
    Generate a PDF report in memory for a completed TruthCheck prediction.

    Expected keys in `report_data`:
      - prediction / label: "Real" or "Fake"
      - confidence: float or None
      - original_text / text / extracted_text: str
      - detected_language: dict {"code": ..., "name": ...} or str
      - source_info: dict {"available": bool, "name": str|None, "domain": str|None} or None
      - translation_used: bool
      - translated_text: str or None
      - analyzed_at: str or None
    Returns raw PDF bytes.
    """
    _ensure_fonts_registered()

    raw_label = str(report_data.get("prediction") or report_data.get("label") or "").strip()
    verdict_upper = raw_label.upper() if raw_label.upper() in ("REAL", "FAKE") else "UNKNOWN"
    confidence = report_data.get("confidence")
    if isinstance(confidence, (int, float)):
        verdict_display = f"{verdict_upper} ({confidence:.2f}% confidence)"
    else:
        verdict_display = verdict_upper

    analyzed_at = str(report_data.get("analyzed_at") or "").strip()
    if not analyzed_at:
        analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lang_obj = report_data.get("detected_language")
    if isinstance(lang_obj, dict):
        lang_code = str(lang_obj.get("code") or "").strip().lower()
        lang_name = str(lang_obj.get("name") or "").strip()
        if not lang_name or lang_code == "unknown" or lang_name.lower() == "unknown":
            lang_display = "Language not detected"
        else:
            lang_display = lang_name
    elif isinstance(lang_obj, str) and lang_obj.strip():
        lang_display = lang_obj.strip()
    else:
        lang_display = "Language not detected"

    source_display = _format_source_text(report_data.get("source_info"))

    raw_text = (
        report_data.get("original_text")
        or report_data.get("extracted_text")
        or report_data.get("text")
        or ""
    )
    excerpt = _format_excerpt(str(raw_text))
    translated_text = (report_data.get("translated_text") or "").strip()
    translation_used = bool(report_data.get("translation_used")) and bool(translated_text)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"{PROJECT_NAME} - Analysis Report",
        author=PROJECT_NAME,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#17243A")
    blue = colors.HexColor("#356AE6")
    text_color = colors.HexColor("#303B4A")
    muted = colors.HexColor("#788394")
    border_color = colors.HexColor("#E5E9F0")
    soft_bg = colors.HexColor("#F7F8FA")
    verdict_color = colors.HexColor("#21845A") if verdict_upper == "REAL" else colors.HexColor("#C74747")

    latin_font = _AVAILABLE_FONTS["latin"]
    latin_bold = _AVAILABLE_FONTS["latin_bold"]

    title_style = ParagraphStyle(
        "TruthCheckTitle",
        parent=styles["Heading1"],
        fontName=latin_bold,
        fontSize=17,
        leading=22,
        textColor=navy,
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "TruthCheckSubtitle",
        parent=styles["Normal"],
        fontName=latin_font,
        fontSize=10,
        leading=14,
        textColor=muted,
        spaceAfter=14,
    )
    section_heading_style = ParagraphStyle(
        "TruthCheckSectionHeading",
        parent=styles["Heading2"],
        fontName=latin_bold,
        fontSize=11,
        leading=15,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=6,
    )
    meta_label_style = ParagraphStyle(
        "TruthCheckMetaLabel",
        parent=styles["Normal"],
        fontName=latin_bold,
        fontSize=9.5,
        leading=13,
        textColor=navy,
    )
    meta_val_style = ParagraphStyle(
        "TruthCheckMetaValue",
        parent=styles["Normal"],
        fontName=latin_font,
        fontSize=9.5,
        leading=13,
        textColor=text_color,
    )
    verdict_val_style = ParagraphStyle(
        "TruthCheckVerdictValue",
        parent=styles["Normal"],
        fontName=latin_bold,
        fontSize=10.5,
        leading=14,
        textColor=verdict_color,
    )
    disclaimer_style = ParagraphStyle(
        "TruthCheckDisclaimer",
        parent=styles["Normal"],
        fontName=latin_font,
        fontSize=8.8,
        leading=13,
        textColor=muted,
    )

    source_font = _pick_font_for_text(source_display)
    source_val_style = ParagraphStyle(
        "TruthCheckSourceVal",
        parent=meta_val_style,
        fontName=source_font,
    )

    body_font = _pick_font_for_text(excerpt)
    excerpt_style = ParagraphStyle(
        "TruthCheckExcerpt",
        parent=styles["Normal"],
        fontName=body_font,
        fontSize=9.5,
        leading=14.5,
        textColor=text_color,
    )

    story = [
        Paragraph(escape(PROJECT_NAME), title_style),
        Paragraph("News Credibility Analysis Report", subtitle_style),
    ]

    summary_rows = [
        [Paragraph("Date &amp; Time of Analysis", meta_label_style), Paragraph(escape(analyzed_at), meta_val_style)],
        [Paragraph("Prediction Result", meta_label_style), Paragraph(escape(verdict_display), verdict_val_style)],
        [Paragraph("Detected Language", meta_label_style), Paragraph(escape(lang_display), meta_val_style)],
        [Paragraph("Source Information", meta_label_style), Paragraph(escape(source_display), source_val_style)],
    ]

    summary_table = Table(summary_rows, colWidths=[52 * mm, 118 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), soft_bg),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.75, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
                ("LINEABOVE", (0, 0), (-1, 0), 2.0, blue),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Submitted News Text", section_heading_style))
    escaped_excerpt = escape(excerpt).replace("\n", "<br/>")
    excerpt_box = Table([[Paragraph(escaped_excerpt, excerpt_style)]], colWidths=[170 * mm])
    excerpt_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), soft_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, border_color),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(excerpt_box)

    if translation_used:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Translated English Text (Used for ML Classification)", section_heading_style))
        translated_excerpt = _format_excerpt(translated_text, max_chars=1500)
        escaped_translated = escape(translated_excerpt).replace("\n", "<br/>")
        trans_style = ParagraphStyle(
            "TruthCheckTrans",
            parent=excerpt_style,
            fontName=_pick_font_for_text(translated_excerpt),
        )
        trans_box = Table([[Paragraph(escaped_translated, trans_style)]], colWidths=[170 * mm])
        trans_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.6, border_color),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.append(trans_box)

    story.append(Spacer(1, 12))
    story.append(Paragraph("Disclaimer", section_heading_style))
    story.append(
        Paragraph(
            "This report is generated by TruthCheck's automated machine learning model using statistical "
            "text patterns learned from training datasets. It is an automated credibility assessment and "
            "does not constitute guaranteed proof of factual accuracy. Website source metadata, when present, "
            "is informational only and does not influence the REAL/FAKE classification. Always cross-check "
            "important news claims with trusted editorial sources.",
            disclaimer_style,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

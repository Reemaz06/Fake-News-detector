"""
TruthCheck / VeriNews AI – URL Article Extraction Service

Safely fetches public http/https web pages (blocking localhost and private/internal IPs
against SSRF), enforces timeout and response size limits, decodes non-English charsets
accurately, and extracts readable article text using BeautifulSoup.
"""

import ipaddress
import json
import re
import socket
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import requests

FETCH_TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_REDIRECTS = 3

REQUEST_HEADERS = {
    "User-Agent": "TruthCheck-Bot/1.0 (+Academic Mini Project)",
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
    "Accept-Language": "*",
}

META_CHARSET_RE = re.compile(rb'<meta[^>]+charset=["\']?\s*([a-zA-Z0-9._-]+)', re.IGNORECASE)
PAYWALL_HINTS = (
    "subscribe to continue reading",
    "subscription required",
    "sign in to continue reading",
    "already a subscriber",
    "become a member to read",
    "enable javascript and cookies",
    "access to this page has been denied",
)


def _is_public_ip(ip_str):
    """Return True only if ip_str is a globally routable public IP address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _validate_public_url(raw_url):
    """
    Validate http/https scheme and ensure the target hostname does not resolve
    to localhost or any private/internal IP address.
    Returns (normalized_url, error_message).
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None, "Please enter a news article URL."

    url = raw_url.strip()
    parsed = urlparse(url)

    if parsed.scheme.lower() not in ("http", "https"):
        return None, "Only http:// and https:// URLs are supported."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return None, "Please enter a valid URL with a domain name."

    if hostname in ("localhost", "localhost.localdomain") or hostname.endswith((".local", ".internal")):
        return None, "Access to localhost and internal network addresses is not allowed."

    # Check literal IP hostnames immediately.
    try:
        ipaddress.ip_address(hostname)
        if not _is_public_ip(hostname):
            return None, "Access to private or internal IP addresses is not allowed."
        return url, None
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None, "Could not resolve the domain name for this URL."

    if not addr_info:
        return None, "Could not resolve an address for this URL."

    for entry in addr_info:
        ip_str = entry[4][0]
        if not _is_public_ip(ip_str):
            return None, "Access to private or internal IP addresses is not allowed."

    return url, None


def _decode_response_bytes(raw_bytes, response):
    """
    Decode HTML/text bytes accurately for non-English pages.
    Checks explicit Content-Type charset, HTML <meta charset>, then apparent_encoding / UTF-8.
    """
    content_type = response.headers.get("Content-Type", "")
    if "charset=" in content_type.lower():
        explicit = response.encoding
        if explicit:
            try:
                return raw_bytes.decode(explicit, errors="replace")
            except LookupError:
                pass

    meta_match = META_CHARSET_RE.search(raw_bytes[:8192])
    if meta_match:
        meta_charset = meta_match.group(1).decode("ascii", errors="ignore").strip()
        if meta_charset:
            try:
                return raw_bytes.decode(meta_charset, errors="replace")
            except LookupError:
                pass

    # Try strict UTF-8 first before falling back to requests' apparent_encoding.
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        pass

    apparent = response.apparent_encoding or "utf-8"
    try:
        return raw_bytes.decode(apparent, errors="replace")
    except LookupError:
        return raw_bytes.decode("utf-8", errors="replace")


def _extract_article_text(html_text):
    """Extract clean article text from HTML, preferring <article> or <main> containers."""
    soup = BeautifulSoup(html_text, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav", "aside", "form"]):
        tag.decompose()

    title_text = ""
    if soup.title and soup.title.string:
        title_text = " ".join(soup.title.string.split())

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = []
    for node in container.find_all(["h1", "h2", "p"]):
        text = " ".join(node.get_text(" ", strip=True).split())
        if len(text.split()) >= 4:
            paragraphs.append(text)

    if not paragraphs:
        fallback_text = " ".join(container.get_text(" ", strip=True).split())
        if title_text and title_text not in fallback_text:
            return f"{title_text}. {fallback_text}".strip()
        return fallback_text

    body = " ".join(paragraphs)
    if title_text and title_text.lower() not in body[:250].lower():
        return f"{title_text}. {body}".strip()
    return body


def _fetch_article_impl(raw_url):
    """
    Validate URL, safely fetch content with SSRF/size/timeout guards, decode UTF-8/charset,
    and extract article text + source metadata.
    Returns (extracted_text, final_url, source_info, error_message, http_status).
    """
    current_url, validation_err = _validate_public_url(raw_url)
    if validation_err:
        return None, None, None, validation_err, 400

    response = None
    try:
        for _ in range(MAX_REDIRECTS + 1):
            response = requests.get(
                current_url,
                headers=REQUEST_HEADERS,
                timeout=FETCH_TIMEOUT_SECONDS,
                stream=True,
                allow_redirects=False,
            )

            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location", "")
                response.close()
                if not location:
                    return None, None, None, "The URL redirected to an invalid location.", 400
                next_url = urljoin(current_url, location)
                current_url, redirect_err = _validate_public_url(next_url)
                if redirect_err:
                    return None, None, None, redirect_err, 400
                continue
            break
        else:
            return None, None, None, "Too many redirects while fetching this URL.", 400

        if response.status_code in (401, 402, 403):
            return (
                None,
                current_url,
                None,
                "This website blocked automated access or requires a subscription/login (paywall).",
                422,
            )
        if response.status_code >= 400:
            return (
                None,
                current_url,
                None,
                f"Could not fetch the URL (website returned HTTP {response.status_code}).",
                502,
            )

        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not any(
            allowed in content_type for allowed in ("text/html", "application/xhtml", "text/plain")
        ):
            return (
                None,
                current_url,
                None,
                "The URL does not point to a readable HTML or text article.",
                400,
            )

        chunks = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=16384):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_RESPONSE_BYTES:
                return (
                    None,
                    current_url,
                    None,
                    "The target webpage is too large to analyze (limit: 5 MB).",
                    400,
                )
            chunks.append(chunk)

        raw_bytes = b"".join(chunks)
        if not raw_bytes:
            return None, current_url, None, "The webpage returned an empty response.", 400

        decoded = _decode_response_bytes(raw_bytes, response)
    except requests.Timeout:
        return None, current_url, None, "Timed out while fetching the URL. Please try again.", 504
    except requests.RequestException:
        return None, current_url, None, "Could not connect to the website. Please check the URL.", 502
    finally:
        if response is not None:
            response.close()

    extracted = _extract_article_text(decoded)
    lowered = (extracted or "").lower()
    if any(hint in lowered for hint in PAYWALL_HINTS) and len((extracted or "").split()) < 60:
        return (
            None,
            current_url,
            None,
            "This page appears to be behind a paywall or login wall.",
            422,
        )

    if not extracted or not extracted.strip():
        return (
            None,
            current_url,
            None,
            "Could not extract readable article text from this webpage.",
            400,
        )

    source_info = extract_source_metadata(current_url, decoded)
    return extracted, current_url, source_info, None, 200


def _extract_publisher_from_jsonld(soup):
    """Extract factual publisher name from JSON-LD structured data if present."""
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue

        candidates = payload if isinstance(payload, list) else [payload]
        for item in candidates:
            if not isinstance(item, dict):
                continue
            graph = item.get("@graph")
            nodes = graph if isinstance(graph, list) else [item]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                pub = node.get("publisher")
                if isinstance(pub, dict) and isinstance(pub.get("name"), str) and pub["name"].strip():
                    return " ".join(pub["name"].split())[:80]
                if node.get("@type") in ("NewsMediaOrganization", "Organization") and isinstance(node.get("name"), str):
                    if node["name"].strip():
                        return " ".join(node["name"].split())[:80]
    return None


def extract_source_metadata(final_url, html_text=None):
    """
    Extract factual domain and site name metadata from the fetched URL/HTML.
    Never invents or guesses a source name when page metadata does not declare one.
    """
    if not final_url:
        return {"available": False, "name": None, "domain": None, "url": None}

    parsed = urlparse(final_url)
    hostname = (parsed.hostname or "").strip().lower()
    domain = hostname[4:] if hostname.startswith("www.") else hostname
    if not domain:
        return {"available": False, "name": None, "domain": None, "url": final_url}

    site_name = None
    if html_text:
        soup = BeautifulSoup(html_text, "html.parser")
        meta_selectors = (
            ("property", "og:site_name"),
            ("name", "og:site_name"),
            ("name", "application-name"),
            ("name", "publisher"),
        )
        for attr, val in meta_selectors:
            tag = soup.find("meta", attrs={attr: val})
            content = (tag.get("content") or "").strip() if tag else ""
            if content:
                site_name = " ".join(content.split())[:80]
                break

        if not site_name:
            site_name = _extract_publisher_from_jsonld(soup)

    return {
        "available": True,
        "name": site_name,
        "domain": domain,
        "url": final_url,
    }


def fetch_article_with_source(raw_url):
    """
    Validate URL, fetch content, extract text and factual source metadata.
    Returns (extracted_text, final_url, source_info, error_message, http_status).
    """
    return _fetch_article_impl(raw_url)


def fetch_article_from_url(raw_url):
    """
    Backward-compatible 4-tuple wrapper around fetch_article_with_source.
    Returns (extracted_text, final_url, error_message, http_status).
    """
    extracted, final_url, _source_info, err_msg, status_code = _fetch_article_impl(raw_url)
    return extracted, final_url, err_msg, status_code

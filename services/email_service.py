"""
Email validation and SMTP verification delivery utilities for TruthCheck AI.
Provides structural/domain email checks, cryptographically secure OTP generation,
and environment-configured SMTP delivery without logging secrets or OTPs.
"""

from email.message import EmailMessage
import os
import re
import secrets
import smtplib
import ssl

LOCAL_PART_REGEX = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$")
DOMAIN_LABEL_REGEX = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

# Common mistyped mail-provider domains that would otherwise pass syntax/TLD regexes
# (e.g. ".cm" is Cameroon's ccTLD, so "gmail.cm" passes basic regex checks).
TYPO_EMAIL_DOMAINS = {
    "gmail.cm": "gmail.com",
    "gmail.co": "gmail.com",
    "gmail.con": "gmail.com",
    "gmail.cmo": "gmail.com",
    "gmail.om": "gmail.com",
    "gmail.ocm": "gmail.com",
    "gmail.comm": "gmail.com",
    "gmail.coom": "gmail.com",
    "gmail.cim": "gmail.com",
    "gmail.vom": "gmail.com",
    "gamil.com": "gmail.com",
    "gamil.cm": "gmail.com",
    "gmial.com": "gmail.com",
    "gmial.cm": "gmail.com",
    "gmai.com": "gmail.com",
    "gmai.cm": "gmail.com",
    "gnail.com": "gmail.com",
    "gnail.cm": "gmail.com",
    "gmaill.com": "gmail.com",
    "gmaill.cm": "gmail.com",
    "gmal.com": "gmail.com",
    "gmal.cm": "gmail.com",
    "yahoo.cm": "yahoo.com",
    "yahoo.con": "yahoo.com",
    "yahoo.cmo": "yahoo.com",
    "yahoo.om": "yahoo.com",
    "yaho.com": "yahoo.com",
    "yaho.cm": "yahoo.com",
    "yhoo.com": "yahoo.com",
    "yhoo.cm": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "hotmail.cm": "hotmail.com",
    "hotmail.con": "hotmail.com",
    "hotmail.cmo": "hotmail.com",
    "hotmai.com": "hotmail.com",
    "hotmai.cm": "hotmail.com",
    "hotmal.com": "hotmail.com",
    "hotmal.cm": "hotmail.com",
    "hotmial.com": "hotmail.com",
    "outlook.cm": "outlook.com",
    "outlook.con": "outlook.com",
    "outlook.cmo": "outlook.com",
    "outlok.com": "outlook.com",
    "outlok.cm": "outlook.com",
    "outllok.com": "outlook.com",
    "outloo.com": "outlook.com",
    "icloud.cm": "icloud.com",
    "icloud.con": "icloud.com",
    "iclod.com": "icloud.com",
    "iclod.cm": "icloud.com",
    "live.cm": "live.com",
    "live.con": "live.com",
    "protonmail.cm": "protonmail.com",
    "protonmail.con": "protonmail.com",
    "proton.cm": "proton.me",
    "proton.con": "proton.me",
}

REAL_PROVIDER_DOMAINS = {
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "yahoo.co.in",
    "yahoo.co.uk",
    "hotmail.com",
    "hotmail.co.uk",
    "outlook.com",
    "live.com",
    "msn.com",
    "icloud.com",
    "me.com",
    "mac.com",
    "aol.com",
    "zoho.com",
    "proton.me",
    "protonmail.com",
    "mail.com",
    "email.com",
    "ymail.com",
    "gmx.com",
    "fastmail.com",
    "tutanota.com",
}

MAJOR_PROVIDER_STEMS = {
    "gmail": "gmail.com",
    "yahoo": "yahoo.com",
    "hotmail": "hotmail.com",
    "outlook": "outlook.com",
    "icloud": "icloud.com",
    "protonmail": "protonmail.com",
}

INVALID_TYPO_TLDS = {
    "con",
    "cmo",
    "comm",
    "coom",
    "ocm",
    "cim",
    "vom",
    "om",
    "cmn",
    "orgg",
    "nett",
    "eddu",
    "gmai",
    "yaho",
    "local",
    "localhost",
    "internal",
    "invalid",
    "test",
}

# Curated set of valid IANA generic and country-code top-level domains.
VALID_TLDS = {
    # Generic & sponsored TLDs
    "com", "org", "net", "edu", "gov", "mil", "int", "info", "biz", "name", "pro",
    "io", "ai", "co", "me", "tv", "app", "dev", "tech", "cloud", "online", "site",
    "store", "shop", "xyz", "blog", "club", "design", "digital", "email", "group",
    "live", "media", "news", "network", "space", "studio", "systems", "team",
    "today", "world", "works", "zone", "agency", "academy", "center", "company",
    "consulting", "solutions", "support", "services", "software", "security",
    "care", "health", "finance", "law", "school", "university", "college",
    "cc", "ws", "fm", "am", "gg", "sh", "vc", "to", "ly", "im",
    # Country-code TLDs (ISO 3166-1)
    "ac", "ad", "ae", "af", "ag", "al", "am", "ao", "ar", "as", "at", "au", "aw", "az",
    "ba", "bb", "bd", "be", "bf", "bg", "bh", "bi", "bj", "bm", "bn", "bo", "br", "bs", "bt", "bw", "by", "bz",
    "ca", "cd", "cf", "cg", "ch", "ci", "ck", "cl", "cm", "cn", "cr", "cu", "cv", "cy", "cz",
    "de", "dj", "dk", "dm", "do", "dz",
    "ec", "ee", "eg", "er", "es", "et", "eu",
    "fi", "fj", "fk", "fo", "fr",
    "ga", "gb", "gd", "ge", "gf", "gh", "gi", "gl", "gm", "gn", "gp", "gq", "gr", "gt", "gu", "gw", "gy",
    "hk", "hn", "hr", "ht", "hu",
    "id", "ie", "il", "in", "iq", "ir", "is", "it",
    "jm", "jo", "jp",
    "ke", "kg", "kh", "ki", "km", "kn", "kp", "kr", "kw", "ky", "kz",
    "la", "lb", "lc", "li", "lk", "lr", "ls", "lt", "lu", "lv", "ly",
    "ma", "mc", "md", "mg", "mh", "mk", "ml", "mm", "mn", "mo", "mp", "mq", "mr", "ms", "mt", "mu", "mv", "mw", "mx", "my", "mz",
    "na", "nc", "ne", "nf", "ng", "ni", "nl", "no", "np", "nr", "nu", "nz",
    "om",
    "pa", "pe", "pf", "pg", "ph", "pk", "pl", "pm", "pn", "pr", "ps", "pt", "pw", "py",
    "qa",
    "re", "ro", "rs", "ru", "rw",
    "sa", "sb", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm", "sn", "so", "sr", "st", "sv", "sy", "sz",
    "tc", "td", "tg", "th", "tj", "tk", "tl", "tm", "tn", "tr", "tt", "tw", "tz",
    "ua", "ug", "uk", "us", "uy", "uz",
    "va", "ve", "vg", "vi", "vn", "vu",
    "wf", "ye", "yt", "za", "zm", "zw",
}


class EmailDeliveryError(Exception):
    """Raised when an outgoing verification email cannot be configured or delivered."""


def _damerau_levenshtein(a, b):
    """Compute Damerau-Levenshtein edit distance (handles adjacent transpositions)."""
    la, lb = len(a), len(b)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + cost)
    return dp[la][lb]


def validate_email_address(raw_email):
    """
    Validate email address beyond a basic regex.
    Checks local/domain structure, label syntax, TLD validity, and provider typos.
    Returns (normalized_email, is_valid, error_message).
    """
    email = str(raw_email or "").strip().lower()
    if not email or len(email) > 120 or "@" not in email:
        return email, False, "Please enter a valid email address."

    if email.count("@") != 1:
        return email, False, "Please enter a valid email address."

    local_part, domain = email.split("@", 1)
    if (
        not local_part
        or len(local_part) > 64
        or local_part.startswith(".")
        or local_part.endswith(".")
        or ".." in local_part
        or not LOCAL_PART_REGEX.match(local_part)
    ):
        return email, False, "Please enter a valid email address."

    if not domain or len(domain) > 253 or "." not in domain or ".." in domain:
        return email, False, "Please enter a valid email address."

    labels = domain.split(".")
    if len(labels) < 2 or any(not DOMAIN_LABEL_REGEX.match(label) for label in labels):
        return email, False, "Please enter a valid email address."

    tld = labels[-1]
    if not tld.isalpha() or len(tld) < 2 or tld in INVALID_TYPO_TLDS or tld not in VALID_TLDS:
        return email, False, "Please enter a valid email address."

    if domain in TYPO_EMAIL_DOMAINS:
        suggested = TYPO_EMAIL_DOMAINS[domain]
        return email, False, f"Please enter a valid email address (did you mean @{suggested}?)."

    if domain.startswith("gmail.") and domain not in ("gmail.com", "googlemail.com"):
        return email, False, "Please enter a valid email address (did you mean @gmail.com?)."

    if len(labels) == 2 and domain not in REAL_PROVIDER_DOMAINS:
        stem = labels[0]
        for target_stem, target_domain in MAJOR_PROVIDER_STEMS.items():
            dist = _damerau_levenshtein(stem, target_stem)
            if dist == 1 or (dist == 0 and target_stem in ("gmail", "icloud", "protonmail")):
                return email, False, f"Please enter a valid email address (did you mean @{target_domain}?)."

    return email, True, None


def generate_otp():
    """Return a cryptographically random 6-digit numeric verification code."""
    return f"{secrets.randbelow(1_000_000):06d}"


def _read_smtp_settings(config=None):
    """Read SMTP settings from Flask config or environment variables."""
    cfg = config or {}
    host = str(cfg.get("MAIL_SERVER") or os.environ.get("MAIL_SERVER") or os.environ.get("SMTP_HOST") or "").strip()
    username = str(cfg.get("MAIL_USERNAME") or os.environ.get("MAIL_USERNAME") or os.environ.get("SMTP_USERNAME") or "").strip()
    password = str(cfg.get("MAIL_PASSWORD") or os.environ.get("MAIL_PASSWORD") or os.environ.get("SMTP_PASSWORD") or "")
    sender = str(cfg.get("MAIL_FROM") or os.environ.get("MAIL_FROM") or username).strip()

    use_ssl_raw = cfg.get("MAIL_USE_SSL")
    if use_ssl_raw is None:
        use_ssl_raw = os.environ.get("MAIL_USE_SSL", "false")
    use_ssl = str(use_ssl_raw).strip().lower() in ("1", "true", "yes")

    use_tls_raw = cfg.get("MAIL_USE_TLS")
    if use_tls_raw is None:
        use_tls_raw = os.environ.get("MAIL_USE_TLS", "true")
    use_tls = str(use_tls_raw).strip().lower() in ("1", "true", "yes")

    default_port = 465 if use_ssl else 587
    port_raw = cfg.get("MAIL_PORT") or os.environ.get("MAIL_PORT") or default_port
    try:
        port = int(port_raw)
    except (TypeError, ValueError):
        port = default_port

    return {
        "host": host,
        "port": port,
        "username": username,
        "password": password,
        "sender": sender,
        "use_ssl": use_ssl,
        "use_tls": use_tls,
    }


def is_mail_configured(config=None):
    """Return True when minimum SMTP credentials are configured."""
    settings = _read_smtp_settings(config)
    return bool(settings["host"] and settings["username"] and settings["password"] and settings["sender"])


def send_verification_otp_email(recipient_email, recipient_name, otp, expires_minutes=10, config=None):
    """
    Send a 6-digit email verification code via SMTP.
    Raises EmailDeliveryError if SMTP is unconfigured or delivery fails.
    """
    settings = _read_smtp_settings(config)
    if not (settings["host"] and settings["username"] and settings["password"] and settings["sender"]):
        raise EmailDeliveryError("Email verification service is not configured on the server.")

    msg = EmailMessage()
    msg["Subject"] = "TruthCheck AI – Verify your email address"
    msg["From"] = settings["sender"]
    msg["To"] = recipient_email
    msg.set_content(
        f"Hello {recipient_name},\n\n"
        "Thank you for registering with TruthCheck AI.\n\n"
        f"Your email verification code is: {otp}\n\n"
        f"This code expires in {expires_minutes} minutes. "
        "If you did not create an account, you can safely ignore this message.\n\n"
        "— TruthCheck AI"
    )

    ssl_context = ssl.create_default_context()
    try:
        if settings["use_ssl"]:
            with smtplib.SMTP_SSL(settings["host"], settings["port"], context=ssl_context, timeout=15) as server:
                server.login(settings["username"], settings["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(settings["host"], settings["port"], timeout=15) as server:
                server.ehlo()
                if settings["use_tls"]:
                    server.starttls(context=ssl_context)
                    server.ehlo()
                server.login(settings["username"], settings["password"])
                server.send_message(msg)
    except (smtplib.SMTPException, OSError, ValueError) as exc:
        raise EmailDeliveryError("Failed to deliver verification email.") from exc

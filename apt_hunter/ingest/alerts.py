"""NYC rental alert email parsing, manual listing parsing, and address deduplication."""

from __future__ import annotations

import hashlib
import html
import re
from typing import Any
from urllib.parse import urlparse

import requests

from ..connectors.base import EmailMessage

PORTAL_DOMAINS: dict[str, str] = {
    "streeteasy.com": "streeteasy",
    "zillow.com": "zillow",
    "renthop.com": "renthop",
    "leasebreak.com": "leasebreak",
    "listingsproject.com": "listingsproject",
    "hotpads.com": "hotpads",
    "apartments.com": "apartments",
    "craigslist.org": "craigslist",
    "trulia.com": "trulia",
    "corcoran.com": "corcoran",
    "compass.com": "compass",
    "elliman.com": "elliman",
}

NYC_NEIGHBORHOOD_BOROUGH: dict[str, str] = {
    # Manhattan
    "west village": "Manhattan",
    "greenwich village": "Manhattan",
    "east village": "Manhattan",
    "lower east side": "Manhattan",
    "chelsea": "Manhattan",
    "flatiron": "Manhattan",
    "gramercy": "Manhattan",
    "noho": "Manhattan",
    "soho": "Manhattan",
    "nolita": "Manhattan",
    "tribeca": "Manhattan",
    "financial district": "Manhattan",
    "fidi": "Manhattan",
    "battery park city": "Manhattan",
    "union square": "Manhattan",
    "murray hill": "Manhattan",
    "kips bay": "Manhattan",
    "hell's kitchen": "Manhattan",
    "hells kitchen": "Manhattan",
    "midtown": "Manhattan",
    "midtown east": "Manhattan",
    "midtown west": "Manhattan",
    "upper west side": "Manhattan",
    "upper east side": "Manhattan",
    "morningside heights": "Manhattan",
    "harlem": "Manhattan",
    "washington heights": "Manhattan",
    "inwood": "Manhattan",
    "hudson yards": "Manhattan",
    "hudson square": "Manhattan",
    "chinatown": "Manhattan",
    "two bridges": "Manhattan",
    "stuyvesant town": "Manhattan",
    "roosevelt island": "Manhattan",
    # Brooklyn
    "williamsburg": "Brooklyn",
    "greenpoint": "Brooklyn",
    "brooklyn heights": "Brooklyn",
    "dumbo": "Brooklyn",
    "boerum hill": "Brooklyn",
    "cobble hill": "Brooklyn",
    "carroll gardens": "Brooklyn",
    "park slope": "Brooklyn",
    "fort greene": "Brooklyn",
    "clinton hill": "Brooklyn",
    "prospect heights": "Brooklyn",
    "crown heights": "Brooklyn",
    "bed-stuy": "Brooklyn",
    "bedford-stuyvesant": "Brooklyn",
    "bushwick": "Brooklyn",
    "gowanus": "Brooklyn",
    "red hook": "Brooklyn",
    "downtown brooklyn": "Brooklyn",
    "windsor terrace": "Brooklyn",
    "ditmas park": "Brooklyn",
    "sunset park": "Brooklyn",
    "bay ridge": "Brooklyn",
    "prospect lefferts gardens": "Brooklyn",
    # Queens
    "long island city": "Queens",
    "astoria": "Queens",
    "sunnyside": "Queens",
    "woodside": "Queens",
    "jackson heights": "Queens",
    "forest hills": "Queens",
    "ridgewood": "Queens",
    "flushing": "Queens",
    # Bronx & Staten Island
    "mott haven": "Bronx",
    "riverdale": "Bronx",
    "concourse": "Bronx",
    "st. george": "Staten Island",
}

BOROUGHS = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")

DIR_MAP = {
    "W": "WEST",
    "E": "EAST",
    "N": "NORTH",
    "S": "SOUTH",
}

SUFFIX_MAP = {
    "ST": "STREET",
    "STR": "STREET",
    "AVE": "AVENUE",
    "AV": "AVENUE",
    "BLVD": "BOULEVARD",
    "PL": "PLACE",
    "RD": "ROAD",
    "DR": "DRIVE",
    "LN": "LANE",
    "CT": "COURT",
    "TER": "TERRACE",
    "PKWY": "PARKWAY",
    "SQ": "SQUARE",
    "WAY": "WAY",
    "BROADWAY": "BROADWAY",
}

STREET_SUFFIX_PATTERN = (
    r"(?:Street|St|Avenue|Ave|Av|Boulevard|Blvd|Place|Pl|Road|Rd|Drive|Dr|Lane|Ln|"
    r"Court|Ct|Terrace|Ter|Parkway|Pkwy|Square|Sq|Way|Broadway|Bowery|Park)"
)

ADDRESS_RE = re.compile(
    rf"\b(\d{{1,5}}(?:-\d{{1,4}})?)\s+"
    rf"((?:[NESW]\.?\s+|North\s+|South\s+|East\s+|West\s+)?"
    rf"[A-Za-z0-9'.-]+(?:\s+[A-Za-z0-9'.-]+){{0,3}}\s+{STREET_SUFFIX_PATTERN}\.?|"
    rf"(?:Broadway|Bowery|Central Park West|Central Park South|Riverside Drive|Fifth Avenue|Park Avenue|Madison Avenue|Lexington Avenue))"
    rf"(?:\s*,?\s*(?:#|Apt\.?|Unit|Suite|Ste\.?)\s*([A-Za-z0-9-]+))?",
    re.IGNORECASE,
)

RENT_RE = re.compile(r"\$\s*([1-9]\d{0,1},\d{3}|[1-9]\d{3})(?:\s*/\s*mo(?:nth)?|\s*per\s*month)?", re.IGNORECASE)
BEDS_RE = re.compile(r"\b(studio|\d+(?:\.\d+)?)\s*(?:bed(?:room)?s?|br|bd)\b|\b(studio)\b", re.IGNORECASE)
BATHS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:bath(?:room)?s?|ba)\b", re.IGNORECASE)
SQFT_RE = re.compile(r"\b([1-9]\d{2,3}(?:,\d{3})?)\s*(?:sq\.?\s*ft\.?|sqft|sf)\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>)\"']+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
AVAIL_RE = re.compile(
    r"(?:available|move[- ]in|start(?:ing)?)\s*[:\-]?\s*"
    r"([A-Za-z]{3,9}\s+\d{1,2}(?:,\s*\d{4})?|\d{1,2}/\d{1,2}(?:/\d{2,4})?|\d{4}-\d{2}-\d{2}|immediately|now)",
    re.IGNORECASE,
)
BROKER_LINE_RE = re.compile(
    r"(?:listed by|listing agent|agent|broker|contact)\s*[:\-]\s*([A-Z][a-zA-Z'.-]+(?:\s+[A-Z][a-zA-Z'.-]+){0,2})",
    re.IGNORECASE,
)

ANTI_BOT_MARKERS = (
    "cf-turnstile",
    "challenge-platform",
    "just a moment...",
    "perimeterx",
    "px-captcha",
    "recaptcha",
    "hcaptcha",
    "verify you are human",
    "access denied",
    "captcha-delivery",
)


def normalize_address(address: str) -> str:
    """Canonicalize an NYC street address for deduplication and NYC Open Data queries."""
    cleaned = re.sub(r"[.,]", " ", address.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = cleaned.split()
    if not tokens:
        return ""
    out: list[str] = []
    for idx, tok in enumerate(tokens):
        # Strip ordinal suffixes on street numbers (e.g. 23RD -> 23), keeping house number intact.
        if idx > 0 and re.fullmatch(r"\d+(?:ST|ND|RD|TH)", tok):
            tok = re.sub(r"(?:ST|ND|RD|TH)$", "", tok)
        elif idx == 1 and tok in DIR_MAP:
            tok = DIR_MAP[tok]
        elif idx == len(tokens) - 1 and tok in SUFFIX_MAP:
            tok = SUFFIX_MAP[tok]
        elif idx > 1 and tok in SUFFIX_MAP:
            tok = SUFFIX_MAP[tok]
        out.append(tok)
    return " ".join(out)


def split_house_and_street(address: str) -> tuple[str, str]:
    """Split a normalized address into (house_number, street_name)."""
    norm = normalize_address(address)
    parts = norm.split(" ", 1)
    if len(parts) < 2 or not re.match(r"^\d", parts[0]):
        return "", norm
    return parts[0], parts[1].strip()


def normalize_unit(unit: str) -> str:
    u = re.sub(r"^(?:#|APT\.?|UNIT|SUITE|STE\.?)\s*", "", unit.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9]", "", u).upper()


def make_dedup_key(address: str, unit: str, borough: str = "", url: str = "") -> str:
    norm_addr = normalize_address(address)
    norm_unit = normalize_unit(unit)
    norm_boro = borough.strip().upper()
    if norm_addr:
        return f"addr:{norm_boro}:{norm_addr}:{norm_unit}"
    if url:
        parsed = urlparse(url.strip())
        canonical = f"{parsed.netloc.lower()}{parsed.path.rstrip('/')}"
        return f"url:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:20]}"
    return f"raw:{hashlib.sha256((address + unit).encode('utf-8')).hexdigest()[:20]}"


def detect_portal(sender_email: str = "", url: str = "") -> str:
    candidates = [sender_email.lower(), url.lower()]
    for c in candidates:
        for domain, label in PORTAL_DOMAINS.items():
            if domain in c:
                return label
    return ""


def classify_email(msg: EmailMessage) -> str:
    """Classify an inbox message as 'alert', 'broker_reply', 'user_review_reply', 'owner_command', or 'other'."""
    sender = msg.sender_email.lower()
    subj = msg.subject.lower()
    if "[apt_hunter] review" in subj:
        return "user_review_reply"
    if "[apt_hunter]" in subj or subj.startswith("apt-hunter:") or subj.startswith("apt_hunter:"):
        return "owner_command"
    if detect_portal(sender_email=sender):
        return "alert"
    if any(k in sender for k in ("noreply", "no-reply", "alerts@", "mailer-daemon", "notifications@")):
        if any(w in subj for w in ("match", "listing", "price drop", "apartment", "rental", "saved search", "bed")):
            return "alert"
        return "other"
    if subj.startswith("re:") or any(
        w in subj for w in ("viewing", "tour", "showing", "apartment", "apt ", "street", "ave", "rental", "inquiry", "application")
    ):
        return "broker_reply"
    return "other"


def _extract_neighborhood_and_borough(text: str) -> tuple[str, str]:
    lowered = text.lower()
    neighborhood = ""
    borough = ""
    # Match longest neighborhood name first (e.g. "Lower East Side" before "East").
    for name in sorted(NYC_NEIGHBORHOOD_BOROUGH, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", lowered):
            neighborhood = " ".join(w.capitalize() for w in name.split())
            borough = NYC_NEIGHBORHOOD_BOROUGH[name]
            break
    if not borough:
        for b in BOROUGHS:
            if re.search(rf"\b{re.escape(b.lower())}\b", lowered):
                borough = b
                break
        if not borough and re.search(r"\bnew york,\s*ny\b", lowered):
            borough = "Manhattan"
    return neighborhood, borough


def _extract_broker_email(text: str) -> str:
    for match in EMAIL_RE.findall(text):
        low = match.lower()
        if any(skip in low for skip in ("noreply", "no-reply", "alerts@", "support@", "unsubscribe", "instant-updates", "mail.zillow", "streeteasy.com", "renthop.com")):
            continue
        return low
    return ""


def parse_listing_text(
    text: str,
    *,
    subject: str = "",
    url: str = "",
    source: str = "manual",
) -> dict[str, Any]:
    """Parse structured NYC apartment fields out of free-form listing or alert text."""
    combined = f"{subject}\n{text}".strip()
    address = ""
    unit = ""
    addr_match = ADDRESS_RE.search(text) or ADDRESS_RE.search(combined)
    if addr_match:
        house = addr_match.group(1).strip()
        street = re.sub(r"\s+", " ", addr_match.group(2)).strip().rstrip(".,")
        address = f"{house} {street}"
        unit = normalize_unit(addr_match.group(3) or "")
    if not unit:
        u_match = re.search(r"(?:#|Apt\.?|Unit)\s*([A-Za-z0-9-]+)", combined, re.IGNORECASE)
        if u_match:
            unit = normalize_unit(u_match.group(1))

    rent: int | None = None
    rents = [int(r.replace(",", "")) for r in RENT_RE.findall(combined)]
    plausible = [r for r in rents if 800 <= r <= 30000]
    if plausible:
        # Prefer rent appearing in the listing body when available.
        body_rents = [int(r.replace(",", "")) for r in RENT_RE.findall(text) if 800 <= int(r.replace(",", "")) <= 30000]
        # Avoid mistaking a small "$150 price drop" for rent (already filtered by >= 800).
        rent = body_rents[0] if body_rents else plausible[0]

    beds: float | None = None
    b_match = BEDS_RE.search(combined)
    if b_match:
        raw_b = (b_match.group(1) or b_match.group(2) or "").lower()
        beds = 0.0 if raw_b == "studio" else float(raw_b)

    baths: float | None = None
    ba_match = BATHS_RE.search(combined)
    if ba_match:
        baths = float(ba_match.group(1))

    sqft: int | None = None
    sq_match = SQFT_RE.search(combined)
    if sq_match:
        sqft = int(sq_match.group(1).replace(",", ""))

    no_fee: bool | None = None
    low = combined.lower()
    if re.search(r"\bno[- ]?fee\b", low):
        no_fee = True
    elif re.search(r"\bbroker fee\b|\b15%\s*fee\b|\bfee applies\b", low):
        no_fee = False

    avail_match = AVAIL_RE.search(combined)
    available_date = avail_match.group(1).strip() if avail_match else ""

    neighborhood, borough = _extract_neighborhood_and_borough(combined)

    found_urls = [u.rstrip(".,;)") for u in URL_RE.findall(text)]
    primary_url = url.strip() or (found_urls[0] if found_urls else "")
    portal = detect_portal(url=primary_url)
    resolved_source = source if source != "manual" else (portal or "manual")

    broker_name = ""
    bn_match = BROKER_LINE_RE.search(text)
    if bn_match:
        broker_name = bn_match.group(1).strip()
    broker_email = _extract_broker_email(text)
    phone_match = PHONE_RE.search(text)
    broker_phone = phone_match.group(0).strip() if phone_match else ""

    title = f"{address}{(' #' + unit) if unit else ''}".strip() or subject.strip() or primary_url or "Untitled Listing"
    dedup_key = make_dedup_key(address, unit, borough, primary_url)

    return {
        "dedup_key": dedup_key,
        "address": address,
        "unit": unit,
        "neighborhood": neighborhood,
        "borough": borough,
        "rent": rent,
        "no_fee": no_fee,
        "beds": beds,
        "baths": baths,
        "sqft": sqft,
        "available_date": available_date,
        "title": title,
        "broker_name": broker_name,
        "broker_email": broker_email,
        "broker_phone": broker_phone,
        "source": resolved_source,
        "url": primary_url,
        "urls": list(dict.fromkeys(([url.strip()] if url.strip() else []) + found_urls)),
        "raw_text": text.strip(),
    }


def parse_alert_email(msg: EmailMessage) -> list[dict[str, Any]]:
    """Parse one or more listings from a portal saved-search alert email."""
    source = detect_portal(sender_email=msg.sender_email) or "email_alert"
    # Split obvious multi-listing digests separated by horizontal dividers.
    blocks = [b.strip() for b in re.split(r"\n\s*(?:---+|===+)\s*\n", msg.body) if b.strip()]
    parsed_items: list[dict[str, Any]] = []
    if len(blocks) > 1:
        for block in blocks:
            if ADDRESS_RE.search(block) or RENT_RE.search(block):
                parsed_items.append(parse_listing_text(block, subject=msg.subject, source=source))
    if not parsed_items:
        item = parse_listing_text(msg.body, subject=msg.subject, source=source)
        if item["address"] or item["rent"] or item["url"]:
            parsed_items.append(item)
    return parsed_items


def safe_fetch_listing_url(url: str, timeout: int = 10) -> tuple[str | None, str | None]:
    """Fetch a public listing page politely. Never bypasses CAPTCHAs or anti-bot gates."""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "apt-hunter/0.1 (personal apartment search assistant)"},
            timeout=timeout,
            allow_redirects=True,
        )
    except requests.RequestException as exc:
        return None, f"Network error fetching URL: {exc}"

    if resp.status_code in (401, 403, 429, 503):
        return None, (
            f"Site returned HTTP {resp.status_code} (likely bot protection). "
            "Open the listing in your browser and pass its text via `apt-hunter add <url> --text ...` or stdin."
        )
    if resp.status_code >= 400:
        return None, f"Site returned HTTP {resp.status_code}."

    body_low = resp.text.lower()
    if any(marker in body_low for marker in ANTI_BOT_MARKERS):
        return None, (
            "Site responded with an anti-bot or CAPTCHA challenge; not bypassing it. "
            "Paste the listing text directly instead."
        )

    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", " ", resp.text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<style\b[^>]*>.*?</style>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = html.unescape(re.sub(r"<[^>]+>", "\n", cleaned))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()[:12000], None
